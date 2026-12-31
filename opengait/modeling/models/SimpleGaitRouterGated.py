"""
Gated Router implementation for OpenGait.

This variant follows the multi-branch architecture of SimpleGait
and introduces a learnable gated router to select a dominant
pathway among GPS, Parsing, and Fusion branches.

Routing scores and feature aggregation are computed in FP32
for numerical stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base_model import BaseModel
from ..modules import (
    BasicBlock2D,
    BasicBlockP3D,
    HorizontalPoolingPyramid,
    PackSequenceWrapper,
    SeparateBNNecks,
    SeparateFCs,
    SetBlockWrapper,
    conv1x1,
    conv3x3,
)


class GatedRouter(BaseModel):
    """Multi-branch gait recognition with learnable hard routing."""

    def __init__(self, cfgs, training):
        super().__init__(cfgs, training)

    def make_layer(self, block, planes, stride, blocks_num, mode="2d"):
        if max(stride) > 1 or self.inplanes != planes * block.expansion:
            if mode == "3d":
                downsample = nn.Sequential(
                    nn.Conv3d(
                        self.inplanes,
                        planes * block.expansion,
                        kernel_size=1,
                        stride=stride,
                        bias=False,
                    ),
                    nn.BatchNorm3d(planes * block.expansion),
                )
            elif mode == "2d":
                downsample = nn.Sequential(
                    conv1x1(
                        self.inplanes,
                        planes * block.expansion,
                        stride=stride,
                    ),
                    nn.BatchNorm2d(planes * block.expansion),
                )
            elif mode == "p3d":
                downsample = nn.Sequential(
                    nn.Conv3d(
                        self.inplanes,
                        planes * block.expansion,
                        kernel_size=1,
                        stride=[1, *stride],
                        bias=False,
                    ),
                    nn.BatchNorm3d(planes * block.expansion),
                )
            else:
                raise ValueError(f"Unsupported layer mode: {mode}")
        else:
            downsample = lambda x: x

        layers = [
            block(
                self.inplanes,
                planes,
                stride=stride,
                downsample=downsample,
            )
        ]

        self.inplanes = planes * block.expansion
        next_stride = [1, 1] if mode in ("2d", "p3d") else [1, 1, 1]

        for _ in range(1, blocks_num):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    stride=next_stride,
                )
            )

        return nn.Sequential(*layers)

    def build_network(self, model_cfg):
        backbone_cfg = model_cfg["Backbone"]
        blocks = backbone_cfg["blocks"]
        channel_scale = backbone_cfg["C"]

        stem_channels = 32 * channel_scale
        stage2_channels = 64 * channel_scale
        stage3_channels = 128 * channel_scale
        stage4_channels = 256 * channel_scale

        # Numerical debugging.
        self.debug_nan = model_cfg.get("debug_nan", False)

        # Modality-specific stems.
        self.inplanes = stem_channels
        self.sil_layer0 = SetBlockWrapper(
            nn.Sequential(
                conv3x3(1, stem_channels, 1),
                nn.BatchNorm2d(stem_channels),
                nn.ReLU(inplace=True),
            )
        )
        self.sil_layer1 = SetBlockWrapper(
            self.make_layer(
                BasicBlock2D,
                stem_channels,
                stride=[1, 1],
                blocks_num=blocks[0],
                mode="2d",
            )
        )

        self.inplanes = stem_channels
        self.par_layer0 = SetBlockWrapper(
            nn.Sequential(
                conv3x3(1, stem_channels, 1),
                nn.BatchNorm2d(stem_channels),
                nn.ReLU(inplace=True),
            )
        )
        self.par_layer1 = SetBlockWrapper(
            self.make_layer(
                BasicBlock2D,
                stem_channels,
                stride=[1, 1],
                blocks_num=blocks[0],
                mode="2d",
            )
        )

        # Silhouette / GPS branch.
        self.inplanes = stem_channels
        self.layer2_sils = self.make_layer(
            BasicBlockP3D,
            stage2_channels,
            stride=[2, 2],
            blocks_num=blocks[1],
            mode="p3d",
        )
        self.layer3_sils = self.make_layer(
            BasicBlockP3D,
            stage3_channels,
            stride=[2, 2],
            blocks_num=blocks[2],
            mode="p3d",
        )
        self.layer4_sils = self.make_layer(
            BasicBlockP3D,
            stage4_channels,
            stride=[1, 1],
            blocks_num=blocks[3],
            mode="p3d",
        )

        # Parsing branch.
        self.inplanes = stem_channels
        self.layer2_pars = self.make_layer(
            BasicBlockP3D,
            stage2_channels,
            stride=[2, 2],
            blocks_num=blocks[1],
            mode="p3d",
        )
        self.layer3_pars = self.make_layer(
            BasicBlockP3D,
            stage3_channels,
            stride=[2, 2],
            blocks_num=blocks[2],
            mode="p3d",
        )
        self.layer4_pars = self.make_layer(
            BasicBlockP3D,
            stage4_channels,
            stride=[1, 1],
            blocks_num=blocks[3],
            mode="p3d",
        )

        # Mid-level fusion after Stage 3.
        self.fusion = CatFusion(stage3_channels)

        self.inplanes = stage3_channels
        self.layer4_fusion = self.make_layer(
            BasicBlockP3D,
            stage4_channels,
            stride=[1, 1],
            blocks_num=blocks[3],
            mode="p3d",
        )

        # Three output streams.
        self.FCs_sils = SeparateFCs(
            **model_cfg["SeparateFCs"]
        )
        self.BNNecks_sils = SeparateBNNecks(
            **model_cfg["SeparateBNNecks"]
        )

        self.FCs_pars = SeparateFCs(
            **model_cfg["SeparateFCs"]
        )
        self.BNNecks_pars = SeparateBNNecks(
            **model_cfg["SeparateBNNecks"]
        )

        self.FCs_fusion = SeparateFCs(
            **model_cfg["SeparateFCs"]
        )
        self.BNNecks_fusion = SeparateBNNecks(
            **model_cfg["SeparateBNNecks"]
        )

        # Learnable branch routing.
        self.router = BranchRouter(
            in_channels=model_cfg["SeparateFCs"]["out_channels"],
            reduction=model_cfg.get("router_reduction", 4),
            temperature=model_cfg.get("router_temperature", 1.0),
            detach_features=model_cfg.get("router_detach", True),
            debug_nan=self.debug_nan,
        )

        # Temporal and horizontal pooling.
        self.TP = PackSequenceWrapper(torch.max)
        self.HPP = HorizontalPoolingPyramid([16])

    def _pool(self, x, seqL):
        x = self.TP(
            x,
            seqL,
            dim=2,
            options={"dim": 2},
        )[0]

        return self.HPP(x)

    def _check_finite(self, name, tensor):
        """Check intermediate features for NaN and Inf."""

        if not self.debug_nan:
            return

        check_finite(name, tensor)

    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs

        # [N, S, C, H, W] -> [N, C, S, H, W]
        x = ipts[0].permute(0, 2, 1, 3, 4).contiguous()

        self._check_finite("inputs", x)

        # Keep the original channel order:
        # channel 0 = Parsing, channel 1 = Silhouette / GPS.
        pars = x[:, 0].unsqueeze(1)
        sils = x[:, 1].unsqueeze(1)

        # Silhouette / GPS branch.
        sils = self.sil_layer0(sils)
        self._check_finite("sil_layer0", sils)

        sils = self.sil_layer1(sils)
        self._check_finite("sil_layer1", sils)

        sils = self.layer2_sils(sils)
        self._check_finite("sils_stage2", sils)

        sils_stage3 = self.layer3_sils(sils)
        self._check_finite("sils_stage3", sils_stage3)

        sils_stage4 = self.layer4_sils(sils_stage3)
        self._check_finite("sils_stage4", sils_stage4)

        # Parsing branch.
        pars = self.par_layer0(pars)
        self._check_finite("par_layer0", pars)

        pars = self.par_layer1(pars)
        self._check_finite("par_layer1", pars)

        pars = self.layer2_pars(pars)
        self._check_finite("pars_stage2", pars)

        pars_stage3 = self.layer3_pars(pars)
        self._check_finite("pars_stage3", pars_stage3)

        pars_stage4 = self.layer4_pars(pars_stage3)
        self._check_finite("pars_stage4", pars_stage4)

        # Fusion branch.
        fused_stage3 = self.fusion(
            pars_stage3,
            sils_stage3,
        )
        self._check_finite("fused_stage3", fused_stage3)

        fused_stage4 = self.layer4_fusion(fused_stage3)
        self._check_finite("fused_stage4", fused_stage4)

        # Temporal and horizontal pooling.
        sils_feat = self._pool(sils_stage4, seqL)
        pars_feat = self._pool(pars_stage4, seqL)
        fusion_feat = self._pool(fused_stage4, seqL)

        self._check_finite("sils_feat", sils_feat)
        self._check_finite("pars_feat", pars_feat)
        self._check_finite("fusion_feat", fusion_feat)

        # Branch-specific embeddings and classification logits.
        embed_sils = self.FCs_sils(sils_feat)
        self._check_finite("embed_sils", embed_sils)

        _, logits_sils = self.BNNecks_sils(embed_sils)
        self._check_finite("logits_sils", logits_sils)

        embed_pars = self.FCs_pars(pars_feat)
        self._check_finite("embed_pars", embed_pars)

        _, logits_pars = self.BNNecks_pars(embed_pars)
        self._check_finite("logits_pars", logits_pars)

        embed_fusion = self.FCs_fusion(fusion_feat)
        self._check_finite("embed_fusion", embed_fusion)

        _, logits_fusion = self.BNNecks_fusion(embed_fusion)
        self._check_finite("logits_fusion", logits_fusion)

        # Learnable branch selection.
        # [N, 3]
        routing_weights = self.router(
            embed_sils,
            embed_pars,
            embed_fusion,
        )

        self._check_finite(
            "routing_weights",
            routing_weights,
        )

        # Perform feature aggregation in FP32.
        with torch.autocast(
            device_type=embed_sils.device.type,
            enabled=False,
        ):

            # [N, 3, C, P]
            branch_embeddings = torch.stack(
                [
                    embed_sils.float(),
                    embed_pars.float(),
                    embed_fusion.float(),
                ],
                dim=1,
            )

            # [N, 3, Class, P]
            branch_logits = torch.stack(
                [
                    logits_sils.float(),
                    logits_pars.float(),
                    logits_fusion.float(),
                ],
                dim=1,
            )

            # [N, 3] -> [N, 3, 1, 1]
            weights = routing_weights[:, :, None, None]

            # Select the dominant pathway.
            embeddings = (
                branch_embeddings * weights
            ).sum(dim=1)

            logits = (
                branch_logits * weights
            ).sum(dim=1)

        self._check_finite("embeddings", embeddings)
        self._check_finite("logits", logits)

        n, c, s, h, w = x.size()

        return {
            "training_feat": {
                "triplet": {
                    "embeddings": embeddings,
                    "labels": labs,
                },
                "softmax": {
                    "logits": logits,
                    "labels": labs,
                },
            },
            "visual_summary": {
                "image/inputs": x.permute(
                    0, 2, 1, 3, 4
                ).reshape(n * s, c, h, w),

                "scalar/router_sils": (
                    routing_weights[:, 0].detach().mean()
                ),

                "scalar/router_pars": (
                    routing_weights[:, 1].detach().mean()
                ),

                "scalar/router_fusion": (
                    routing_weights[:, 2].detach().mean()
                ),
            },
            "inference_feat": {
                "embeddings": embeddings,
            },
        }


class BranchRouter(nn.Module):
    """
    Learnable hard routing among three feature branches.

    Each sequence is assigned to one dominant pathway according
    to the predicted branch scores.

    Routing descriptors are L2-normalized before scoring.

    Straight-through estimation is used during training to
    enable gradient propagation through discrete branch selection.
    """

    def __init__(
        self,
        in_channels: int,
        reduction: int = 4,
        temperature: float = 1.0,
        detach_features: bool = True,
        debug_nan: bool = False,
    ):
        super().__init__()

        if reduction <= 0:
            raise ValueError(
                "reduction must be positive."
            )

        if temperature <= 0:
            raise ValueError(
                "temperature must be positive."
            )

        self.temperature = temperature
        self.detach_features = detach_features
        self.debug_nan = debug_nan

        hidden_channels = max(
            1,
            in_channels // reduction,
        )

        # Lightweight branch scoring network.
        self.score = nn.Sequential(
            nn.Linear(
                in_channels * 3,
                hidden_channels,
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                hidden_channels,
                3,
            ),
        )

    def _get_descriptor(
        self,
        feat: torch.Tensor,
    ) -> torch.Tensor:
        """Generate a normalized sequence-level descriptor."""

        # Optionally isolate the routing gradient from the backbone.
        if self.detach_features:
            feat = feat.detach()

        # [N, C, P] -> [N, C]
        descriptor = feat.float().mean(dim=-1)

        # Normalize the descriptor before routing.
        descriptor = F.normalize(
            descriptor,
            p=2,
            dim=1,
            eps=1e-6,
        )

        return descriptor

    def forward(
        self,
        sils_feat: torch.Tensor,
        pars_feat: torch.Tensor,
        fusion_feat: torch.Tensor,
    ) -> torch.Tensor:

        # Compute branch scores in FP32.
        with torch.autocast(
            device_type=sils_feat.device.type,
            enabled=False,
        ):

            # Generate branch descriptors.
            sils_descriptor = self._get_descriptor(
                sils_feat,
            )

            pars_descriptor = self._get_descriptor(
                pars_feat,
            )

            fusion_descriptor = self._get_descriptor(
                fusion_feat,
            )

            # Concatenate branch descriptors.
            # [N, C] -> [N, 3C]
            descriptors = torch.cat(
                [
                    sils_descriptor,
                    pars_descriptor,
                    fusion_descriptor,
                ],
                dim=1,
            )

            if self.debug_nan:
                check_finite(
                    "router_descriptors",
                    descriptors,
                )

            # Predict sequence-level branch scores.
            # [N, 3C] -> [N, 3]
            scores = self.score(descriptors)

            if self.debug_nan:
                check_finite(
                    "router_scores",
                    scores,
                )

            # Select the dominant branch.
            indices = scores.argmax(dim=1)

            hard_weights = F.one_hot(
                indices,
                num_classes=3,
            ).to(dtype=scores.dtype)

            if self.training:

                # Calculate differentiable routing probabilities.
                soft_weights = F.softmax(
                    scores / self.temperature,
                    dim=1,
                )

                if self.debug_nan:
                    check_finite(
                        "router_soft_weights",
                        soft_weights,
                    )

                # Straight-through estimator.
                # Forward: hard branch selection.
                # Backward: differentiable softmax approximation.
                routing_weights = hard_weights + (
                    soft_weights - soft_weights.detach()
                )

            else:

                # Deterministic hard routing during inference.
                routing_weights = hard_weights

        return routing_weights


class CatFusion(nn.Module):
    """Concatenate two modalities and reduce 2C to C."""

    def __init__(self, in_channels: int):
        super().__init__()

        self.projection = SetBlockWrapper(
            nn.Sequential(
                conv1x1(
                    in_channels * 2,
                    in_channels,
                )
            )
        )

    def forward(self, feat1, feat2):
        return self.projection(
            torch.cat(
                [feat1, feat2],
                dim=1,
            )
        )


@torch.no_grad()
def check_finite(
    name: str,
    tensor: torch.Tensor,
):
    """Raise an error if a tensor contains NaN or Inf."""

    if not torch.isfinite(tensor).all():

        nan_count = torch.isnan(tensor).sum().item()
        inf_count = torch.isinf(tensor).sum().item()

        finite_values = tensor[torch.isfinite(tensor)]

        if finite_values.numel() > 0:
            min_value = finite_values.min().item()
            max_value = finite_values.max().item()
        else:
            min_value = float("nan")
            max_value = float("nan")

        raise FloatingPointError(
            f"Invalid tensor detected: {name}\n"
            f"Shape: {tuple(tensor.shape)}\n"
            f"Device: {tensor.device}\n"
            f"Dtype: {tensor.dtype}\n"
            f"NaN count: {nan_count}\n"
            f"Inf count: {inf_count}\n"
            f"Finite min: {min_value}\n"
            f"Finite max: {max_value}"
        )
