import torch
import torch.nn as nn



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


class BottleneckComplementaryFusion(nn.Module):
    """Keep each original stream and append gated features from the other."""
    def __init__(self, channels=256, hidden_channels=128):
        super().__init__()
        h = hidden_channels

        def projection():
            return nn.Sequential(
                nn.Conv3d(channels, h, 1, bias=False),
                nn.BatchNorm3d(h),
                nn.ReLU(inplace=True),
            )

        self.sil_proj = projection()
        self.sk_proj = projection()
        self.gate = nn.Sequential(
            nn.Conv3d(2*h, h, 1, bias=False),
            nn.BatchNorm3d(h),
            nn.ReLU(inplace=True),
            nn.Conv3d(h, 2*h, 1),
            nn.Sigmoid(),
        )

    def forward(self, sil, sketch):
        a, b = self.sil_proj(sil), self.sk_proj(sketch)
        ga, gb = self.gate(torch.cat((a, b), dim=1)).chunk(2, dim=1)
        return torch.cat((sil, ga*b), dim=1), torch.cat((sketch, gb*a), dim=1)


class DeepGaitv2_WideDualV2(BaseModel):
    """Dual P3D with bottleneck cross-modal gating."""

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
        # Second input branch.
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


        cfg = model_cfg["fusion_cfg"]
        hidden = cfg["hidden_channels"]
        cin = stage3_channels + hidden
        width = model_cfg["stage4_channels"]
        fc, bn = model_cfg["SeparateFCs"], model_cfg["SeparateBNNecks"]
        if (backbone_cfg["in_channels"] != 2 or cfg["in_channels"] != stage3_channels
                or cfg["out_channels"] != cin or hidden <= 0):
            raise ValueError("Check input and BCF channel dimensions")
        if (fc["in_channels"] != width or fc["out_channels"] != bn["in_channels"]
                or not (fc["parts_num"] == bn["parts_num"] == 16)):
            raise ValueError("Stage4, FC, BNNecks and HPP dimensions must agree")

        self.interaction = BottleneckComplementaryFusion(stage3_channels, hidden)
        self.inplanes = cin
        self.layer4_sils = self.make_layer(BasicBlockP3D, width, [1, 1], blocks[3], "p3d")
        self.inplanes = cin
        self.layer4_pars = self.make_layer(BasicBlockP3D, width, [1, 1], blocks[3], "p3d")
        self.FCs_sils = SeparateFCs(**fc)
        self.FCs_pars = SeparateFCs(**fc)
        self.BNNecks_sils = SeparateBNNecks(**bn)
        self.BNNecks_pars = SeparateBNNecks(**bn)
        self.TP = PackSequenceWrapper(torch.max)
        self.HPP = HorizontalPoolingPyramid([16])

    def _pool(self, x, seqL):
        x = self.TP(x, seqL, dim=2, options={"dim": 2})[0]
        return self.HPP(x)

    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs
        x = ipts[0]
        if x.ndim != 5 or x.shape[2] != 2:
            raise ValueError(f"Expected [N,T,2,H,W], received {tuple(x.shape)}")
        n, t, _, h, w = x.shape
        # Preserve the baseline index mapping. par_* denotes input channel 0.
        sil = x[:, :, 1].unsqueeze(1).contiguous()
        sk = x[:, :, 0].unsqueeze(1).contiguous()
        a = self.layer3_sils(self.layer2_sils(self.sil_layer1(self.sil_layer0(sil))))
        b = self.layer3_pars(self.layer2_pars(self.par_layer1(self.par_layer0(sk))))
        fa, fb = self.interaction(a, b)
        ea = self.FCs_sils(self._pool(self.layer4_sils(fa), seqL))
        eb = self.FCs_pars(self._pool(self.layer4_pars(fb), seqL))
        embeddings = torch.cat((ea, eb), dim=-1)
        logits = torch.cat((self.BNNecks_sils(ea)[1], self.BNNecks_pars(eb)[1]), dim=-1)
        return {
            "training_feat": {
                "triplet": {"embeddings": embeddings, "labels": labs},
                "softmax": {"logits": logits, "labels": labs},
            },
            "visual_summary": {"image/inputs": x.reshape(n*t*2, 1, h, w)},
            "inference_feat": {"embeddings": embeddings},
        }
