"""SUSTech1K dual-stream ablations. Inputs are paired in the same T,H,W grid."""
import torch
from torch import nn
import torch.nn.functional as F

from ..base_model import BaseModel
from ..modules import (BasicBlock2D, BasicBlockP3D, HorizontalPoolingPyramid,
                       SeparateBNNecks, SeparateFCs, SetBlockWrapper, conv3x3)


def _project(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 1, bias=False),
                         nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class _PrivateShortcut(nn.Sequential):
    """Stage4's main path gets [private, supplement]. Only the shortcut slices."""
    def __init__(self, private, width):
        super().__init__(nn.Conv3d(private, width, 1, bias=False),
                         nn.BatchNorm3d(width))
        self.private = private

    def forward(self, x):
        return super().forward(x[:, :self.private].contiguous())


class _JointBCF(nn.Module):
    """Keep original V2 parameter names in the non-temporal model."""
    def __init__(self, c, h, temporal):
        super().__init__()
        self.sil_proj = _project(c, h)
        self.sk_proj = _project(c, h)
        self.gate = nn.Sequential(
            nn.Conv3d(2*h, h, 1, bias=False), nn.BatchNorm3d(h), nn.ReLU(inplace=True),
            nn.Conv3d(h, 2*h, 1), nn.Sigmoid())
        self.time = (nn.Conv3d(h, h, (3, 1, 1), padding=(1, 0, 0), groups=h,
                               bias=False) if temporal else None)

    def forward(self, sil, sk):
        a, b = self.sil_proj(sil), self.sk_proj(sk)
        z = torch.cat((a, b), dim=1)
        if self.time is None:
            weights = self.gate(z)
        else:
            z = self.gate[2](self.gate[1](self.gate[0](z)))
            # Extra temporal evidence in the gate only. No additional BN.
            weights = self.gate[4](self.gate[3](z + self.time(z)))
        ga, gb = weights.chunk(2, dim=1)
        return torch.cat((sil, ga*b), dim=1), torch.cat((sk, gb*a), dim=1)


class _Receiver(nn.Module):
    """A receiver sees its private stream and exactly one configured source."""
    def __init__(self, c, h):
        super().__init__()
        self.value = _project(c, h)
        self.gate = nn.Sequential(
            nn.Conv3d(c+h, h//2, 1, bias=False), nn.BatchNorm3d(h//2),
            nn.ReLU(inplace=True), nn.Conv3d(h//2, h, 1), nn.Sigmoid())

    def forward(self, target, source):
        value = self.value(source)
        weight = self.gate(torch.cat((target, value), dim=1))
        return torch.cat((target, weight*value), dim=1)


class _DirectionalBCF(nn.Module):
    def __init__(self, c, h, routing):
        super().__init__()
        if routing not in ("self", "both", "sil_to_sk", "sk_to_sil"):
            raise ValueError(routing)
        self.routing = routing
        self.to_sil = _Receiver(c, h)
        self.to_sk = _Receiver(c, h)

    def forward(self, sil, sk):
        src_sil = sk if self.routing in ("both", "sk_to_sil") else sil
        src_sk = sil if self.routing in ("both", "sil_to_sk") else sk
        return self.to_sil(sil, src_sil), self.to_sk(sk, src_sk)


class DeepGaitv2_WideDualV3(BaseModel):
    """Baseline, joint BCF and independently routed BCF share one training interface."""
    def _block(self, block, cin, width, stride, count, private=None):
        if count < 1 or block.expansion != 1:
            raise ValueError("Expected at least one basic block with expansion=1")
        if private is not None:
            if stride != 1:
                raise ValueError("Private projection is only for stride-1 Stage4")
            skip = _PrivateShortcut(private, width)
        elif cin == width and stride == 1:
            skip = nn.Identity()
        else:
            skip = nn.Sequential(
                nn.Conv3d(cin, width, 1, stride=(1, stride, stride), bias=False),
                nn.BatchNorm3d(width))
        layers = [block(cin, width, stride=[stride, stride], downsample=skip)]
        for _ in range(1, count):
            layers.append(block(width, width, stride=[1, 1]))
        return nn.Sequential(*layers)

    def build_network(self, model_cfg):
        cfg = model_cfg["Backbone"]
        f = model_cfg["fusion_cfg"]
        fc, bn = model_cfg["SeparateFCs"], model_cfg["SeparateBNNecks"]
        width = model_cfg["stage4_channels"]
        c, h = 128 * cfg["C"], f["hidden_channels"]
        family, route = f["family"], f["routing"]
        private, temporal = f["private_shortcut"], f["temporal"]
        self.sil_index = model_cfg.get("sil_index", 1)
        self.readout = model_cfg.get("eval_readout", "concat")
        if self.sil_index not in (0, 1) or cfg["in_channels"] != 2 or c != 256:
            raise ValueError("Expected two input channels, sil_index 0/1 and C=2")
        if family not in ("baseline", "joint", "directional"):
            raise ValueError(family)
        if (h != (0 if family == "baseline" else 128) or
                width != (512 if family == "baseline" else 768)):
            raise ValueError("This study fixes 256+0 ->512 or 256+128 ->768")
        if (family == "baseline" and (route != "self" or private or temporal)
                or family == "joint" and route != "both"
                or family == "directional" and (temporal or private)):
            raise ValueError("Inconsistent fusion flags")
        if (fc["in_channels"] != width or fc["out_channels"] != bn["in_channels"]
                or fc["parts_num"] != 16 or bn["parts_num"] != 16):
            raise ValueError("Check HPP, SeparateFCs and BNNecks")
        n1, n2, n3, n4 = cfg["blocks"]

        def stem():
            return SetBlockWrapper(nn.Sequential(conv3x3(1, 64, 1),
                                                   nn.BatchNorm2d(64), nn.ReLU(inplace=True)))

        def first():
            return SetBlockWrapper(self._block(BasicBlock2D, 64, 64, 1, n1))

        self.sil_layer0, self.sil_layer1 = stem(), first()
        self.par_layer0, self.par_layer1 = stem(), first()
        self.layer2_sils = self._block(BasicBlockP3D, 64, 128, 2, n2)
        self.layer3_sils = self._block(BasicBlockP3D, 128, c, 2, n3)
        self.layer2_pars = self._block(BasicBlockP3D, 64, 128, 2, n2)
        self.layer3_pars = self._block(BasicBlockP3D, 128, c, 2, n3)
        if family == "joint":
            self.interaction = _JointBCF(c, h, temporal)
        elif family == "directional":
            self.interaction = _DirectionalBCF(c, h, route)
        else:
            self.interaction = None
        shortcut_c = c if private else None
        self.layer4_sils = self._block(BasicBlockP3D, c+h, width, 1, n4, shortcut_c)
        self.layer4_pars = self._block(BasicBlockP3D, c+h, width, 1, n4, shortcut_c)
        self.FCs_sils, self.FCs_pars = SeparateFCs(**fc), SeparateFCs(**fc)
        self.BNNecks_sils, self.BNNecks_pars = SeparateBNNecks(**bn), SeparateBNNecks(**bn)
        self.HPP = HorizontalPoolingPyramid([16])

    def _features(self, x):
        sil = x[:, :, self.sil_index].unsqueeze(1).contiguous()
        sk = x[:, :, 1-self.sil_index].unsqueeze(1).contiguous()
        a = self.layer3_sils(self.layer2_sils(self.sil_layer1(self.sil_layer0(sil))))
        b = self.layer3_pars(self.layer2_pars(self.par_layer1(self.par_layer0(sk))))
        if self.interaction is not None:
            a, b = self.interaction(a, b)
        # Each call contains unpadded sequences of a single length.
        a = self.HPP(self.layer4_sils(a).max(dim=2)[0])
        b = self.HPP(self.layer4_pars(b).max(dim=2)[0])
        return a, b

    def _pool_sequences(self, x, seqL):
        if seqL is None:
            return self._features(x)
        # OpenGait all_ordered packs a local batch on the time axis.
        lengths = [int(v) for v in torch.as_tensor(seqL).reshape(-1).tolist()]
        if not lengths or min(lengths) <= 0:
            raise ValueError("Invalid sequence lengths")
        if len(lengths) == x.size(0) and all(v == x.size(1) for v in lengths):
            return self._features(x)
        if x.size(0) != 1 or sum(lengths) != x.size(1):
            raise ValueError(f"Expected packed [1,sum(seqL),2,H,W], got {x.shape}, {lengths}")
        if self.training:
            raise ValueError("Use fixed_ordered for training to keep SyncBN calls aligned")
        pairs = [self._features(seq) for seq in x.split(lengths, dim=1)]
        return tuple(torch.cat(part, dim=0) for part in zip(*pairs))

    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs
        x = ipts[0]
        if x.ndim != 5 or x.shape[2] != 2:
            raise ValueError(f"Expected [N,T,2,H,W], got {tuple(x.shape)}")
        fa, fb = self._pool_sequences(x, seqL)
        ea, eb = self.FCs_sils(fa), self.FCs_pars(fb)
        embeddings = torch.cat((ea, eb), dim=-1)
        logits = torch.cat((self.BNNecks_sils(ea)[1], self.BNNecks_pars(eb)[1]), dim=-1)
        out = embeddings
        if not self.training:
            if self.readout == "sil":
                out = ea
            elif self.readout == "sk":
                out = eb
            elif self.readout == "l2":
                out = F.normalize(embeddings.float(), dim=1, eps=1e-8)
            elif self.readout != "concat":
                raise ValueError(self.readout)
        return {
            "training_feat": {"triplet": {"embeddings": embeddings, "labels": labs},
                              "softmax": {"logits": logits, "labels": labs}},
            "visual_summary": {"image/inputs": x.reshape(-1, 1, *x.shape[-2:])},
            "inference_feat": {"embeddings": out},
        }
