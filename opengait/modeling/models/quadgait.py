"""Four-head SUSTech1K experiments, paired silhouette and Sketch."""
import torch
from torch import nn
import torch.nn.functional as F
from ..base_model import BaseModel
from ..modules import (BasicBlock2D, BasicBlockP3D, HorizontalPoolingPyramid,
                       SeparateFCs, SeparateBNNecks, SetBlockWrapper, conv3x3)


def gradient_scale(x, gain):
    if gain == 1:
        return x
    return x.detach() + gain * (x - x.detach())


def temporal_difference(x):
    # Called only within one trajectory or a batch of equal-length trajectories.
    return torch.cat((x[:, :, 1:] - x[:, :, :-1], torch.zeros_like(x[:, :, :1])), dim=2)


def project(cin, cout, late=False):
    conv, bn = (nn.Conv1d, nn.BatchNorm1d) if late else (nn.Conv3d, nn.BatchNorm3d)
    return nn.Sequential(conv(cin, cout, 1, bias=False), bn(cout), nn.ReLU(inplace=True))


def stage(cin, cout, stride=1):
    skip = nn.Sequential(nn.Conv3d(cin, cout, 1, stride=(1, stride, stride), bias=False),
                         nn.BatchNorm3d(cout))
    return BasicBlockP3D(cin, cout, stride=[stride, stride], downsample=skip)


def encoder():
    return nn.Sequential(
        SetBlockWrapper(nn.Sequential(conv3x3(1, 64, 1), nn.BatchNorm2d(64),
                                      nn.ReLU(inplace=True))),
        SetBlockWrapper(nn.Sequential(BasicBlock2D(64, 64, stride=[1, 1],
                                                    downsample=nn.Identity()))),
        stage(64, 128, 2), stage(128, 256, 2))


class QuadGait(BaseModel):
    def build_network(self, model_cfg):
        cfg = model_cfg
        bb = cfg['Backbone']
        if bb['in_channels'] != 2 or bb['C'] != 2 or list(bb['blocks']) != [1, 1, 1, 1]:
            raise ValueError("QuadGait expects C=2, paired input and blocks=[1,1,1,1]")
        self.mode = cfg['variant']
        self.gain = float(cfg['gradient_scale'])
        self.sil_index = cfg['sil_index']
        self.readout = str(cfg.get('eval_heads', '1234'))
        if self.mode not in ('df', 'pcd', 'sm', 'late', 'repeat'):
            raise ValueError(self.mode)
        if not 0 <= self.gain <= 1 or self.sil_index not in (0, 1):
            raise ValueError('Invalid gradient_scale or sil_index')
        if not self.readout or not set(self.readout) <= set('1234') or len(set(self.readout)) != len(self.readout):
            raise ValueError('Use a subset of 1234 without repeated heads')
        fc, bn = cfg['SeparateFCs'], cfg['SeparateBNNecks']
        if (fc['in_channels'] != 512 or fc['out_channels'] != bn['in_channels']
                or fc['parts_num'] != 16 or bn['parts_num'] != 16):
            raise ValueError('Check FC and BNNeck shapes')
        self.sil_encoder, self.sk_encoder = encoder(), encoder()
        late = self.mode == 'late'
        self.stage4 = nn.ModuleList([stage(256, 512) for _ in range(2 if late else 4)])
        self.hpp = HorizontalPoolingPyramid([16])
        c = 512 if late else 256
        if self.mode in ('pcd', 'late'):
            self.align_a, self.align_b = project(c, c, late), project(c, c, late)
        self.fuse3 = project(2*c, c, late)
        self.fuse4 = project(c if self.mode == 'df' else 2*c, c, late)
        self.fcs = nn.ModuleList([SeparateFCs(**fc) for _ in range(4)])
        self.necks = nn.ModuleList([SeparateBNNecks(**bn) for _ in range(4)])

    def _fusion(self, a, b):
        a, b = gradient_scale(a, self.gain), gradient_scale(b, self.gain)
        if self.mode == 'df':
            u, v = torch.cat((a, b), 1), a + b
        elif self.mode == 'repeat':
            u = v = torch.cat((a, b), 1)
        elif self.mode == 'sm':
            u = torch.cat((a, b), 1)
            v = torch.cat((temporal_difference(a), temporal_difference(b)), 1)
        else:
            x, y = self.align_a(a), self.align_b(b)
            if self.mode == 'pcd':
                u = torch.cat(((x+y)*0.5, x*y), 1)
                v = torch.cat((F.relu(x-y), F.relu(y-x)), 1)
            else:
                u = torch.cat((a, b), 1)
                v = torch.cat((x-y, x*y), 1)
        return self.fuse3(u), self.fuse4(v)

    def _pool(self, idx, x):
        return self.hpp(self.stage4[idx](x).max(dim=2)[0])

    def _extract(self, x):
        a = self.sil_encoder(x[:, :, self.sil_index].unsqueeze(1).contiguous())
        b = self.sk_encoder(x[:, :, 1-self.sil_index].unsqueeze(1).contiguous())
        p, q = self._pool(0, a), self._pool(1, b)
        if self.mode == 'late':
            r, s = self._fusion(p, q)
        else:
            u, v = self._fusion(a, b)
            r, s = self._pool(2, u), self._pool(3, v)
        return p, q, r, s

    def _sequences(self, x, seqL):
        if seqL is None:
            return self._extract(x)
        lengths = [int(i) for i in torch.as_tensor(seqL).reshape(-1).tolist()]
        if not lengths or min(lengths) <= 0:
            raise ValueError('Invalid sequence lengths')
        if lengths == [x.size(1)] * x.size(0):
            return self._extract(x)
        if self.training or x.size(0) != 1 or sum(lengths) != x.size(1):
            raise ValueError('Train with fixed_ordered. Packed evaluation expects [1,sum(seqL),2,H,W]')
        # Split before P3D, temporal differences and pooling.
        parts = [self._extract(seq) for seq in x.split(lengths, dim=1)]
        return tuple(torch.cat(branch, 0) for branch in zip(*parts))

    def forward(self, inputs):
        ipts, labels, _, _, seqL = inputs
        x = ipts[0]
        if x.ndim != 5 or x.shape[2] != 2:
            raise ValueError(f'Expected [N,T,2,H,W], got {tuple(x.shape)}')
        features = self._sequences(x, seqL)
        emb = [fc(f) for fc, f in zip(self.fcs, features)]
        logits = torch.cat([neck(e)[1] for neck, e in zip(self.necks, emb)], -1)
        all_emb = torch.cat(emb, -1)
        out = all_emb if self.training or self.readout == '1234' else torch.cat(
            [emb[int(i)-1] for i in self.readout], -1)
        return {
            'training_feat': {'triplet': {'embeddings': all_emb, 'labels': labels},
                              'softmax': {'logits': logits, 'labels': labels}},
            'visual_summary': {'image/inputs': x.reshape(-1, 1, *x.shape[-2:])},
            'inference_feat': {'embeddings': out}
        }
