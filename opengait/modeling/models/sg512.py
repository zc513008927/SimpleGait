"""SilGuide512 for OpenGait. Input [N,T,2,H,W] with silhouette first."""
import torch
from torch import nn
import torch.nn.functional as F

from ..base_model import BaseModel
from ..modules import (BasicBlock2D, BasicBlockP3D, HorizontalPoolingPyramid,
                       SeparateFCs, SeparateBNNecks, SetBlockWrapper, conv3x3)


def _stage(cin, cout, stride):
    skip = nn.Sequential(
        nn.Conv3d(cin, cout, 1, stride=(1, stride, stride), bias=False),
        nn.BatchNorm3d(cout))
    return BasicBlockP3D(cin, cout, stride=[stride, stride], downsample=skip)


def _encoder():
    # Same two independent 64/128/256/512 paths as the local dual-branch code.
    return nn.Sequential(
        SetBlockWrapper(nn.Sequential(
            conv3x3(1, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))),
        SetBlockWrapper(nn.Sequential(
            BasicBlock2D(64, 64, stride=[1, 1], downsample=nn.Identity()))),
        _stage(64, 128, 2), _stage(128, 256, 2), _stage(256, 512, 1))


def _grad_scale(x, gain):
    """Scale just the gradient on the incoming edge, not the forward signal."""
    return x.detach() + gain * (x - x.detach())


class SilGuide512(BaseModel):
    """Two private paths, optional part-wise Sketch calibration and auxiliary loss."""

    def build_network(self, model_cfg):
        cfg = model_cfg
        bb = cfg['Backbone']
        if (bb['in_channels'] != 2 or bb['C'] != 2 or
                list(bb['blocks']) != [1, 1, 1, 1] or cfg['sil_index'] != 0):
            raise ValueError('Expected [silhouette, Sketch], sil_index=0, C=2, blocks=[1,1,1,1]')
        fc, bn = cfg['SeparateFCs'], cfg['SeparateBNNecks']
        if (fc['in_channels'] != 512 or fc['out_channels'] != 256 or
                bn['in_channels'] != 256 or fc['parts_num'] != 16 or bn['parts_num'] != 16):
            raise ValueError('Expected 16 parts, FC 512->256 and BNNeck input 256')
        self.variant = cfg['variant']
        if self.variant not in ('dual', 'self', 'guided', 'guided_aux'):
            raise ValueError('Unknown SilGuide512 variant')
        self.has_aux = self.variant == 'guided_aux'
        self.readout = cfg.get('readout', 'pair')
        self.sil_weight = float(cfg.get('sil_weight', 0.5))
        self.normalize_parts = cfg.get('normalize_parts', False)
        if not isinstance(self.normalize_parts, bool):
            raise ValueError('normalize_parts must be a YAML boolean')
        self._validate_readout()
        self.sil = _encoder()
        self.sketch = _encoder()
        self.hpp = HorizontalPoolingPyramid([16])
        self.s_fc, self.k_fc = SeparateFCs(**fc), SeparateFCs(**fc)
        self.s_neck, self.k_neck = SeparateBNNecks(**bn), SeparateBNNecks(**bn)
        if self.variant != 'dual':
            h = int(cfg['gate_hidden'])
            self.strength = float(cfg['gate_strength'])
            if not (0 < h <= 512 and 0 < self.strength < 1):
                raise ValueError('Expected 0 < gate_hidden <= 512 and 0 < gate_strength < 1')
            # One shared channel MLP per horizontal part, no batch statistics.
            self.gate = nn.Sequential(nn.Conv1d(512, h, 1, bias=False), nn.ReLU(),
                                      nn.Conv1d(h, 512, 1, bias=False))
        if self.has_aux:
            self.aux_strength = float(cfg['aux_strength'])
            self.aux_grad = float(cfg['aux_grad'])
            if not (0 < self.aux_strength <= 1 and 0 <= self.aux_grad <= 1):
                raise ValueError('Invalid auxiliary strength or gradient scale')
            self.aux_proj = nn.Conv1d(512, 512, 1, bias=False)
            self.a_fc, self.a_neck = SeparateFCs(**fc), SeparateBNNecks(**bn)

    def _validate_readout(self):
        valid = {'sil', 'sketch', 'pair', 'raw_pair', 'raw_sketch'}
        if self.has_aux:
            valid.update(('aux', 'all'))
        if self.readout not in valid:
            raise ValueError('Invalid readout for this variant: ' + str(self.readout))
        if not 0 < self.sil_weight < 1:
            raise ValueError('Use 0 < sil_weight < 1, or a single-head readout')
        if self.sil_weight != 0.5 and self.readout not in ('pair', 'raw_pair'):
            raise ValueError('Non-default sil_weight requires pair or raw_pair')

    def _features(self, x):
        # Both encoders consume [N,1,T,H,W]. Never mix the two data channels.
        s = self.sil(x[:, :, 0].unsqueeze(1).contiguous())
        s = self.hpp(s.max(dim=2)[0])
        k = self.sketch(x[:, :, 1].unsqueeze(1).contiguous())
        k = self.hpp(k.max(dim=2)[0])
        return s, k

    def _sequences(self, x, seqL):
        if seqL is None:
            return self._features(x)
        sizes = [int(v) for v in torch.as_tensor(seqL).reshape(-1).tolist()]
        if not sizes or min(sizes) <= 0:
            raise ValueError('Sequence lengths must be positive')
        if sizes == [x.size(1)] * x.size(0):
            return self._features(x)
        if self.training or x.size(0) != 1 or sum(sizes) != x.size(1):
            raise ValueError('Use fixed_ordered for training and packed [1,sum(T),2,H,W] for test')
        # Split before P3D to avoid receptive fields spanning adjacent identities.
        parts = [self._features(seq) for seq in x.split(sizes, dim=1)]
        return tuple(torch.cat(items, dim=0) for items in zip(*parts))

    def _select(self, s, k):
        if self.variant == 'dual':
            return k
        # Same gate and same stop-gradient in S1/S2. Only the context changes.
        context = (k if self.variant == 'self' else s).detach()
        context = F.layer_norm(context.transpose(1, 2).float(), (512,)).transpose(1, 2)
        logits = self.gate(context.to(dtype=k.dtype))
        return k * (1.0 + self.strength * torch.tanh(logits))

    def _auxiliary(self, s, selected):
        anchor = s.detach()
        z = self.aux_proj(_grad_scale(selected, self.aux_grad))
        # Match scales per part in FP32. The residual magnitude is bounded by
        # aux_strength * ||anchor||, even for a nearly zero projected vector.
        delta = F.normalize(z.float(), p=2, dim=1, eps=1e-6)
        magnitude = torch.norm(anchor.float(), p=2, dim=1, keepdim=True)
        return (anchor.float() + self.aux_strength * magnitude * delta).to(dtype=s.dtype)

    def _evaluate(self, s, k):
        self._validate_readout()
        mode = self.readout
        def encode(fc, x):
            e = fc(x)
            return F.normalize(e.float(), p=2, dim=1, eps=1e-6) if self.normalize_parts else e

        if mode == 'sil':
            return encode(self.s_fc, s)
        selected = k if mode in ('raw_pair', 'raw_sketch') else self._select(s, k)
        if mode in ('sketch', 'raw_sketch'):
            return encode(self.k_fc, selected)
        if mode in ('aux', 'all'):
            a = encode(self.a_fc, self._auxiliary(s, selected))
            if mode == 'aux':
                return a
        es, ek = encode(self.s_fc, s), encode(self.k_fc, selected)
        if mode == 'all':
            return torch.cat((es, ek, a), dim=-1)
        # Standard OpenGait euc: arithmetic mean of per-part Euclidean distances.
        # For w=0.5 the unmodified FC outputs are returned byte-for-byte.
        if self.sil_weight != 0.5:
            es = es * (2.0 * self.sil_weight)
            ek = ek * (2.0 * (1.0 - self.sil_weight))
        return torch.cat((es, ek), dim=-1)

    def forward(self, inputs):
        ipts, labels, _, _, seqL = inputs
        x = ipts[0]
        if x.ndim != 5 or x.size(2) != 2 or x.size(1) == 0:
            raise ValueError('Expected [N,T,2,H,W], T>0, channel 0 silhouette, channel 1 Sketch')
        s, k = self._sequences(x, seqL)
        if not self.training:
            # No auxiliary projection, third FC or classification neck in pair mode.
            return {'inference_feat': {'embeddings': self._evaluate(s, k)},
                    'training_feat': {}, 'visual_summary': {}}
        selected = self._select(s, k)
        es, ek = self.s_fc(s), self.k_fc(selected)
        embeddings = [es, ek]
        logits = [self.s_neck(es)[1], self.k_neck(ek)[1]]
        if self.has_aux:
            ea = self.a_fc(self._auxiliary(s, selected))
            embeddings.append(ea)
            logits.append(self.a_neck(ea)[1])
        emb = torch.cat(embeddings, dim=-1)
        return {
            'training_feat': {
                'triplet': {'embeddings': emb, 'labels': labels},
                'softmax': {'logits': torch.cat(logits, dim=-1), 'labels': labels}},
            'visual_summary': {'image/inputs': x.reshape(-1, 1, *x.shape[-2:])},
            'inference_feat': {'embeddings': emb}}
