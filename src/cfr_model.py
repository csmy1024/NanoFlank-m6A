"""Shared-window CFR. One existing BiRNA forward; no label input."""
import hashlib
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
from torch import nn

UPSTREAM_SHA256 = '970f7f10d779273708d3a6c1b3ed33f683d56f303bc823d1c8c92e0ee284aba0'
if hashlib.sha256(Path(__file__).with_name('upstream_train_two_branch.py').read_bytes()).hexdigest() != UPSTREAM_SHA256:
    raise RuntimeError('Pinned upstream trainer bytes changed.')
import upstream_train_two_branch as upstream


class CandidateFlankRetrieval(nn.Module):
    def __init__(self, dim=192, retrieval_dim=64):
        super().__init__()
        self.q = nn.Linear(2*dim, retrieval_dim, bias=False)
        self.k = nn.Linear(dim, retrieval_dim, bias=False)
        self.v = nn.Linear(dim, retrieval_dim, bias=False)
        self.out = nn.Linear(retrieval_dim, dim, bias=False)
        self.distance_bias = nn.Parameter(torch.zeros(6))
        self.a = nn.Parameter(torch.zeros(()))
        self.retrieval_dim = retrieval_dim
        self.last_diagnostics = None
        self.collect_diagnostics = False

    @staticmethod
    def masks(offset, length, valid_rows):
        distance = torch.arange(length, device=offset.device)[None, :] - offset[:, None]
        local = (distance.abs() <= 4) & valid_rows
        outer = (distance.abs() >= 5) & (distance.abs() <= 50) & valid_rows
        # Values outside the six bins are immaterial: they are masked out.
        bins = torch.zeros_like(distance)
        for index, (lo, hi) in enumerate([(-50,-26),(-25,-11),(-10,-5),(5,10),(11,25),(26,50)]):
            bins[(distance >= lo) & (distance <= hi)] = index
        return local, outer, bins

    def forward(self, fused, sequence, signal, candidate, valid=None):
        b, length, dim = fused.shape
        if sequence.shape != fused.shape or signal.shape != fused.shape or candidate.shape != (b,length):
            raise ValueError('CFR expects equal BxLxD branch tensors and BxL candidate mask.')
        if candidate.dtype != torch.bool:
            raise TypeError('candidate must be boolean (the unchanged loss_mask).')
        valid = torch.ones_like(candidate) if valid is None else valid
        if valid.shape != candidate.shape or valid.dtype != torch.bool or (candidate & ~valid).any():
            raise ValueError('Invalid availability mask or candidate at an unavailable position.')
        rows, offsets = candidate.nonzero(as_tuple=True)
        if rows.numel() == 0:
            self.last_diagnostics = {'candidate_count':0, 'alpha':float(self.a.detach().tanh().cpu()), 'empty_outer_count':0}
            return fused
        local, outer, bins = self.masks(offsets, length, valid[rows])
        pooled = (sequence[rows] * local[...,None].to(sequence.dtype)).sum(1) / local.sum(1).clamp_min(1)[:,None]
        query = self.q(torch.cat([pooled, signal[rows, offsets]], -1))
        # Shared K/V projection ONCE per original window, not per candidate view.
        keys, values = self.k(sequence), self.v(sequence)
        scores = (query[:,None,:] * keys[rows]).sum(-1) / math.sqrt(self.retrieval_dim)
        scores = scores + self.distance_bias[bins]
        has_outer = outer.any(1)
        safe_scores = scores.masked_fill(~outer, -torch.inf)
        safe_scores = torch.where(has_outer[:,None], safe_scores, torch.zeros_like(safe_scores))
        attention = torch.softmax(safe_scores.float(), -1).to(values.dtype) * outer.to(values.dtype)
        residual = self.out((attention[...,None] * values[rows]).sum(1))
        delta = torch.zeros_like(fused).index_put((rows, offsets), (self.a.tanh()*residual).to(fused.dtype))
        result = fused + delta
        if self.collect_diagnostics:
          with torch.no_grad():
            self.last_diagnostics = {
                'candidate_count':int(rows.numel()), 'alpha':float(self.a.tanh().cpu()),
                'empty_outer_count':int((~has_outer).sum().cpu()),
                'outer_count_sum':int(outer.sum().cpu()),
                'attention_bin_mass_sum':[float((attention*(bins==j)).sum().cpu()) for j in range(6)],
                'query_norm_sum':float(query.float().norm(dim=-1).sum().cpu()),
            }
        return result


class CFRSequenceSignalModel(upstream.SequenceSignalModel):
    def __init__(self, *args, **kwargs):
        seed = kwargs.get('init_seed', 42)
        super().__init__(*args, **kwargs)
        # Private stream preserves initialization and subsequent dropout RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 44000)
            self.cfr = CandidateFlankRetrieval(self.fusion_dim, 64)

    def forward(self, onehot, signal, candidate):
        b, length, channels = onehot.shape
        if channels != 4 or length > self.max_len or signal.shape != (b,length,12):
            raise ValueError('Expected onehot BxLx4, signal BxLx12, L<=max_len.')
        if candidate.shape != (b,length):
            raise ValueError('Candidate mask must be BxL.')
        if self.seq_encoder == 'birna':
            raw, layer_mix = self._online_birna(onehot)
        else:
            raw, layer_mix = onehot, onehot.new_empty((0,))
        sequence = self.sequence_ffn2(self.sequence_ffn1(self.sequence_in(raw.float())))
        signal_h = self.signal_branch(signal)
        pos = torch.arange(length, device=onehot.device).unsqueeze(0).expand(b,-1)
        context = self.context_norm(self.position_embedding(pos) +
                                    self.candidate_embedding(candidate.long()))
        query = self.context_query(context)
        keys = torch.stack([self.sequence_key(sequence), self.signal_key(signal_h)], dim=2)
        scores = (keys * query.unsqueeze(2)).sum(-1) / math.sqrt(self.fusion_dim)
        weights = torch.softmax(scores + self.modality_bias.view(1,1,2), dim=2)
        fused = self.fused_norm((weights.unsqueeze(-1)*keys).sum(2) + context)
        fused = self.cfr(fused, sequence, signal_h, candidate)
        contextual, _ = self.encoder(fused)
        return self.token_head(contextual).squeeze(-1), weights, layer_mix
