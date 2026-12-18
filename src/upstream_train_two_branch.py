#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Two-branch candidate-token predictor: sequence encoding + Signal/BSE.

Derived from the user's train_101mer_token_localglobal_birna_ablation.py.
SOURCE_SHA256 = e8f8f4cd931a73c63a2653cc6e3cf8e3c20140133774284780a4fb7aceb89c08

Actual removals, NOT zero-weight ablations:
  * no local branch, no Conv1d, no k=3/5/7 modules;
  * no BiRNA auxiliary head, loss, optimizer parameters or metrics;
  * no V1/V2/V3/V4 residual or FiLM machinery.

--seq_encoder birna: last-M learnable mixture, last-K blocks fine-tuning.
--seq_encoder onehot: raw 4D one-hot -> LN/Linear -> SAME two FFNs.
Only the sequence encoder/input dimension differs. Signal branch, 2-way
context-query gate, BiLSTM, token head, ASL/localization and data are shared.

Development defaults to validation-only and NEVER creates a data split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset

SOURCE_SHA256 = "e8f8f4cd931a73c63a2653cc6e3cf8e3c20140133774284780a4fb7aceb89c08"
PACKAGE_VERSION = "two_branch_no_local_no_aux_v1"
DEFAULT_SPLIT_SHA256 = "4d3fcef5b7518befe9afa03a3b55500867af551b4b13425a473393879998cabe"

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path

def limit_indices(indices, limit: int, seed: int):
    idx = np.asarray(indices, dtype=np.int64)
    if limit <= 0 or limit >= len(idx):
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=limit, replace=False))

class OnlineBiRNADataset(Dataset):
    def __init__(self, data_dir: Path, indices, stat_mean, stat_std):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.onehot = np.load(require_file(data_dir / "X_seq.npy"), mmap_mode="r")
        self.stat = np.load(require_file(data_dir / "X_stat.npy"), mmap_mode="r")
        self.bse = np.load(require_file(data_dir / "X_bse.npy"), mmap_mode="r")
        self.y = np.load(require_file(data_dir / "y_token.npy"), mmap_mode="r")
        self.candidate = np.load(require_file(data_dir / "loss_mask.npy"), mmap_mode="r")
        self.stat_mean = np.asarray(stat_mean, dtype=np.float32)
        self.stat_std = np.asarray(stat_std, dtype=np.float32)

        n = len(self.onehot)
        shapes = {
            "onehot": self.onehot.shape,
            "stat": self.stat.shape,
            "bse": self.bse.shape,
            "y": self.y.shape,
            "candidate": self.candidate.shape,
        }
        if any(shape[0] != n for shape in shapes.values()):
            raise ValueError(f"Input row counts do not match: {shapes}")
        if self.onehot.ndim != 3 or self.onehot.shape[-1] != 4:
            raise ValueError(f"X_seq.npy must be N x L x 4, got {self.onehot.shape}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        onehot = np.asarray(self.onehot[i], dtype=np.float32)
        stat = np.asarray(self.stat[i], dtype=np.float32)
        bse = np.asarray(self.bse[i], dtype=np.float32)
        y = np.asarray(self.y[i], dtype=np.float32)
        candidate = np.asarray(self.candidate[i], dtype=np.bool_)

        stat = (stat - self.stat_mean) / self.stat_std
        signal = np.concatenate([stat, bse], axis=-1).astype(np.float32, copy=False)
        return (
            torch.from_numpy(onehot.copy()),
            torch.from_numpy(signal.copy()),
            torch.from_numpy(y.copy()),
            torch.from_numpy(candidate.copy()),
        )

class ResidualFFN(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.ffn(self.norm(x))

def first_3d_tensor(obj: Any) -> torch.Tensor | None:
    """Find the first B x L x H tensor in a custom layer output."""
    if torch.is_tensor(obj):
        return obj if obj.ndim == 3 else None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = first_3d_tensor(item)
            if found is not None:
                return found
    if isinstance(obj, dict):
        for item in obj.values():
            found = first_3d_tensor(item)
            if found is not None:
                return found
    return None

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(self, logits, targets, valid_mask):
        logits = logits[valid_mask].float()
        targets = targets[valid_mask].float()
        if logits.numel() == 0:
            raise RuntimeError("Current batch has no candidate A; check loss_mask")
        p = torch.sigmoid(logits)
        p_pos = p
        p_neg = 1.0 - p
        if self.clip > 0:
            p_neg = (p_neg + self.clip).clamp(max=1.0)
        log_likelihood = (
            targets * torch.log(p_pos.clamp_min(self.eps))
            + (1.0 - targets) * torch.log(p_neg.clamp_min(self.eps))
        )
        pt = p_pos * targets + p_neg * (1.0 - targets)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
        weight = torch.pow(1.0 - pt, gamma)
        return -(weight * log_likelihood).mean()

def masked_bce(logits, targets, valid_mask):
    return F.binary_cross_entropy_with_logits(
        logits[valid_mask].float(),
        targets[valid_mask].float(),
    )

def localization_loss(logits, targets, candidate_mask):
    valid_rows = ((targets > 0.5) & candidate_mask).any(dim=1)
    if not valid_rows.any():
        return logits.sum() * 0.0
    logits = logits[valid_rows].float()
    targets = targets[valid_rows]
    candidate_mask = candidate_mask[valid_rows]
    masked_logits = logits.masked_fill(~candidate_mask, -1e9)
    log_prob = F.log_softmax(masked_logits, dim=1)
    positive = (targets > 0.5) & candidate_mask
    positive_count = positive.sum(dim=1, keepdim=True).clamp_min(1)
    target_dist = positive.float() / positive_count.float()
    return -(target_dist * log_prob).sum(dim=1).mean()

def compute_stat_normalization(data_dir: Path, train_idx, seed: int, max_rows=200_000):
    stat = np.load(data_dir / "X_stat.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    idx = np.asarray(train_idx, dtype=np.int64)
    if len(idx) > max_rows:
        idx = rng.choice(idx, max_rows, replace=False)
    sample = np.asarray(stat[idx], dtype=np.float32)
    mean = sample.mean(axis=(0, 1)).reshape(1, -1)
    std = sample.std(axis=(0, 1)).reshape(1, -1)
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)

def best_f1_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    index = int(np.nanargmax(f1))
    return float(thresholds[index]), float(f1[index])

def candidate_token_metrics(y_true, y_prob, threshold):
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if np.unique(y_true).size < 2:
        raise ValueError("Candidate-token evaluation contains only one class")
    pred = y_prob >= threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum((~pred) & (y_true == 1)))
    tn = int(np.sum((~pred) & (y_true == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": float((tp + tn) / max(len(y_true), 1)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "threshold": float(threshold),
        "n_candidate_tokens": int(len(y_true)),
        "n_positive_candidate_tokens": int(y_true.sum()),
        "positive_fraction": float(y_true.mean()),
        "random_pr_baseline": float(y_true.mean()),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path: Path, value: Any) -> None:
    """Atomic small-file write. Never writes into the input data directory."""
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seq_encoder', choices=['birna', 'onehot'], required=True)
    p.add_argument('--data_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--split_npz', required=True)
    p.add_argument('--model_dir', default='')
    p.add_argument('--code_parent', default='')
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--grad_accum', type=int, default=16)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--head_lr', type=float, default=1e-4)
    p.add_argument('--birna_lr', type=float, default=1e-5)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--fusion_dim', type=int, default=192)
    p.add_argument('--hidden', type=int, default=96)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--max_len', type=int, default=101)
    p.add_argument('--mix_last_n', type=int, default=None)
    p.add_argument('--unfreeze_last_n', type=int, default=None)
    p.add_argument('--birna_train_mode', choices=['legacy', 'eval'], default='legacy',
                   help='legacy: K=0 backbone eval, K>0 backbone train, as original. '
                        'eval: backbone dropout off also when K>0; does NOT freeze gradients.')
    p.add_argument('--loss', choices=['asl', 'bce'], default='asl')
    p.add_argument('--gamma_neg', type=float, default=4.0)
    p.add_argument('--gamma_pos', type=float, default=1.0)
    p.add_argument('--asl_clip', type=float, default=0.05)
    p.add_argument('--lambda_loc', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--amp', type=int, choices=[0, 1], default=1)
    p.add_argument('--amp_dtype', choices=['bfloat16', 'float16'], default='bfloat16')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--skip_independent_test', type=int, choices=[0, 1], default=1)
    p.add_argument('--expected_split_sha256', default=DEFAULT_SPLIT_SHA256)
    p.add_argument('--expected_n', type=int, default=308613)
    p.add_argument('--norm_max_rows', type=int, default=200000)
    p.add_argument('--log_every', type=int, default=1000,
                   help='Progress every N microbatches, plus first/last batch.')
    p.add_argument('--smoke_test', type=int, choices=[0, 1], default=0)
    p.add_argument('--train_limit', type=int, default=0)
    p.add_argument('--val_limit', type=int, default=0)
    p.add_argument('--max_train_steps', type=int, default=0,
                   help='Smoke only: total optimizer steps; not used for formal runs.')
    p.add_argument('--cls_id', type=int, default=2)
    p.add_argument('--sep_id', type=int, default=3)
    p.add_argument('--a_id', type=int, default=5)
    p.add_argument('--c_id', type=int, default=6)
    p.add_argument('--g_id', type=int, default=7)
    p.add_argument('--t_id', type=int, default=8)
    args = p.parse_args(argv)
    if args.mix_last_n is None:
        args.mix_last_n = 2 if args.seq_encoder == 'birna' else 1
    if args.unfreeze_last_n is None:
        args.unfreeze_last_n = 4 if args.seq_encoder == 'birna' else 0
    if args.seq_encoder == 'onehot':
        if args.mix_last_n != 1 or args.unfreeze_last_n != 0:
            p.error('onehot has no BiRNA layers: use M=1, K=0 (or omit both).')
    elif not args.model_dir or not args.code_parent:
        p.error('birna requires --model_dir and --code_parent.')
    if args.mix_last_n < 1 or args.unfreeze_last_n < 0:
        p.error('M must be >=1; K must be >=0.')
    if min(args.batch_size, args.grad_accum, args.epochs, args.patience, args.norm_max_rows) < 1:
        p.error('batch_size/grad_accum/epochs/patience/norm_max_rows must be positive.')
    if args.num_workers < 0 or args.log_every < 0:
        p.error('num_workers/log_every must be nonnegative.')
    if not 0 <= args.dropout < 1 or args.lambda_loc < 0:
        p.error('dropout must be in [0,1); lambda_loc >=0.')
    if args.smoke_test:
        if not (0 < args.train_limit <= 512 and 0 < args.val_limit <= 256
                and 0 < args.max_train_steps <= 32 and args.epochs == 1
                and args.skip_independent_test == 1):
            p.error('Smoke requires epochs=1, train_limit 1..512, val_limit 1..256, '
                    'max_train_steps 1..32, skip_independent_test=1.')
    elif args.train_limit or args.val_limit or args.max_train_steps:
        p.error('Subset/step limits require --smoke_test 1; formal runs cannot be partial.')
    return args


class SequenceSignalModel(nn.Module):
    """Exactly TWO modalities. No local CNN, no branch-specific prediction head."""
    def __init__(self, seq_encoder='birna', model_dir='', code_parent='',
                 fusion_dim=192, hidden=96, dropout=.3, max_len=101,
                 mix_last_n=2, unfreeze_last_n=4, token_ids=(2,3,5,6,7,8),
                 birna_train_mode='legacy', init_seed=42, _test_backbone=None):
        super().__init__()
        if seq_encoder not in ('birna', 'onehot'):
            raise ValueError(seq_encoder)
        self.seq_encoder = seq_encoder
        self.fusion_dim = int(fusion_dim)
        self.max_len = int(max_len)
        self.mix_last_n = int(mix_last_n) if seq_encoder == 'birna' else 1
        self.unfreeze_last_n = int(unfreeze_last_n) if seq_encoder == 'birna' else 0
        self.birna_train_mode = birna_train_mode
        self._captured = {}
        self._hook_handles = []

        # Encoder/projection initializations use isolated CPU RNG streams.
        # Thus shared downstream layers begin with the same weights for a fixed
        # init_seed regardless of encoder choice or number of mixed layers.
        if seq_encoder == 'birna':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(init_seed + 11000)
                if _test_backbone is not None:
                    self.birna = _test_backbone  # synthetic unit tests only
                else:
                    if code_parent not in sys.path:
                        sys.path.insert(0, code_parent)
                    from birna_bert.bert_layers import BertForMaskedLM
                    mlm = BertForMaskedLM.from_pretrained(model_dir, low_cpu_mem_usage=False)
                    self.birna = mlm.bert
                    del mlm  # the pretrained MLM prediction head is not part of this model
            if not hasattr(self.birna, 'encoder') or not hasattr(self.birna.encoder, 'layer'):
                raise RuntimeError('Expected custom BiRNA bert.encoder.layer.')
            layers = self.birna.encoder.layer
            if not 1 <= self.mix_last_n <= len(layers):
                raise ValueError('mix_last_n outside available BiRNA layers.')
            if not 0 <= self.unfreeze_last_n <= len(layers):
                raise ValueError('unfreeze_last_n outside available BiRNA layers.')
            self.birna.requires_grad_(False)
            if self.unfreeze_last_n:
                for layer in layers[-self.unfreeze_last_n:]:
                    layer.requires_grad_(True)
                if hasattr(self.birna.encoder, 'layernorm'):
                    self.birna.encoder.layernorm.requires_grad_(True)
            self.sequence_input_dim = int(getattr(self.birna.config, 'hidden_size', 768))
            self.cls_id, self.sep_id, a_id, c_id, g_id, t_id = token_ids
            self.register_buffer('base_to_token', torch.tensor([a_id,c_id,g_id,t_id], dtype=torch.long))
            self.layer_mix_logits = nn.Parameter(torch.zeros(self.mix_last_n),
                                                 requires_grad=self.mix_last_n > 1)
            for j in range(len(layers)-self.mix_last_n, len(layers)):
                self._hook_handles.append(layers[j].register_forward_hook(self._make_hook(j)))
        else:
            if _test_backbone is not None:
                raise ValueError('onehot must not construct/receive a BiRNA backbone.')
            self.sequence_input_dim = 4

        # Identical adapter operator sequence: only input dimension changes.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed + 22000)
            self.sequence_in = nn.Sequential(
                nn.LayerNorm(self.sequence_input_dim),
                nn.Linear(self.sequence_input_dim, fusion_dim),
                nn.GELU(), nn.Dropout(dropout),
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed + 33000)
            self.sequence_ffn1 = ResidualFFN(fusion_dim, dropout)
            self.sequence_ffn2 = ResidualFFN(fusion_dim, dropout)
            self.signal_branch = nn.Sequential(
                nn.Linear(12, fusion_dim), nn.LayerNorm(fusion_dim),
                nn.GELU(), nn.Dropout(dropout), ResidualFFN(fusion_dim, dropout),
            )
            self.position_embedding = nn.Embedding(max_len, fusion_dim)
            self.candidate_embedding = nn.Embedding(2, fusion_dim)
            self.context_norm = nn.LayerNorm(fusion_dim)
            self.sequence_key = nn.Linear(fusion_dim, fusion_dim, bias=False)
            self.signal_key = nn.Linear(fusion_dim, fusion_dim, bias=False)
            self.context_query = nn.Linear(fusion_dim, fusion_dim, bias=False)
            self.modality_bias = nn.Parameter(torch.zeros(2))
            self.fused_norm = nn.LayerNorm(fusion_dim)
            self.encoder = nn.LSTM(fusion_dim, hidden, num_layers=1,
                                   batch_first=True, bidirectional=True)
            self.token_head = nn.Sequential(
                nn.LayerNorm(hidden*2), nn.Linear(hidden*2, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, 1),
            )
        self.train(True)

    @property
    def birna_layers(self):
        # Property avoids registering duplicate aliases in state_dict.
        return self.birna.encoder.layer if self.seq_encoder == 'birna' else ()

    def train(self, mode=True):
        super().train(mode)
        if self.seq_encoder == 'birna' and (
                self.unfreeze_last_n == 0 or self.birna_train_mode == 'eval'):
            self.birna.eval()
        return self

    def _make_hook(self, index):
        def hook(_module, _inputs, output):
            h = first_3d_tensor(output)
            if h is None and torch.is_tensor(output) and output.ndim == 2:
                b, length = self._hook_batch_size, self._hook_seq_len
                if output.shape[0] == b*length:
                    h = output.reshape(b, length, output.shape[-1])
            if h is None:
                raise RuntimeError(f'Cannot restore hidden output of BiRNA block {index}.')
            self._captured[index] = h  # retain autograd for last-K updates
        return hook

    def _make_input_ids(self, onehot):
        ids = self.base_to_token[onehot.argmax(dim=-1).long()]
        b = ids.shape[0]
        cls = torch.full((b,1), self.cls_id, dtype=torch.long, device=ids.device)
        sep = torch.full((b,1), self.sep_id, dtype=torch.long, device=ids.device)
        ids = torch.cat([cls, ids, sep], dim=1)
        return ids, torch.ones_like(ids)

    def _online_birna(self, onehot):
        input_ids, attention_mask = self._make_input_ids(onehot)
        self._hook_batch_size, self._hook_seq_len = input_ids.shape
        self._captured.clear()
        grad_context = torch.no_grad() if self.unfreeze_last_n == 0 else nullcontext()
        try:
            with grad_context:
                self.birna(input_ids=input_ids, attention_mask=attention_mask)
            wanted = range(len(self.birna_layers)-self.mix_last_n, len(self.birna_layers))
            parts = []
            for j in wanted:
                h = self._captured[j]
                if h.shape != (onehot.shape[0], onehot.shape[1]+2, self.sequence_input_dim):
                    raise RuntimeError(f'Unexpected BiRNA hidden shape: {tuple(h.shape)}')
                parts.append(h[:,1:1+onehot.shape[1],:])
            # Deliberately OUTSIDE no_grad: frozen backbone + learned mixture
            # must still allow gradients to the layer-mixture weights.
            weights = torch.softmax(self.layer_mix_logits.float(), dim=0)
            stacked = torch.stack(parts, dim=0)
            mixed = (stacked * weights.to(stacked.dtype).view(-1,1,1,1)).sum(dim=0)
            return mixed, weights
        finally:
            self._captured.clear()  # do not retain previous batch graph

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
        contextual, _ = self.encoder(fused)
        return self.token_head(contextual).squeeze(-1), weights, layer_mix

    def parameter_counts(self):
        bparams = list(self.birna.parameters()) if self.seq_encoder == 'birna' else []
        return {
            'total': sum(p.numel() for p in self.parameters()),
            'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad),
            'backbone_total': sum(p.numel() for p in bparams),
            'backbone_trainable': sum(p.numel() for p in bparams if p.requires_grad),
            'local_branch_present': False, 'auxiliary_head_present': False,
            'n_modalities': 2,
        }


def validate_inputs(args):
    data = Path(args.data_dir)
    files = ['X_seq.npy','X_stat.npy','X_bse.npy','y_token.npy','loss_mask.npy']
    expected_tail = [(args.max_len,4),(args.max_len,8),(args.max_len,4),
                     (args.max_len,),(args.max_len,)]
    snapshot = {}
    n = None
    for name, tail in zip(files, expected_tail):
        path = require_file(data/name)
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        if n is None:
            n = int(x.shape[0])
        if x.shape != (n, *tail):
            raise ValueError(f'Wrong array shape: {name}: {x.shape}; expected {(n,*tail)}')
        if x.dtype.kind not in 'biuf':
            raise ValueError(f'Non-numeric dtype: {path}')
        st = path.stat()
        snapshot[name] = {'shape':list(x.shape),'dtype':str(x.dtype),
                          'size_bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
    if args.expected_n > 0 and n != args.expected_n:
        raise ValueError(f'N={n}, expected {args.expected_n}; do not use old data.')
    return n, snapshot


def load_fixed_indices(args, n, *, _np_load=np.load):
    path = require_file(Path(args.split_npz))
    digest = sha256_file(path)
    if args.expected_split_sha256 and digest != args.expected_split_sha256:
        raise ValueError(f'Split SHA256 mismatch: {digest}')
    # Never iterate z.files or load every member; no-test only decodes train/val.
    keys = [f'fold{args.fold}_train_idx', f'fold{args.fold}_val_idx']
    if not args.skip_independent_test:
        keys.append('independent_test_idx')
    out = []
    with _np_load(path, allow_pickle=False) as z:
        for key in keys:
            x = np.asarray(z[key])
            if x.ndim != 1 or x.dtype != np.dtype('int64') or len(x) == 0:
                raise ValueError(f'{key}: expected nonempty 1D int64 indices.')
            if x.min() < 0 or x.max() >= n or len(np.unique(x)) != len(x):
                raise ValueError(f'{key}: duplicate/out-of-range indices.')
            out.append(x)
    for i in range(len(out)):
        for j in range(i):
            if np.intersect1d(out[i], out[j]).size:
                raise ValueError('Supplied split has overlapping raw row indices.')
    provenance = {'split_sha256':digest,'decoded_npz_members':keys,
                  'counts':{k:len(v) for k,v in zip(keys,out)},
                  'index_sha256':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in zip(keys,out)}}
    train = limit_indices(out[0], args.train_limit, args.seed+1000+args.fold)
    val = limit_indices(out[1], args.val_limit, args.seed+2000+args.fold)
    test = out[2] if len(out) == 3 else None
    return train, val, test, provenance


def make_loader(data_dir, indices, stat_mean, stat_std, args, shuffle, device):
    dataset = OnlineBiRNADataset(data_dir, indices, stat_mean, stat_std)
    g = torch.Generator().manual_seed(args.seed+args.fold+(5000 if shuffle else 6000))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=device.type=='cuda',
                      persistent_workers=args.num_workers>0, drop_last=shuffle,
                      generator=g)


@torch.no_grad()
def evaluate(model, loader, device, use_amp, amp_dtype, log_every=0, role='validation'):
    model.eval()
    all_y, all_prob = [], []
    hit1 = hit3 = hit5 = 0
    rr = 0.0
    n_windows = cand_sum = modality_count = 0
    modality_sum = torch.zeros(2, dtype=torch.float64)
    last_mix = []
    start = time.monotonic()
    for batch_id, (onehot, signal, y, candidate) in enumerate(loader, 1):
        onehot, signal, y, candidate = [x.to(device, non_blocking=True)
                                       for x in (onehot, signal, y, candidate)]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=use_amp and device.type=='cuda'):
            logits, weights, mix = model(onehot, signal, candidate)
        prob = torch.sigmoid(logits.float())
        if not torch.isfinite(prob).all():
            raise FloatingPointError('Nonfinite evaluation probabilities.')
        all_y.append(y[candidate].cpu().numpy().astype(np.uint8, copy=False))
        all_prob.append(prob[candidate].cpu().numpy().astype(np.float32, copy=False))
        cw = weights[candidate].float().cpu()
        modality_sum += cw.sum(0, dtype=torch.float64)
        modality_count += len(cw)
        last_mix = mix.detach().float().cpu().tolist()
        order = logits.float().masked_fill(~candidate,-1e9).argsort(dim=1,descending=True)
        positives = ((y>.5)&candidate).gather(1,order)
        # Equivalent first-positive-rank statistics, batched to avoid 1 GPU sync/window.
        valid = positives.any(1)
        ranks = positives.long().argmax(1)[valid]+1
        hit1 += int((ranks<=1).sum().item())
        hit3 += int((ranks<=3).sum().item())
        hit5 += int((ranks<=5).sum().item())
        rr += float((1.0/ranks.double()).sum().item())
        n_windows += int(valid.sum().item())
        cand_sum += int(candidate.sum(1)[valid].sum().item())
        if log_every and (batch_id==1 or batch_id%log_every==0 or batch_id==len(loader)):
            print(f'[EVAL {role}] {batch_id}/{len(loader)} batches; '
                  f'{time.monotonic()-start:.1f}s', flush=True)
    if not all_y or sum(len(x) for x in all_y)==0:
        raise RuntimeError('Evaluation has no candidate tokens.')
    means = modality_sum / max(modality_count,1)
    loc = {'top1_hit_rate':hit1/max(n_windows,1), 'top3_hit_rate':hit3/max(n_windows,1),
           'top5_hit_rate':hit5/max(n_windows,1),'mrr':rr/max(n_windows,1),
           'n_windows':n_windows,'mean_candidate_A_per_window':cand_sum/max(n_windows,1)}
    gate = {'sequence_weight':float(means[0]),'signal_bse_weight':float(means[1]),
            'n_candidate_tokens':modality_count,'sequence_encoder':model.seq_encoder}
    return np.concatenate(all_y), np.concatenate(all_prob), loc, gate, last_mix


def evaluate_to_metrics(model, loader, device, args, dtype, threshold=None, role='validation'):
    y, p, loc, gate, mix = evaluate(model, loader, device, bool(args.amp), dtype,
                                   args.log_every, role)
    if threshold is None:
        threshold, _ = best_f1_threshold(y,p)
    return {'candidate_token':candidate_token_metrics(y,p,threshold),
            'localization':loc,'modality_attention':gate,
            'last_layer_mix_weights':mix}, float(threshold)


def torch_load_own_checkpoint(path):
    # Only call this on checkpoints produced locally by this script, never untrusted input.
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def run_training(args, *, _test_backbone=None):
    seed_everything(args.seed+args.fold)
    out = Path(args.out_dir)
    if out.exists():
        raise FileExistsError(f'Refusing existing output directory: {out}')
    n, data_snapshot = validate_inputs(args)
    train_idx, val_idx, test_idx, split_info = load_fixed_indices(args,n)
    if len(train_idx)<args.batch_size:
        raise ValueError('Fewer train windows than batch_size; drop_last would yield zero batches.')
    device = torch.device('cuda' if args.device=='auto' and torch.cuda.is_available()
                          else 'cpu' if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; refusing silent full CPU training.')
    if device.type=='cuda' and args.amp and args.amp_dtype=='bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requested bfloat16 not supported; use a compatible GPU/config consistently.')
    amp_dtype = torch.bfloat16 if args.amp_dtype=='bfloat16' else torch.float16
    if args.seq_encoder=='birna' and _test_backbone is None:
        for name in ['config.json','bert_layers.py']:
            require_file(Path(args.model_dir)/name)
        if not any((Path(args.model_dir)/name).exists() for name in
                   ['pytorch_model.bin','model.safetensors','pytorch_model.bin.index.json','model.safetensors.index.json']):
            raise FileNotFoundError('No local BiRNA weights found.')
    # Reserve once; console log is written by the launcher OUTSIDE this directory.
    out.mkdir(parents=True, exist_ok=False)
    code_sha = sha256_file(Path(__file__))
    json_write(out/'run_config.json', {'package_version':PACKAGE_VERSION,'args':vars(args),
               'source_sha256':SOURCE_SHA256,'trainer_sha256':code_sha,'data_headers':data_snapshot,
               'normalization':'original float32 population mean/std over <=norm_max_rows TRAIN rows',
               'initialization':'isolated encoder/projection RNG; common downstream seed streams',
               'dataloader_rng':'dedicated generator independent of model construction',
               'gradient_accumulation':'legacy full_loss/grad_accum, including final partial group'})
    json_write(out/'index_provenance.json', split_info)
    np.savez(out/'used_train_validation_indices.npz', train_idx=train_idx,val_idx=val_idx)
    print(f'[DATA] N={n}; fold={args.fold}; train={len(train_idx)}; val={len(val_idx)}',flush=True)
    print(f'[MODEL] sequence={args.seq_encoder}; LOCAL CNN=ABSENT; AUX=ABSENT; modalities=2',flush=True)
    print(f'[TEST] skip_independent_test={args.skip_independent_test}',flush=True)
    print(f'[NORM] using at most {min(len(train_idx),args.norm_max_rows)} train rows (original method)',flush=True)
    stat_mean, stat_std = compute_stat_normalization(Path(args.data_dir),train_idx,
                           args.seed+args.fold,max_rows=args.norm_max_rows)
    if not np.isfinite(stat_mean).all() or not np.isfinite(stat_std).all():
        raise FloatingPointError('Nonfinite TRAIN normalization statistics.')
    np.save(out/'stat_mean.npy',stat_mean); np.save(out/'stat_std.npy',stat_std)
    train_loader = make_loader(Path(args.data_dir),train_idx,stat_mean,stat_std,args,True,device)
    val_loader = make_loader(Path(args.data_dir),val_idx,stat_mean,stat_std,args,False,device)
    test_loader = None  # constructed only after checkpoint selection, if explicitly authorized
    model = SequenceSignalModel(seq_encoder=args.seq_encoder,model_dir=args.model_dir,
                 code_parent=args.code_parent,fusion_dim=args.fusion_dim,hidden=args.hidden,
                 dropout=args.dropout,max_len=args.max_len,mix_last_n=args.mix_last_n,
                 unfreeze_last_n=args.unfreeze_last_n,
                 token_ids=(args.cls_id,args.sep_id,args.a_id,args.c_id,args.g_id,args.t_id),
                 birna_train_mode=args.birna_train_mode,init_seed=args.seed+args.fold,
                 _test_backbone=_test_backbone).to(device)
    counts=model.parameter_counts()
    json_write(out/'parameter_counts.json',counts)
    print('[PARAMETERS] '+json.dumps(counts),flush=True)
    birna_parameters = list(model.birna.parameters()) if args.seq_encoder=='birna' else []
    b_ids={id(p) for p in birna_parameters}
    b_train=[p for p in birna_parameters if p.requires_grad]
    head_train=[p for p in model.parameters() if p.requires_grad and id(p) not in b_ids]
    groups=[{'params':head_train,'lr':args.head_lr}]
    if b_train:
        groups.insert(0,{'params':b_train,'lr':args.birna_lr})
    optimizer=torch.optim.AdamW(groups,weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=bool(args.amp and device.type=='cuda' and args.amp_dtype=='float16'))
    asl=AsymmetricLoss(args.gamma_neg,args.gamma_pos,args.asl_clip)
    best=-math.inf; best_epoch=0; bad=0; step_total=0; history=[]
    path=out/'best_model.pt'
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        totals=np.zeros(3); batches=0; steps=0; start=time.monotonic()
        for bi,(onehot,signal,y,candidate) in enumerate(train_loader,1):
            onehot,signal,y,candidate=[x.to(device,non_blocking=True) for x in (onehot,signal,y,candidate)]
            with torch.amp.autocast(device_type=device.type,dtype=amp_dtype,
                                    enabled=bool(args.amp and device.type=='cuda')):
                logits,_,_=model(onehot,signal,candidate)
                cls=asl(logits,y,candidate) if args.loss=='asl' else masked_bce(logits,y,candidate)
                loc=localization_loss(logits,y,candidate)
                total=cls+args.lambda_loc*loc
                scaled=total/args.grad_accum
            if not torch.isfinite(total):
                raise FloatingPointError(f'Nonfinite loss epoch={epoch}, batch={bi}.')
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            if bi%args.grad_accum==0 or bi==len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                if not torch.isfinite(gn):
                    raise FloatingPointError('Nonfinite gradients; no checkpoint accepted.')
                if scaler.is_enabled():
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True); steps+=1; step_total+=1
            totals += [float(total.item()),float(cls.item()),float(loc.item())]; batches+=1
            if args.log_every and (bi==1 or bi%args.log_every==0 or bi==len(train_loader)):
                elapsed=time.monotonic()-start
                eta=elapsed/max(bi,1)*(len(train_loader)-bi)
                print(f'[TRAIN {epoch:02d}] {bi}/{len(train_loader)}; '
                      f'optimizer_steps={step_total}; loss={totals[0]/batches:.5f}; '
                      f'elapsed={elapsed/60:.1f}m; eta_epoch={eta/60:.1f}m',flush=True)
            if args.max_train_steps and step_total>=args.max_train_steps:
                break
        vm,threshold=evaluate_to_metrics(model,val_loader,device,args,amp_dtype)
        c=vm['candidate_token']; g=vm['modality_attention']; mix=vm['last_layer_mix_weights']
        row={'epoch':epoch,'optimizer_steps':steps,'optimizer_steps_total':step_total,
             'train_loss':totals[0]/batches,'train_token_loss':totals[1]/batches,
             'train_localization_loss':totals[2]/batches,
             'val_candidate_token_pr_auc':c['pr_auc'],'val_candidate_token_roc_auc':c['roc_auc'],
             'val_candidate_token_f1':c['f1'],'val_precision':c['precision'],'val_recall':c['recall'],
             'val_best_threshold':threshold,'val_top1':vm['localization']['top1_hit_rate'],
             'val_mrr':vm['localization']['mrr'],'val_w_sequence':g['sequence_weight'],
             'val_w_signal':g['signal_bse_weight']}
        row.update({f'val_layer_mix_{i}':v for i,v in enumerate(mix)})
        history.append(row); pd.DataFrame(history).to_csv(out/'train_history.csv',index=False)
        print(f"[EPOCH {epoch:02d}] Val AP={c['pr_auc']:.6f} ROC={c['roc_auc']:.6f} "
              f"F1={c['f1']:.6f}; gate(seq/signal)={g['sequence_weight']:.4f}/{g['signal_bse_weight']:.4f}; "
              f"layer_mix={mix}",flush=True)
        if c['pr_auc']>best:
            best=c['pr_auc']; best_epoch=epoch; bad=0
            ck={'package_version':PACKAGE_VERSION,'model_state_dict':model.state_dict(),
                'args':vars(args),'best_epoch':epoch,'best_score':best,'best_threshold':threshold,
                'stat_mean':torch.from_numpy(stat_mean),'stat_std':torch.from_numpy(stat_std),
                'split_sha256':split_info['split_sha256'],'trainer_sha256':code_sha,
                'sequence_encoder':args.seq_encoder,'parameter_counts':counts}
            tmp=path.with_name(path.name+'.tmp'); torch.save(ck,tmp); os.replace(tmp,path)
        else:
            bad+=1
        if bad>=args.patience:
            print(f'[EARLY STOP] Validation AP did not improve for {args.patience} epochs.',flush=True)
            break
        if args.max_train_steps and step_total>=args.max_train_steps:
            break
    ck=torch_load_own_checkpoint(path)
    model.load_state_dict(ck['model_state_dict'],strict=True)
    threshold=float(ck['best_threshold'])
    vm,_=evaluate_to_metrics(model,val_loader,device,args,amp_dtype,threshold)
    metrics={'package_version':PACKAGE_VERSION,'sequence_encoder':args.seq_encoder,'fold':args.fold,
             'seed':args.seed,'effective_seed':args.seed+args.fold,'best_epoch':best_epoch,
             'best_score_metric':'validation_candidate_token_average_precision',
             'best_val_candidate_token_pr_auc':best,'n_train':len(train_idx),'n_val':len(val_idx),
             'threshold_selected_only_on_validation':threshold,'validation':vm,
             'data_dir':args.data_dir,'split_npz':args.split_npz,
             'split_sha256':split_info['split_sha256'],'trainer_sha256':code_sha,
             'parameter_counts':counts,'mix_last_n':args.mix_last_n if args.seq_encoder=='birna' else None,
             'unfreeze_last_n':args.unfreeze_last_n if args.seq_encoder=='birna' else None,
             'smoke_test':bool(args.smoke_test),'args':vars(args)}
    if not args.skip_independent_test:
        test_loader=make_loader(Path(args.data_dir),test_idx,stat_mean,stat_std,args,False,device)
        tm,_=evaluate_to_metrics(model,test_loader,device,args,amp_dtype,threshold,'independent_test')
        metrics['independent_test']=tm
        metrics['n_independent_test']=len(test_idx)
    json_write(out/'metrics.json',metrics)
    json_write(out/'execution_audit.json',{
        'skip_independent_test':bool(args.skip_independent_test),
        'independent_test_member_decoded':test_idx is not None,
        'independent_test_loader_created':test_loader is not None,
        'independent_test_inference_calls':int(test_loader is not None),
        'optimizer_steps':step_total,'stat_normalization_rows':min(len(train_idx),args.norm_max_rows),
        'smoke_test':bool(args.smoke_test),'decoded_npz_members':split_info['decoded_npz_members'],
        'torch':str(torch.__version__),'numpy':str(np.__version__),'python':platform.python_version(),
        'device':str(device),'cuda_version':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
    })
    json_write(out/'completion.json',{'complete':True,'trainer_sha256':code_sha,
               'split_sha256':split_info['split_sha256'],'best_epoch':best_epoch,
               'validation_ap':vm['candidate_token']['pr_auc'],'smoke_test':bool(args.smoke_test),
               'note':'Written only after checkpoint restore and final metric/audit saves.'})
    print(f"[DONE] {args.seq_encoder} fold{args.fold} Val AP={vm['candidate_token']['pr_auc']:.6f}; {out}",flush=True)
    return metrics


if __name__=='__main__':
    run_training(parse_args())
