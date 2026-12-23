"""Preference-aligned missing-modality models for validation-only optimization.

Original implementation using shared mask/graph utilities from route1_model.
Research references: SMORE/MGCN for behavior-gated content and history pooling;
DGMRec for user-item and behavior-content contrastive alignment. This is not a
faithful reproduction of any of those models. No complete-feature teacher.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from .spectral import MaskAwareSpectralRec, _sparse_tensor


@dataclass
class PreferenceConfig:
    dim: int = 64
    bands: int = 4
    ui_layers: int = 3
    knn: int = 10
    fusion: str = 'fft_gate'
    graph: str = 'reliable'
    graph_strength: float = 0.5
    view_drop: float = 0.0
    noise_std: float = 0.0
    ib_weight: float = 0.0  # Required by inherited encoder; disabled here.
    content_mode: str = 'gated'  # off, gated, normalized
    content_weight: float = 0.3
    user_content: float = 1.0
    history_norm: str = 'mean'  # mean or symmetric
    feature_dropout: float = 0.1
    ui_weight: float = 0.01
    side_weight: float = 0.01
    consistency_weight: float = 0.0
    temperature: float = 0.2
    reg_weight: float = 0.0001


class PreferenceAlignedRec(MaskAwareSpectralRec):
    def __init__(self, visual, text, available, interactions, config=None, audio=None):
        c = config or PreferenceConfig()
        if c.content_mode not in ('off', 'gated', 'normalized'):
            raise ValueError('Unknown content mode')
        if c.history_norm not in ('mean', 'symmetric'):
            raise ValueError('Unknown history normalization')
        if not 0 <= c.feature_dropout < 1 or c.temperature <= 0 or c.ib_weight != 0:
            raise ValueError('Invalid dropout/temperature; VIB is disabled in this family')
        if c.consistency_weight and c.view_drop <= 0:
            raise ValueError('Consistency needs an augmented mask view')
        super().__init__(visual, text, available, interactions, c, audio=audio)
        r = interactions.tocsr().astype(np.float32).copy()
        r.sum_duplicates(); r.data[:] = 1.
        du = np.asarray(r.sum(1)).ravel(); di = np.asarray(r.sum(0)).ravel()
        if c.history_norm == 'mean':
            history = sp.diags(1 / np.maximum(du, 1)) @ r
        else:
            history = sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ r @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))
        self.register_buffer('history', _sparse_tensor(history, visual.device))
        coo = r.tocoo()
        keys = np.sort(coo.row.astype(np.int64) * self.n_items + coo.col)
        self.register_buffer('train_keys', torch.tensor(keys, device=visual.device))
        for p in self.bottleneck_logvar.parameters():
            p.requires_grad_(False)

    def known_positives(self, users, items):
        """Membership queries against training interactions only."""
        query = users[:, None] * self.n_items + items[None, :]
        where = torch.searchsorted(self.train_keys, query)
        return (where < self.train_keys.numel()) & (self.train_keys[where.clamp_max(self.train_keys.numel() - 1)] == query)

    def user_item_contrast(self, users, items, u, p):
        candidates, target = torch.unique(p, sorted=True, return_inverse=True)
        logits = F.normalize(users[u], dim=1) @ F.normalize(items[candidates], dim=1).T / self.cfg.temperature
        # Repeated item IDs are deduplicated. Other *known training* positives
        # are excluded from the denominator, not treated as false negatives.
        other_positive = self.known_positives(u, candidates)
        other_positive.scatter_(1, target[:, None], False)
        return F.cross_entropy(logits.masked_fill(other_positive, -torch.inf), target)

    def align(self, side, cf, ids):
        ids = torch.unique(ids)
        ids = ids[side[ids].detach().square().sum(1) > 1e-12]
        if ids.numel() < 2:
            return cf.new_zeros(())
        a, b = F.normalize(side[ids], dim=1), F.normalize(cf[ids], dim=1)
        logits = a @ b.T / self.cfg.temperature
        labels = torch.arange(len(ids), device=ids.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def side(self, view_mask=None):
        encoded = self.encode(view_mask, sample=False)
        local = encoded['local']
        confidence = encoded['confidence'].mean(1, keepdim=True)
        if self.cfg.content_mode == 'gated':
            # Bound every feature-controlled multiplier to [0, 2]. Item ID
            # embeddings provide a common scale, regularized with the CF model.
            signal = F.layer_norm(local, (self.cfg.dim,))
            content = self.item_embedding.weight * (2 * torch.sigmoid(signal)) * confidence
        else:
            # Unit direction plus absolute mask-aware confidence; hidden items
            # cannot acquire a local signal from projection biases.
            content = F.normalize(local, dim=1) * confidence
        content = F.dropout(content, p=self.cfg.feature_dropout, training=self.training)
        if self.cfg.graph != 'off':
            content = content + self.cfg.graph_strength * self.graph_message(content, encoded['mask'], confidence.squeeze(1))
        user_side = torch.sparse.mm(self.history, content)
        return user_side, content

    def representations(self, view_mask=None):
        cf_u, cf_i = self.collaborative()
        if self.cfg.content_mode == 'off':
            return cf_u, cf_i, None, None, cf_u, cf_i
        side_u, side_i = self.side(view_mask)
        weight = self.cfg.content_weight
        return (cf_u + weight * self.cfg.user_content * side_u,
                cf_i + weight * side_i, side_u, side_i, cf_u, cf_i)

    def loss(self, interaction):
        self._prediction_cache = None
        u, p, n = interaction
        users, items, side_u, side_i, cf_u, cf_i = self.representations()
        margin = self._margin(users, items, u, p, n)
        rec = F.softplus(-margin).mean()
        zero = rec.new_zeros(())
        ui = self.user_item_contrast(cf_u, cf_i, u, p) if self.cfg.ui_weight else zero
        alignment = zero
        if self.cfg.side_weight and side_i is not None:
            alignment = self.align(side_u, cf_u, u) + self.align(side_i, cf_i, p)
        consistency = zero
        if self.cfg.view_drop > 0 and side_i is not None:
            aug_u, aug_i, *_ = self.representations(self.sample_view())
            aug_margin = self._margin(aug_u, aug_i, u, p, n)
            rec = 0.5 * (rec + F.softplus(-aug_margin).mean())
            if self.cfg.consistency_weight:
                # A richer observed view is the teacher. Only sampled training
                # user-positive-negative margins are used, not held-out labels.
                probability = torch.sigmoid(margin.detach())
                consistency = F.binary_cross_entropy_with_logits(aug_margin, probability)
        reg = (self.user_embedding(u).square().sum() + self.item_embedding(p).square().sum()
               + self.item_embedding(n).square().sum()) / len(u)
        c = self.cfg
        loss = rec + c.ui_weight * ui + c.side_weight * alignment + c.consistency_weight * consistency + c.reg_weight * reg
        metrics = {'rec': rec, 'ui_contrast': ui, 'side_alignment': alignment,
                   'rank_consistency': consistency, 'reg': reg,
                   'item_rms': items.square().mean().sqrt(),
                   'side_rms': side_i.square().mean().sqrt() if side_i is not None else zero}
        return loss, {key: value.detach().item() for key, value in metrics.items()}

    @torch.no_grad()
    def prepare_prediction(self):
        self.eval()
        users, items, *_ = self.representations()
        self._prediction_cache = users, items
