"""Mask-aware spectral fusion research prototype, independent of DGMRec.

Uses SMORE-style latent-coordinate FFT and I3-inspired view regularization.
Risk variance is NOT gradient IRM; the optional KL is variational IB, not CLUB.
All item graph messages use an immutable training-only candidate support.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Route1Config:
    dim: int = 64
    bands: int = 4
    ui_layers: int = 3
    knn: int = 10
    fusion: str = 'fft_gate'  # mean, fft_mean, fft_gate, spatial_gate
    graph: str = 'reliable'  # off, plain, reliable
    graph_strength: float = 0.2
    content_weight: float = 0.1
    view_drop: float = 0.2
    noise_std: float = 0.0
    aux_weight: float = 0.05
    risk_weight: float = 0.01
    consistency_weight: float = 0.01
    ib_weight: float = 1e-4
    reg_weight: float = 1e-5


def _sparse_tensor(matrix, device):
    m = matrix.tocoo().astype(np.float32)
    return torch.sparse_coo_tensor(
        torch.tensor(np.stack([m.row, m.col]), device=device, dtype=torch.long),
        torch.tensor(m.data, device=device), m.shape).coalesce()


def _row_topk(matrix, k):
    m = matrix.tocsr()
    rows, cols, values = [], [], []
    for row in range(m.shape[0]):
        lo, hi = m.indptr[row:row + 2]
        col, val = m.indices[lo:hi], m.data[lo:hi]
        keep = (col != row) & (val > 0)
        col, val = col[keep], val[keep]
        if len(val) > k:
            selected = np.argpartition(val, -k)[-k:]
            col, val = col[selected], val[selected]
        rows.extend([row] * len(col)); cols.extend(col); values.extend(val)
    return np.asarray(rows), np.asarray(cols), np.asarray(values, dtype=np.float32)


class MaskAwareSpectralRec(nn.Module):
    def __init__(self, visual, text, available, interactions, config=None, audio=None):
        super().__init__()
        self.cfg = config or Route1Config()
        c = self.cfg
        if c.fusion not in ('mean', 'fft_mean', 'fft_gate', 'spatial_gate', 'spatial_filter_gate'):
            raise ValueError('Unknown fusion')
        if c.graph not in ('off', 'plain', 'reliable'):
            raise ValueError('Unknown graph')
        if not 0 <= c.view_drop < 1 or c.bands < 1 or c.bands > c.dim // 2 + 1:
            raise ValueError('Invalid dropout or spectral band count')
        device = visual.device
        self.n_users, self.n_items = interactions.shape
        features = (visual, text) if audio is None else (visual, text, audio)
        self.n_modalities = len(features)
        if any(x.shape[0] != self.n_items for x in features):
            raise ValueError('Feature rows do not match interaction item IDs')
        if tuple(available.shape) != (self.n_items, self.n_modalities):
            raise ValueError('Availability shape must match items and supplied modalities')
        available = available.to(device=device, dtype=torch.bool)
        self.register_buffer('available', available)
        for m, x in enumerate(features):
            # torch.where also removes NaNs in hidden features. No hidden values
            # are retained in either the model inputs or the graph candidates.
            x = torch.where(available[:, m:m + 1], x, torch.zeros_like(x)).detach().clone()
            if not torch.isfinite(x).all():
                raise ValueError('Nonfinite observed features')
            self.register_buffer('feature_' + str(m), x, persistent=False)
        self.projectors = nn.ModuleList([nn.Linear(x.shape[1], c.dim) for x in features])
        self.norms = nn.ModuleList([nn.LayerNorm(c.dim) for _ in features])
        self.user_embedding = nn.Embedding(self.n_users, c.dim)
        self.item_embedding = nn.Embedding(self.n_items, c.dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        self.use_fft = c.fusion.startswith('fft')
        bins = c.dim // 2 + 1 if self.use_fft else c.dim
        band_index = torch.arange(bins, device=device) * c.bands // bins
        pooling = F.one_hot(band_index, c.bands).float()
        pooling /= pooling.sum(0, keepdim=True)
        self.register_buffer('band_index', band_index)
        self.register_buffer('band_pool', pooling)
        filter_bins = c.dim // 2 + 1 if c.fusion == 'spatial_filter_gate' else bins
        imag_mask = torch.ones(filter_bins, device=device)
        imag_mask[0] = 0
        if self.use_fft and c.dim % 2 == 0:
            imag_mask[-1] = 0
        self.register_buffer('imag_mask', imag_mask)
        w = torch.zeros(self.n_modalities, filter_bins, 2); w[..., 0] = 1.0
        self.spectral_weight = nn.Parameter(w)
        # log energy, spectral concentration, cross-modal agreement, own/other
        # availability. These are contribution proxies, not calibrated certainty.
        self.gates = nn.ModuleList([nn.Sequential(nn.Linear(5, 16), nn.Tanh(),
                                                  nn.Linear(16, 1)) for _ in features])
        for gate in self.gates:
            nn.init.zeros_(gate[-1].weight); nn.init.zeros_(gate[-1].bias)
        self.bottleneck_mu = nn.Linear(c.dim, c.dim)
        self.bottleneck_logvar = nn.Linear(c.dim, c.dim)
        nn.init.eye_(self.bottleneck_mu.weight); nn.init.zeros_(self.bottleneck_mu.bias)
        nn.init.zeros_(self.bottleneck_logvar.weight)
        nn.init.constant_(self.bottleneck_logvar.bias, -6.0)

        r = interactions.tocsr().astype(np.float32).copy()
        r.sum_duplicates(); r.data[:] = 1.0
        du = np.asarray(r.sum(1)).ravel(); di = np.asarray(r.sum(0)).ravel()
        bip = sp.bmat([[None, r], [r.T, None]], format='csr')
        degree = np.r_[du, di]
        norm = sp.diags(1. / np.sqrt(np.maximum(degree, 1.)))
        self.register_buffer('ui_adj', _sparse_tensor(norm @ bip @ norm, device))
        rows, cols, values, types = [], [], [], []
        if c.graph != 'off':
            scale_i = sp.diags(1. / np.sqrt(np.maximum(di, 1.)))
            co = scale_i @ r.T @ sp.diags(1. / np.maximum(du, 1.)) @ r @ scale_i
            rr, cc, vv = _row_topk(co, c.knn)
            rows.append(torch.as_tensor(rr, dtype=torch.long, device=device))
            cols.append(torch.as_tensor(cc, dtype=torch.long, device=device))
            values.append(torch.as_tensor(vv, device=device))
            types.append(torch.zeros(len(rr), device=device, dtype=torch.long))
            for m in range(self.n_modalities):
                rr, cc, vv = self._feature_knn(getattr(self, 'feature_' + str(m)), available[:, m], c.knn)
                rows.append(rr); cols.append(cc); values.append(vv)
                types.append(torch.full_like(rr, m + 1))
        self.register_buffer('edge_row', torch.cat(rows) if rows else torch.empty(0, device=device, dtype=torch.long))
        self.register_buffer('edge_col', torch.cat(cols) if cols else torch.empty(0, device=device, dtype=torch.long))
        self.register_buffer('edge_value', torch.cat(values) if values else torch.empty(0, device=device))
        self.register_buffer('edge_type', torch.cat(types) if types else torch.empty(0, device=device, dtype=torch.long))
        self.to(device)
        self._prediction_cache = None

    @staticmethod
    @torch.no_grad()
    def _feature_knn(features, observed, k):
        ids = observed.nonzero(as_tuple=True)[0]
        if len(ids) < 2:
            return (ids[:0], ids[:0], features.new_empty(0))
        x = F.normalize(features[ids], dim=1)
        rows, cols, weights = [], [], []
        for start in range(0, len(ids), 256):
            sim = x[start:start + 256] @ x.T
            n = sim.shape[0]
            sim[torch.arange(n, device=x.device), torch.arange(start, start + n, device=x.device)] = -torch.inf
            val, idx = sim.topk(min(k, len(ids) - 1), dim=1)
            good = val > 0
            rows.append(ids[start:start + n, None].expand_as(idx)[good])
            cols.append(ids[idx[good]]); weights.append(val[good])
        return torch.cat(rows), torch.cat(cols), torch.cat(weights)

    def collaborative(self):
        h = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        accum = h
        for _ in range(self.cfg.ui_layers):
            h = torch.sparse.mm(self.ui_adj, h)
            accum = accum + h
        return (accum / (self.cfg.ui_layers + 1)).split([self.n_users, self.n_items])

    def project(self):
        return torch.stack([self.norms[m](self.projectors[m](getattr(self, 'feature_' + str(m))))
                            for m in range(self.n_modalities)], dim=1)

    def encode(self, view_mask=None, projected=None, noise_std=0.0, sample=False):
        mask = self.available if view_mask is None else self.available & view_mask.bool()
        h = self.project() if projected is None else projected
        if noise_std:
            h = h + torch.randn_like(h) * noise_std
        h = torch.where(mask[..., None], h, torch.zeros_like(h))
        spectrum = torch.fft.rfft(h, dim=-1, norm='ortho') if self.use_fft else torch.complex(h, torch.zeros_like(h))
        if self.use_fft:
            weight = torch.complex(self.spectral_weight[..., 0],
                                   self.spectral_weight[..., 1] * self.imag_mask)
            spectrum = spectrum * weight[None]
        elif self.cfg.fusion == 'spatial_filter_gate':
            # Match the FFT filter's parameter storage and d active real degrees
            # of freedom per modality, with identity initialization in both arms.
            interior_imag = self.spectral_weight[:, 1:-1, 1] if self.cfg.dim % 2 == 0 else self.spectral_weight[:, 1:, 1]
            diagonal = torch.cat([self.spectral_weight[..., 0], 1 + interior_imag], dim=1)
            spectrum = spectrum * diagonal[None]
        power = spectrum.abs().square()
        energy = power @ self.band_pool
        concentration = energy / energy.sum(-1, keepdim=True).clamp_min(1e-8)
        if self.n_modalities == 2:
            # Retain the incumbent operation order for two-modality runs.
            cross = (spectrum[:, 0].conj() * spectrum[:, 1]).real @ self.band_pool
            cross = cross / (energy[:, 0] * energy[:, 1]).clamp_min(1e-16).sqrt()
            cross = cross.clamp(-1, 1) * mask.all(1, keepdim=True)
            agreements = [cross, cross]
        else:
            # Mean pairwise band agreement over observed peers; absent peers
            # cannot contribute. No peer gives zero agreement, not certainty.
            agreements = []
            for m in range(self.n_modalities):
                total_cross = torch.zeros_like(energy[:, m])
                peers = torch.zeros_like(mask[:, m:m + 1], dtype=energy.dtype)
                for other_m in range(self.n_modalities):
                    if other_m == m:
                        continue
                    present = mask[:, m:m + 1] & mask[:, other_m:other_m + 1]
                    pair = (spectrum[:, m].conj() * spectrum[:, other_m]).real @ self.band_pool
                    pair = pair / (energy[:, m] * energy[:, other_m]).clamp_min(1e-16).sqrt()
                    total_cross = total_cross + pair.clamp(-1, 1) * present
                    peers = peers + present
                agreements.append(total_cross / peers.clamp_min(1))
        reliabilities = []
        for m in range(self.n_modalities):
            if self.cfg.fusion in ('mean', 'fft_mean'):
                r = energy[:, m].new_ones(energy[:, m].shape)
                if self.cfg.fusion == 'mean':
                    r = r * getattr(self.cfg, 'mean_fusion_strength', 1.0)
            else:
                cross = agreements[m]
                own = mask[:, m:m + 1].expand_as(cross).float()
                if self.n_modalities == 2:
                    other = mask[:, 1 - m:2 - m].expand_as(cross).float()
                else:
                    other = ((mask.sum(1, keepdim=True) - mask[:, m:m + 1].long())
                             / (self.n_modalities - 1)).expand_as(cross)
                signals = torch.stack([torch.log1p(energy[:, m]), concentration[:, m], cross, own, other], dim=-1)
                r = torch.sigmoid(self.gates[m](signals).squeeze(-1))
            reliabilities.append(r * mask[:, m:m + 1])
        r = torch.stack(reliabilities, dim=1)
        total = r.sum(1)
        normalized = r / total[:, None].clamp_min(1e-8)
        # Preserve absolute confidence: normalization alone cancels the gate
        # when only one modality is available.
        confidence = r.max(dim=1).values
        fused = (spectrum * normalized[..., self.band_index]).sum(1)
        fused = fused * confidence[:, self.band_index]
        f = torch.fft.irfft(fused, n=self.cfg.dim, norm='ortho') if self.use_fft else fused.real
        active = mask.any(1, keepdim=True)
        mu = self.bottleneck_mu(f) * active
        logvar = self.bottleneck_logvar(f).clamp(-8, 2)
        z = mu
        if sample and self.cfg.ib_weight > 0:
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() * active
        kl_item = 0.5 * (mu.square() + logvar.exp() - logvar - 1).mean(1)
        kl = (kl_item * active.squeeze(1)).sum() / active.sum().clamp_min(1)
        content = z
        if self.cfg.graph != 'off':
            content = z + self.cfg.graph_strength * self.graph_message(z, mask, confidence.mean(1))
        return {'content': content, 'local': mu, 'spectrum': fused, 'reliability': r,
                'confidence': confidence, 'mask': mask, 'kl': kl}

    def graph_message(self, content, mask, confidence):
        row, col = self.edge_row, self.edge_col
        valid = torch.ones_like(self.edge_value)
        # Remove every modality-derived edge incident on a pseudo-masked
        # endpoint; the support cannot act as an unmasked teacher.
        for m in range(self.n_modalities):
            applies = self.edge_type == m + 1
            valid = valid * torch.where(applies, mask[row, m] & mask[col, m], True)
        base = self.edge_value * valid
        denominator = torch.zeros(self.n_items, device=content.device).scatter_add_(0, row, base)
        weight = base / denominator[row].clamp_min(1e-8)
        if self.cfg.graph == 'reliable':
            # Gate senders, not receivers: missing nodes can receive reliable
            # content along CF edges. Recompute from immutable edges each time.
            weight = weight * confidence[col]
        adj = torch.sparse_coo_tensor(torch.stack([row, col]), weight,
                                     (self.n_items, self.n_items)).coalesce()
        return torch.sparse.mm(adj, content)

    def sample_view(self):
        return self.available & (torch.rand_like(self.available.float()) >= self.cfg.view_drop)

    @staticmethod
    def _margin(users, items, u, p, n):
        return (users[u] * (items[p] - items[n])).sum(-1)

    def loss(self, interaction):
        self._prediction_cache = None
        u, p, n = interaction
        users, ids = self.collaborative()
        projected = self.project()
        base = self.encode(projected=projected, sample=self.training)
        augmented = self.encode(self.sample_view(), projected=projected,
                                noise_std=self.cfg.noise_std, sample=self.training)
        def risk(view, content_only=False):
            items = view['content'] if content_only else ids + self.cfg.content_weight * view['content']
            return F.softplus(-self._margin(users, items, u, p, n))
        rec = 0.5 * (risk(base).mean() + risk(augmented).mean())
        eligible_items = base['mask'].any(1) & augmented['mask'].any(1)
        eligible = eligible_items[p] & eligible_items[n]
        zero = rec.new_zeros(())
        aux, risk_var = zero, zero
        if eligible.any():
            risks = torch.stack([risk(base, True)[eligible].mean(), risk(augmented, True)[eligible].mean()])
            aux = risks.mean()
            risk_var = risks.var(unbiased=False)
        item_ids = torch.unique(torch.cat([p, n]))
        diff = (base['spectrum'][item_ids] - augmented['spectrum'][item_ids]).abs().square() @ self.band_pool
        scale = (0.5 * (base['spectrum'][item_ids].abs().square() + augmented['spectrum'][item_ids].abs().square()) @ self.band_pool).detach().clamp_min(1e-4)
        stable = torch.minimum(base['confidence'][item_ids], augmented['confidence'][item_ids]).detach()
        consistency = (stable * diff / scale).sum() / stable.sum().clamp_min(1e-8)
        kl = 0.5 * (base['kl'] + augmented['kl'])
        reg = (self.user_embedding(u).square().sum() + self.item_embedding(p).square().sum()
               + self.item_embedding(n).square().sum()) / len(u)
        c = self.cfg
        total = rec + c.aux_weight * aux + c.risk_weight * risk_var + c.consistency_weight * consistency + c.ib_weight * kl + c.reg_weight * reg
        metrics = {'rec': rec, 'aux': aux, 'risk_variance': risk_var,
                   'spectral_consistency': consistency, 'ib_kl': kl, 'reg': reg,
                   'aux_eligible_fraction': eligible.float().mean(),
                   'mean_confidence': base['confidence'].mean(),
                   'content_rms': base['local'].square().mean().sqrt()}
        return total, {key: value.detach().item() for key, value in metrics.items()}

    @torch.no_grad()
    def prepare_prediction(self):
        self.eval()
        users, ids = self.collaborative()
        self._prediction_cache = (users, ids + self.cfg.content_weight * self.encode()['content'])

    def full_sort_predict(self, interaction):
        if self._prediction_cache is None:
            self.prepare_prediction()
        users, items = self._prediction_cache
        return users[interaction[0]] @ items.T
