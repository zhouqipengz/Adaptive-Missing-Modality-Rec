"""Observed-donor completion on top of the best normalized-content model.

Only training co-interactions define retrieval candidates. Missing features are
never reconstruction targets. Optional item-level masking provides observable
training targets without creating a complete-feature teacher.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from .preference import PreferenceAlignedRec, PreferenceConfig
from .spectral import _row_topk


@dataclass
class CompletionConfig(PreferenceConfig):
    content_mode: str = 'normalized'
    completion_mode: str = 'neighbors'  # neighbors, hybrid, predictor
    completion_weight: float = 0.3
    completion_user_weight: float = 1.0
    single_missing_weight: float = 0.0
    partial_missing_weight: float = 0.0  # fraction of missing modalities, for partially observed items
    retrieval_knn: int = 30
    retrieval_attention: int = 0
    retrieval_temperature: float = 0.2
    support_power: float = 0.5
    predictor_mix: float = 0.25
    predictor_confidence: float = 0.25
    predictor_weight: float = 0.01
    item_drop: float = 0.0
    denoise_weight: float = 0.0
    rank_weight: float = 0.0
    ui_target: str = 'collaborative'  # collaborative or fused
    state_gate: bool = False  # learnable gates for double/single missing residuals
    fusion_rule: str = 'fixed'  # fixed, equal, support, risk_ema, learned
    risk_ema_decay: float = 0.95
    risk_min_count: int = 64
    mean_fusion_strength: float = 1.0  # Used only by the whole-block mean control.
    completion_block: str = 'full'  # full or identity
    completion_sources: str = 'dual'  # dual, retrieval_only, predictor_only


class CompletionRec(PreferenceAlignedRec):
    def __init__(self, visual, text, available, interactions, config=None, audio=None):
        c = config or CompletionConfig()
        if c.completion_block not in ('full', 'identity'):
            raise ValueError('Unknown completion block')
        if not 0 < c.mean_fusion_strength <= 1:
            raise ValueError('Mean fusion strength must lie in (0, 1]')
        if c.completion_sources not in ('dual', 'retrieval_only', 'predictor_only'):
            raise ValueError('Unknown completion sources')
        if c.completion_sources != 'dual' and c.completion_mode != 'hybrid':
            raise ValueError('Budget-matched source controls require hybrid initialization')
        if c.completion_block == 'identity' and any((c.completion_weight,
                c.completion_user_weight, c.single_missing_weight, c.partial_missing_weight,
                c.predictor_weight, c.denoise_weight, c.state_gate)):
            raise ValueError('Identity bypass requires zero injection and dedicated completion losses')
        if c.content_mode != 'normalized' or c.view_drop or c.consistency_weight:
            raise ValueError('Completion requires normalized content; use item_drop/rank_weight for augmentation')
        if c.completion_mode not in ('neighbors', 'hybrid', 'predictor'):
            raise ValueError('Unknown completion mode')
        if c.ui_target not in ('collaborative', 'fused'):
            raise ValueError('Unknown UI contrast target')
        if c.fusion_rule not in ('fixed', 'equal', 'support', 'risk_ema', 'learned'):
            raise ValueError('Unknown completion fusion rule')
        if c.fusion_rule != 'fixed' and c.completion_mode != 'hybrid':
            raise ValueError('Adaptive fusion requires hybrid completion')
        if not 0 <= c.risk_ema_decay < 1 or c.risk_min_count < 1:
            raise ValueError('Invalid conditional-risk statistics settings')
        if c.fusion_rule == 'risk_ema' and not c.item_drop:
            raise ValueError('Risk estimation requires training pseudo-masking')
        if c.retrieval_knn < 1 or c.retrieval_temperature <= 0 or c.support_power < 0:
            raise ValueError('Invalid retrieval settings')
        if not 0 <= c.item_drop < 1 or not 0 <= c.predictor_mix <= 1 or not 0 <= c.predictor_confidence <= 1:
            raise ValueError('Invalid dropout/predictor settings')
        if min(c.completion_weight, c.completion_user_weight, c.single_missing_weight, c.denoise_weight, c.rank_weight) < 0:
            raise ValueError('Negative completion/loss weight')
        if (c.denoise_weight or c.rank_weight) and not c.item_drop:
            raise ValueError('Masked reconstruction/rank consistency requires item_drop')
        if audio is not None and (c.single_missing_weight or c.state_gate):
            raise ValueError('Three-modality extension currently uses only all-missing residual injection')
        if not 0 <= c.partial_missing_weight <= 1:
            raise ValueError('Partial missing budget must lie in [0, 1]')
        if c.partial_missing_weight and (c.single_missing_weight or c.state_gate):
            raise ValueError('Use either fraction-based or legacy partial-state gates')
        super().__init__(visual, text, available, interactions, c, audio=audio)
        if c.fusion == 'mean':
            # Initialize all shared modules first; freezing consumes no RNG.
            self.spectral_weight.requires_grad_(False)
            self.gates.requires_grad_(False)
        r = interactions.tocsr().astype(np.float32).copy()
        r.sum_duplicates(); r.data[:] = 1.
        du = np.asarray(r.sum(1)).ravel(); di = np.asarray(r.sum(0)).ravel()
        norm_i = sp.diags(1 / np.sqrt(np.maximum(di, 1)))
        co = norm_i @ r.T @ sp.diags(1 / np.maximum(du, 1)) @ r @ norm_i
        row, col, value = _row_topk(co, c.retrieval_knn)
        device = visual.device
        self.register_buffer('donor_row', torch.tensor(row, device=device, dtype=torch.long))
        self.register_buffer('donor_col', torch.tensor(col, device=device, dtype=torch.long))
        self.register_buffer('donor_value', torch.tensor(value, device=device))
        self.register_buffer('has_interactions', torch.tensor(di > 0, device=device))
        degrees = torch.tensor(di, device=device)
        positive_degrees = degrees[degrees > 0]
        cuts = torch.quantile(positive_degrees, degrees.new_tensor([1 / 3, 2 / 3])) if len(positive_degrees) else degrees.new_zeros(2)
        self.register_buffer('fusion_degree_group', torch.bucketize(degrees.contiguous(), cuts), persistent=False)
        degree_scale = positive_degrees.median() if len(positive_degrees) else degrees.new_tensor(1.)
        self.register_buffer('fusion_degree_support', degrees / (degrees + degree_scale.clamp_min(1.)), persistent=False)
        if c.fusion_rule == 'risk_ema':
            # Training-only pseudo-mask moments, not independently calibrated uncertainty.
            # Groups: fixed coverage bands x fixed agreement bands x degree terciles.
            self.register_buffer('fusion_risk_moments', torch.zeros(27, 3, device=device))
            self.register_buffer('fusion_risk_count', torch.zeros(27, device=device, dtype=torch.long))
        self.predictor = None
        if c.completion_mode in ('hybrid', 'predictor'):
            self.predictor = nn.Sequential(nn.Linear(c.dim, 2 * c.dim), nn.GELU(), nn.Linear(2 * c.dim, c.dim)).to(device)
        if c.completion_block == 'identity' and self.predictor is not None:
            self.predictor.requires_grad_(False)
        if c.state_gate:
            # Gates are initialized at 0.5 and are learned by the ranking loss.
            # Complete items use an exact gate of 1.0.
            self.state_gate_logits = nn.Parameter(torch.zeros(2, device=device))
        if c.fusion_rule == 'learned':
            # Keep common initialization and subsequent training RNG unchanged.
            # Initialize allocation at the exact legacy relative source weight.
            with torch.random.fork_rng(devices=[]):
                # torch.manual_seed also resets CUDA generators; seed only the
                # forked CPU generator used to initialize these Linear layers.
                torch.random.set_rng_state(torch.Generator(device='cpu').manual_seed(31871).get_state())
                self.source_gate = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 1)).to(device)
            mass_r = 1 - c.predictor_mix
            mass_p = c.predictor_mix * c.predictor_confidence
            alpha0 = mass_r / (mass_r + mass_p) if mass_r + mass_p else .5
            alpha0 = min(max(alpha0, 1e-6), 1 - 1e-6)
            nn.init.zeros_(self.source_gate[-1].weight)
            nn.init.constant_(self.source_gate[-1].bias, float(np.log(alpha0 / (1 - alpha0))))

    def retrieve(self, direction, confidence, cf_items):
        row, col = self.donor_row, self.donor_col
        base = self.donor_value
        if self.cfg.retrieval_attention:
            cf = F.normalize(cf_items, dim=1)
            agreement = (cf[row] * cf[col]).sum(1)
            base = base * torch.exp((agreement / self.cfg.retrieval_temperature).clamp(-10, 10))
        total = direction.new_zeros(self.n_items).scatter_add_(0, row, base)
        # Missing donors have zero confidence. Normalize over valid donors,
        # not over all candidate neighbors (which dilutes absent-node content).
        observed_weight = base * confidence[col].squeeze(1)
        mass = direction.new_zeros(self.n_items).scatter_add_(0, row, observed_weight)
        weight = observed_weight / mass[row].clamp_min(1e-8)
        adj = torch.sparse_coo_tensor(torch.stack([row, col]), weight,
                                     (self.n_items, self.n_items)).coalesce()
        average = torch.sparse.mm(adj, direction)
        coverage = (mass / total.clamp_min(1e-8)).clamp(0, 1)
        # The length of the average already measures donor directional
        # agreement. Do not normalize it back to unit length and inflate noise.
        support = coverage.clamp_min(1e-8).pow(self.cfg.support_power) * (mass > 0)
        estimate = average * support[:, None]
        return estimate, coverage

    def fusion_context(self, retrieval, coverage, prediction):
        support = coverage.detach().clamp_min(1e-8).pow(self.cfg.support_power)
        agreement = (retrieval.detach().norm(dim=1) / support).clamp(0, 1)
        cuts = coverage.new_tensor([1 / 3, 2 / 3])
        group = (torch.bucketize(coverage.detach().contiguous(), cuts) * 9
                 + torch.bucketize(agreement.contiguous(), cuts) * 3 + self.fusion_degree_group)
        valid_r = (coverage.detach() > 1e-8) & (retrieval.detach().norm(dim=1) > 1e-8)
        valid_p = prediction.detach().norm(dim=1) > 1e-8
        return agreement, group, valid_r & valid_p

    def fuse_completion(self, retrieval, coverage, prediction, mask=None):
        c = self.cfg
        mass_r = 1 - c.predictor_mix
        mass_p = c.predictor_mix * c.predictor_confidence
        scale = mass_r + mass_p
        alpha0 = mass_r / scale if scale else 0.
        agreement, group, both_valid = self.fusion_context(retrieval, coverage, prediction)
        alpha = coverage.new_full(coverage.shape, alpha0)
        ready = torch.zeros_like(both_valid)
        if c.completion_sources == 'retrieval_only':
            # Single-source injection controls keep the common total budget B,
            # initialization and auxiliary training, including invalid-source zeros.
            completion = scale * retrieval
            alpha = torch.ones_like(alpha)
        elif c.completion_sources == 'predictor_only':
            completion = scale * prediction
            alpha = torch.zeros_like(alpha)
        elif c.completion_mode == 'neighbors':
            completion = retrieval
        elif c.completion_mode == 'predictor':
            completion = prediction * c.predictor_confidence
        elif c.fusion_rule == 'fixed':
            # Preserve the incumbent operation order and checkpoint behavior exactly.
            completion = (1 - c.predictor_mix) * retrieval + c.predictor_mix * (prediction * c.predictor_confidence)
        else:
            if c.fusion_rule == 'equal':
                candidate = torch.full_like(alpha, .5)
            elif c.fusion_rule == 'support':
                # Reliability-adaptive normalized fusion.  C is donor coverage,
                # A is donor directional agreement, and S is collaborative
                # degree support for the predictor.  The total source budget
                # remains mass_r + mass_p; only its allocation changes.
                qr = mass_r * coverage.detach() * agreement
                qp = mass_p * self.fusion_degree_support
                candidate = torch.where(qr + qp > 1e-8, qr / (qr + qp).clamp_min(1e-8), alpha)
            elif c.fusion_rule == 'learned':
                visible = self.available if mask is None else mask
                missing_fraction = 1 - visible.float().mean(1)
                cosine = F.cosine_similarity(retrieval.detach(), prediction.detach(), dim=1)
                context = torch.stack([coverage.detach(), agreement, self.fusion_degree_support,
                                       cosine, retrieval.detach().norm(dim=1), missing_fraction], dim=1).detach()
                candidate = torch.sigmoid(self.source_gate(context).squeeze(1))
            else:
                moments = self.fusion_risk_moments[group].detach()
                a, b, cross = moments.unbind(dim=1)
                denominator = a + b - 2 * cross
                ready = (self.fusion_risk_count[group] >= c.risk_min_count) & (denominator > 1e-6)
                candidate = torch.where(ready, ((b - cross) / denominator.clamp_min(1e-6)).clamp(0, 1), alpha)
            # Do not promote one weak remaining source to the full mixture budget.
            alpha = torch.where(both_valid, candidate, alpha)
            if c.fusion_rule != 'learned':
                alpha = alpha.detach()
            ready = ready & both_valid
            mixed = scale * (alpha[:, None] * retrieval + (1 - alpha[:, None]) * prediction)
            legacy = mass_r * retrieval + c.predictor_mix * (prediction * c.predictor_confidence)
            completion = torch.where(both_valid[:, None], mixed, legacy)
        return completion, {'fusion_alpha': alpha, 'donor_agreement': agreement,
                            'fusion_group': group, 'fusion_both_valid': both_valid,
                            'fusion_risk_ready': ready}

    @torch.no_grad()
    def update_fusion_risk(self, augmented, target, ids):
        if self.cfg.fusion_rule != 'risk_ema' or not self.training or not len(ids):
            return
        permitted = (self.available[ids].any(1) & ~augmented['mask'][ids].any(1)
                     & augmented['fusion_both_valid'][ids] & (target[ids].detach().norm(dim=1) > 1e-8))
        ids = ids[permitted]
        if not len(ids):
            return
        er = augmented['retrieval'][ids].detach() - target[ids].detach()
        ep = augmented['prediction'][ids].detach() - target[ids].detach()
        moments = torch.stack([er.square().sum(1), ep.square().sum(1), (er * ep).sum(1)], dim=1)
        if not torch.isfinite(moments).all():
            raise FloatingPointError('Nonfinite pseudo-mask fusion moments')
        groups = augmented['fusion_group'][ids]
        counts = torch.bincount(groups, minlength=27)
        sums = moments.new_zeros(27, 3).index_add_(0, groups, moments)
        present = counts > 0
        means = sums / counts.clamp_min(1)[:, None]
        decay = torch.where(self.fusion_risk_count > 0, moments.new_full((27,), self.cfg.risk_ema_decay), moments.new_zeros(27))
        updated = decay[:, None] * self.fusion_risk_moments + (1 - decay[:, None]) * means
        self.fusion_risk_moments[present] = updated[present]
        self.fusion_risk_count.add_(counts)

    def completed_side(self, cf_items, view_mask=None):
        encoded = self.encode(view_mask, sample=False)
        direction = F.normalize(encoded['local'], dim=1)
        confidence = encoded['confidence'].mean(1, keepdim=True)
        observed = direction * confidence
        original_side = F.dropout(observed, p=self.cfg.feature_dropout, training=self.training)
        if self.cfg.graph != 'off':
            original_side = original_side + self.cfg.graph_strength * self.graph_message(original_side, encoded['mask'], confidence.squeeze(1))
        if self.cfg.completion_block == 'identity':
            # Preserve the content graph, history aggregation and pseudo-mask
            # ranking objective, while bypassing explicit completion entirely.
            zero = torch.zeros_like(direction)
            scalar = direction.new_zeros(self.n_items)
            flag = torch.zeros(self.n_items, device=direction.device, dtype=torch.bool)
            details = {'direction': direction, 'confidence': confidence, 'mask': encoded['mask'],
                       'retrieval': zero, 'coverage': scalar, 'prediction': zero,
                       'completion': zero, 'fusion_alpha': scalar, 'donor_agreement': scalar,
                       'fusion_group': scalar.long(), 'fusion_both_valid': flag,
                       'fusion_risk_ready': flag}
            return torch.sparse.mm(self.history, original_side), original_side, details
        retrieval, coverage = self.retrieve(direction, confidence, cf_items)
        prediction = torch.zeros_like(direction)
        if self.predictor is not None:
            # The auxiliary target trains the predictor, without moving the CF
            # inputs to memorize the current content target.
            prediction = F.normalize(self.predictor(F.layer_norm(cf_items.detach(), (self.cfg.dim,))), dim=1)
            prediction = prediction * self.has_interactions[:, None]
        completion, fusion_details = self.fuse_completion(retrieval, coverage, prediction, encoded['mask'])
        counts = encoded['mask'].sum(1)
        target_weight = (counts == 0).float() + self.cfg.single_missing_weight * (counts == 1).float()
        if self.cfg.partial_missing_weight:
            partial = (counts > 0) & (counts < self.n_modalities)
            fraction_missing = 1 - counts.float() / self.n_modalities
            target_weight = target_weight + self.cfg.partial_missing_weight * partial * fraction_missing
        residual = self.cfg.completion_weight * target_weight[:, None] * completion
        if self.cfg.state_gate:
            learned = torch.sigmoid(self.state_gate_logits)
            gate = torch.where(counts == 0, learned[0], torch.where(counts == 1, learned[1], torch.ones_like(learned[0])))
            residual = residual * gate[:, None]
        items = original_side + residual
        users = torch.sparse.mm(self.history, original_side + self.cfg.completion_user_weight * residual)
        details = {'direction': direction, 'confidence': confidence, 'mask': encoded['mask'],
                   'retrieval': retrieval, 'coverage': coverage, 'prediction': prediction,
                   'completion': completion}
        details.update(fusion_details)
        return users, items, details

    def side(self, view_mask=None):
        _, cf_items = self.collaborative()
        users, items, _ = self.completed_side(cf_items, view_mask)
        return users, items

    def representations(self, view_mask=None):
        cf_u, cf_i = self.collaborative()
        side_u, side_i, _ = self.completed_side(cf_i, view_mask)
        c = self.cfg
        return cf_u + c.content_weight * c.user_content * side_u, cf_i + c.content_weight * side_i, side_u, side_i, cf_u, cf_i

    def loss(self, interaction):
        self._prediction_cache = None
        c = self.cfg; u, p, n = interaction
        cf_u, cf_i = self.collaborative()
        side_u, side_i, base = self.completed_side(cf_i)
        users = cf_u + c.content_weight * c.user_content * side_u
        items = cf_i + c.content_weight * side_i
        margin = self._margin(users, items, u, p, n)
        rec = F.softplus(-margin).mean()
        zero = rec.new_zeros(())
        ui_users, ui_items = (cf_u, cf_i) if c.ui_target == 'collaborative' else (users, items)
        ui = self.user_item_contrast(ui_users, ui_items, u, p) if c.ui_weight else zero
        alignment = self.align(side_u, cf_u, u) + self.align(side_i, cf_i, p) if c.side_weight else zero
        predictor_loss, denoise, consistency = zero, zero, zero
        selected = torch.unique(torch.cat([p, n]))
        eligible = selected[self.available[selected].any(1) & self.has_interactions[selected]]
        if self.predictor is not None and c.predictor_weight and len(eligible):
            predictor_loss = (1 - F.cosine_similarity(base['prediction'][eligible], base['direction'][eligible].detach(), dim=1)).mean()
        dropped = torch.zeros(self.n_items, device=rec.device, dtype=torch.bool)
        if c.item_drop:
            dropped = (torch.rand(self.n_items, device=rec.device) < c.item_drop) & self.available.any(1)
            mask = self.available & ~dropped[:, None]
            aug_u, aug_i, augmented = self.completed_side(cf_i, mask)
            aug_margin = self._margin(cf_u + c.content_weight * c.user_content * aug_u,
                                      cf_i + c.content_weight * aug_i, u, p, n)
            rec = .5 * (rec + F.softplus(-aug_margin).mean())
            if c.rank_weight:
                consistency = F.binary_cross_entropy_with_logits(aug_margin, torch.sigmoid(margin.detach()))
            reconstruct = selected[dropped[selected] & (augmented['coverage'][selected] > 1e-6)]
            if c.denoise_weight and len(reconstruct):
                denoise = (1 - F.cosine_similarity(augmented['retrieval'][reconstruct],
                                                  base['direction'][reconstruct].detach(), dim=1)).mean()
            # Update only from selected, originally observed training items hidden
            # in this augmented view. Natural missing content is never a target.
            self.update_fusion_risk(augmented, base['direction'], selected[dropped[selected]])
        reg = (self.user_embedding(u).square().sum() + self.item_embedding(p).square().sum()
               + self.item_embedding(n).square().sum()) / len(u)
        loss = rec + c.ui_weight * ui + c.side_weight * alignment + c.reg_weight * reg
        loss = loss + c.predictor_weight * predictor_loss + c.denoise_weight * denoise + c.rank_weight * consistency
        missing = ~self.available.any(1)
        metrics = {'rec': rec, 'ui_contrast': ui, 'side_alignment': alignment, 'reg': reg,
                   'predictor_cosine_loss': predictor_loss, 'masked_reconstruction': denoise,
                   'rank_consistency': consistency, 'mean_donor_coverage': base['coverage'].mean(),
                   'both_missing_coverage': base['coverage'][missing].mean() if missing.any() else zero,
                   'both_missing_retrieval_alpha': base['fusion_alpha'][missing].mean() if missing.any() else zero,
                   'both_missing_risk_ready': base['fusion_risk_ready'][missing].float().mean() if missing.any() else zero,
                   'item_mask_fraction': dropped.float().mean(), 'side_rms': side_i.square().mean().sqrt()}
        if self.n_modalities > 2:
            metrics = {k.replace('both_missing_', 'all_missing_'): v for k, v in metrics.items()}
        return loss, {k: v.detach().item() for k, v in metrics.items()}
