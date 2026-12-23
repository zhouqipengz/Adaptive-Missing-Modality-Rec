"""Audit frozen real inputs/checkpoints and exercise missing-state boundaries.

No training of real datasets or new selection of test results is performed.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
import argparse
import ast
import gc
import json
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from data.prepare import audit
from engine.runtime import ROOT, availability, apply_arm, digest, seed_everything, write_json
from models import CompletionConfig, CompletionRec


def computational_ast(path):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    return ast.dump(tree, include_attributes=False)


def sparse_equal(actual, expected):
    actual = actual.coalesce()
    indices = actual.indices().numpy()
    rebuilt = sp.csr_matrix((actual.values().numpy(), indices), shape=actual.shape)
    difference = (rebuilt - expected).tocsr()
    assert difference.nnz == 0 or np.max(np.abs(difference.data)) < 2e-7


def real_dataset(dataset):
    preset = json.loads((ROOT / 'configs' / (dataset + '.json')).read_text())
    directory = ROOT / 'data' / dataset
    info = audit(directory, dataset, preset['mask'])
    metadata = json.loads((ROOT / 'checkpoints' / dataset / 'metadata.json').read_text())
    assert preset['parameters'] == metadata['parameters']
    assert all(info['hashes'][name] == value for name, value in metadata['input_sha256'].items())
    checkpoint_path = ROOT / 'checkpoints' / dataset / 'best.pt'
    assert digest(checkpoint_path) == metadata['checkpoint_sha256']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    expected_config = asdict(CompletionConfig(**{k: v for k, v in preset['parameters'].items()
                                              if k in CompletionConfig.__dataclass_fields__}))
    assert checkpoint['model_config'] == expected_config
    state = checkpoint['state_dict']
    frame = pd.read_csv(directory / (dataset + '.inter'), sep='\t')
    train = frame[frame.x_label == 0]
    n_users, n_items = int(frame.userID.max()) + 1, info['items']
    r = sp.csr_matrix((np.ones(len(train), dtype=np.float32), (train.userID, train.itemID)),
                      shape=(n_users, n_items))
    r.sum_duplicates(); r.data[:] = 1
    du = np.asarray(r.sum(1)).ravel(); di = np.asarray(r.sum(0)).ravel()
    norm = sp.diags(1 / np.sqrt(np.maximum(np.r_[du, di], 1)))
    sparse_equal(state['ui_adj'], norm @ sp.bmat([[None, r], [r.T, None]], format='csr') @ norm)
    history = sp.diags(1 / np.maximum(du, 1)) @ r if expected_config['history_norm'] == 'mean' else (
        sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ r @ sp.diags(1 / np.sqrt(np.maximum(di, 1))))
    sparse_equal(state['history'], history)
    keys = np.sort(train.userID.to_numpy(dtype=np.int64) * n_items + train.itemID.to_numpy())
    assert np.array_equal(state['train_keys'].numpy(), keys)
    assert np.array_equal(state['has_interactions'].numpy(), di > 0)
    mask = np.load(directory / ('mask_' + preset['mask'] + '.npy'), allow_pickle=True).item()
    modalities = ('v', 't', 'a') if dataset == 'tiktok' else ('v', 't')
    visible = availability(mask, n_items, modalities, 'cpu').numpy()
    assert np.array_equal(state['available'].numpy(), visible)
    row, col, types = (state[key].numpy() for key in ('edge_row', 'edge_col', 'edge_type'))
    assert np.all(row != col)
    for m in range(len(modalities)):
        selected = types == m + 1
        assert np.all(visible[row[selected], m] & visible[col[selected], m])
        assert np.max(np.bincount(row[selected], minlength=n_items)) <= expected_config['knn']
    # Reconstruct complete co-occurrence rows for a deterministic sample from train R.
    # No dense I x I matrix is needed. Check topK support/weights in the saved state.
    sampled = np.unique(np.linspace(0, n_items - 1, 16, dtype=int))
    rows_b = (sp.diags(1 / np.sqrt(np.maximum(di[sampled], 1))) @ r[:, sampled].T
              @ sp.diags(1 / np.maximum(du, 1)) @ r
              @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))).tocsr()
    for prefix, limit in [('donor', expected_config['retrieval_knn']), ('edge', expected_config['knn'])]:
        rr, cc, vv = (state[prefix + '_' + name].numpy() for name in ('row', 'col', 'value'))
        valid = np.ones(len(rr), dtype=bool) if prefix == 'donor' else types == 0
        assert np.all(rr[valid] != cc[valid]) and np.all(vv[valid] > 0)
        assert np.max(np.bincount(rr[valid], minlength=n_items)) <= limit
        for offset, item in enumerate(sampled):
            co_row = rows_b.getrow(offset)
            candidates = {int(j): float(v) for j, v in zip(co_row.indices, co_row.data) if j != item and v > 0}
            selected = valid & (rr == item)
            assert int(selected.sum()) == min(limit, len(candidates))
            for neighbor, value in zip(cc[selected], vv[selected]):
                assert np.isclose(value, candidates[int(neighbor)], rtol=2e-5, atol=1e-7)
            if selected.any():
                threshold = sorted(candidates.values(), reverse=True)[min(limit, len(candidates)) - 1]
                assert np.min(vv[selected]) >= threshold - 1e-7
    result = dict(input_audit=info, checkpoint_sha256=metadata['checkpoint_sha256'],
                  config_matches_checkpoint=True, ui_graph_train_only_exact=True,
                  history_train_only_exact=True, train_positive_keys_exact=True,
                  mask_matches_checkpoint=True, semantic_endpoints_visible=True,
                  cooccurrence_rows_checked=len(sampled), cooccurrence_topk_and_weights_passed=True)
    del checkpoint, state
    gc.collect()
    return result


def boundary_checks(dataset):
    preset = json.loads((ROOT / 'configs' / (dataset + '.json')).read_text())
    config = CompletionConfig(**{k: v for k, v in preset['parameters'].items()
                                if k in CompletionConfig.__dataclass_fields__})
    rng = np.random.default_rng(41)
    n, users = 80, 12
    features = [torch.tensor(rng.normal(size=(n, dim)), dtype=torch.float32)
                for dim in ([16, 12, 8] if dataset == 'tiktok' else [16, 12])]
    available = torch.ones(n, len(features), dtype=torch.bool)
    available[1, 1:] = False; available[2] = False
    available[10:20, 0] = False; available[20:30, 1] = False
    row = np.repeat(np.arange(users), 6)
    col = np.concatenate([(u * 5 + np.arange(6)) % 65 for u in range(users)])
    r = sp.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(users, n))
    def make(changed, arm='full'):
        inputs = [x.clone() for x in features]
        for m, x in enumerate(inputs):
            x[~available[:, m]] = changed
        parameters = apply_arm(asdict(config), arm)
        seed_everything(666)
        return CompletionRec(inputs[0], inputs[1], available, r, CompletionConfig(**parameters),
                             audio=inputs[2] if len(inputs) == 3 else None).eval()
    model = make(float('nan'))
    clean = make(1e6)
    with torch.no_grad():
        other_state = clean.state_dict()
        for key, value in model.state_dict().items():
            other = other_state[key]
            if value.is_sparse:
                assert torch.equal(value.coalesce().indices(), other.coalesce().indices())
                assert torch.equal(value.coalesce().values(), other.coalesce().values())
            else:
                assert torch.equal(value, other)
        assert torch.equal(model.representations()[0], clean.representations()[0])
        assert torch.equal(model.representations()[1], clean.representations()[1])
        for m in range(len(features)):
            assert torch.count_nonzero(getattr(model, 'feature_' + str(m))[~available[:, m]]) == 0
        encoded = model.encode()
        assert torch.count_nonzero(encoded['local'][2]) == 0
        assert torch.count_nonzero(encoded['confidence'][2]) == 0
        assert torch.allclose(encoded['reliability'][1, 0] / encoded['reliability'][1].sum(0), torch.ones(config.bands))
        before = encoded['confidence'][1].clone()
        model.gates[0][-1].bias.fill_(-2)
        assert torch.all(model.encode()['confidence'][1] < before)
        model.gates[0][-1].bias.zero_()
        _, cf_i = model.collaborative()
        side_u, side_i, details = model.completed_side(cf_i)
        original = F.normalize(model.encode()['local'], dim=1) * details['confidence']
        original = original + config.graph_strength * model.graph_message(original, details['mask'], details['confidence'].squeeze(1))
        counts = available.sum(1)
        fraction = (counts == 0).float() + config.partial_missing_weight * ((counts > 0) & (counts < len(features))) * (1 - counts.float() / len(features))
        residual = config.completion_weight * fraction[:, None] * details['completion']
        assert torch.allclose(side_i, original + residual, atol=1e-7)
        assert torch.allclose(side_u, torch.sparse.mm(model.history, original + config.completion_user_weight * residual), atol=1e-7)
        budget = 1 - config.predictor_mix + config.predictor_mix * config.predictor_confidence
        assert details['completion'].norm(dim=1).max() <= budget + 1e-6
        both = details['fusion_both_valid']
        agreement = details['donor_agreement']
        qr = (1 - config.predictor_mix) * details['coverage'] * agreement
        qp = config.predictor_mix * config.predictor_confidence * model.fusion_degree_support
        assert torch.allclose(details['fusion_alpha'][both], (qr / (qr + qp).clamp_min(1e-8))[both], atol=1e-7)
        assert torch.unique(details['fusion_alpha'][both]).numel() > 1
        assert not details['fusion_alpha'].requires_grad
        assert torch.count_nonzero(details['prediction'][65:]) == 0
        augmented_mask = available.clone(); augmented_mask[0] = False
        augmented = model.encode(augmented_mask)
        assert torch.count_nonzero(augmented['local'][0]) == 0
        # Independently sum typed-edge messages after hiding an endpoint. This
        # exercises semantic-edge removal and the lack of renormalization after q.
        row, col, edge_type = model.edge_row, model.edge_col, model.edge_type
        valid_edges = torch.ones(len(row), dtype=torch.bool)
        for m in range(len(features)):
            valid_edges &= ((edge_type != m + 1) | (augmented_mask[row, m] & augmented_mask[col, m]))
        base_weights = model.edge_value * valid_edges
        denom = torch.zeros(n).index_add_(0, row, base_weights)
        sender_q = augmented['confidence'].mean(1)
        content = torch.arange(n * config.dim, dtype=torch.float32).reshape(n, config.dim) / 100
        expected_message = torch.zeros_like(content)
        for edge in range(len(row)):
            i, j = int(row[edge]), int(col[edge])
            expected_message[i] += base_weights[edge] / denom[i].clamp_min(1e-8) * sender_q[j] * content[j]
        assert torch.allclose(model.graph_message(content, augmented_mask, sender_q), expected_message, atol=2e-5, rtol=2e-6)
        zero_message = model.graph_message(torch.ones(n, config.dim), augmented_mask,
                                           torch.zeros(n))
        assert torch.count_nonzero(zero_message) == 0
        for arm, rho in [('mean05', .5), ('mean1', 1.)]:
            control = make(0., arm)
            assert torch.allclose(control.encode()['confidence'][available.any(1)], torch.full((int(available.any(1).sum()), config.bands), rho))
        control = make(0., 'no_completion')
        su, si, d = control.completed_side(control.collaborative()[1])
        assert torch.count_nonzero(d['completion']) == 0
        assert si[2].norm() > 0, 'No-completion must preserve base graph messages'
        assert torch.allclose(su, torch.sparse.mm(control.history, si), atol=1e-7)
        # Controlled two-donor experiment: coverage fixed, opposing directions cancel.
        model.donor_row = torch.tensor([2, 2]); model.donor_col = torch.tensor([0, 1])
        model.donor_value = torch.ones(2)
        directions = torch.zeros(n, config.dim); directions[0, 0] = 1; directions[1, 0] = -1
        q = torch.zeros(n, 1); q[:2] = .5
        retrieval, coverage = model.retrieve(directions, q, torch.ones(n, config.dim))
        assert torch.isclose(coverage[2], torch.tensor(.5)) and retrieval[2].norm() < 1e-7
        directions[1, 0] = 1
        retrieval, _ = model.retrieve(directions, q, torch.ones(n, config.dim))
        assert torch.isclose(retrieval[2].norm(), torch.tensor(.5 ** config.support_power), atol=1e-7)
    train_model = make(0.)
    train_model.train()
    loss, _ = train_model.loss(torch.tensor([[0, 1, 2], [0, 5, 10], [70, 71, 72]]))
    assert torch.isfinite(loss); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in train_model.parameters() if p.grad is not None)
    return dict(hidden_value_invariance=True, single_modal_strength_freedom=True,
                all_missing_local_zero=True, support_allocation_matches_formula=True,
                distinct_item_allocations=True, completion_budget_bound=True,
                item_and_history_residual_match=True, zero_degree_predictor_zero=True,
                pseudo_mask_local_zero=True, zero_confidence_sender_zero=True,
                pseudo_mask_typed_edge_message_matches=True,
                mean_controls_strength_matches=True, no_completion_keeps_graph=True,
                directional_cancellation_preserved=True, finite_loss_and_gradients=True)


def main(output):
    report = dict(date=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  scope='code/input/checkpoint and small boundary checks; no real-data retraining or full ranking',
                  gpu_available=torch.cuda.is_available())
    manifest = json.loads((ROOT / 'MANIFEST.sha256.json').read_text())
    for path, expected in manifest.items():
        assert digest(ROOT / path) == expected, path
    report['manifest_files_verified'] = len(manifest)
    mapping = json.loads((ROOT / 'docs/source_provenance.json').read_text())['source_mapping']
    report['source_equivalence'] = {}
    for pair in mapping:
        original, local = Path(pair['source']), ROOT / pair['destination']
        if original.exists():
            assert computational_ast(original) == computational_ast(local), pair['destination']
            report['source_equivalence'][pair['destination']] = 'non-import AST identical'
        else:
            report['source_equivalence'][pair['destination']] = 'original unavailable; not compared'
    report['datasets'] = {}
    for dataset in ('baby', 'sports', 'clothing', 'tiktok'):
        report['datasets'][dataset] = real_dataset(dataset)
        report['datasets'][dataset]['boundaries'] = boundary_checks(dataset)
        print(dataset, 'PASS: inputs, saved graph/config, missing-state and completion boundaries', flush=True)
        gc.collect()
    report['passed'] = True
    report['code_sha256'] = {str(p.relative_to(ROOT)): digest(p) for p in ROOT.rglob('*.py') if 'outputs' not in p.parts}
    write_json(output, report)
    print('PASS:', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
