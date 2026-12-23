"""Cached vectorized implementation of the existing user-macro group metrics."""
import numpy as np


class GroupEvaluator:
    def __init__(self, positives, groups):
        self.groups = groups
        self.n_users = len(positives)
        self.n_items = len(groups['all'])
        unique = [np.unique(p) for p in positives]
        self.positive_items = np.concatenate(unique).astype(np.int64)
        self.positive_users = np.repeat(np.arange(self.n_users), [len(p) for p in unique])
        self.keys = self.positive_users * self.n_items + self.positive_items
        self.counts = {name: np.bincount(self.positive_users, weights=flags[self.positive_items],
                                        minlength=self.n_users).astype(np.int64)
                       for name, flags in groups.items()}

    def evaluate(self, topk, names=None, ks=(20, 50)):
        query = np.arange(self.n_users)[:, None] * self.n_items + topk
        where = np.searchsorted(self.keys, query)
        hit = (where < len(self.keys)) & (self.keys[np.minimum(where, len(self.keys) - 1)] == query)
        discount = 1. / np.log2(np.arange(topk.shape[1]) + 2)
        cumulative = discount.cumsum()
        result = {}
        for name in self.groups if names is None else names:
            flags = self.groups[name]; counts = self.counts[name]; eligible = counts > 0
            entry = {'items': int(flags.sum()), 'users': int(eligible.sum()), 'positives': int(counts.sum())}
            hit_group = hit & flags[topk]
            for k in ks:
                if not eligible.any():
                    entry.update({f'recall@{k}': None, f'ndcg@{k}': None, f'micro_recall@{k}': None})
                    continue
                matched = hit_group[:, :k].sum(1)
                dcg = (hit_group[:, :k] * discount[:k]).sum(1)
                ideal = cumulative[np.minimum(counts[eligible], k) - 1]
                entry[f'recall@{k}'] = float((matched[eligible] / counts[eligible]).mean())
                entry[f'ndcg@{k}'] = float((dcg[eligible] / ideal).mean())
                entry[f'micro_recall@{k}'] = float(matched.sum() / counts.sum())
            result[name] = entry
        return result
