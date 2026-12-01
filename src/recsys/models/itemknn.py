"""ItemKNN — the 'strong simple baseline' every new method must beat.

Reference: "We're Still Doing It (All) Wrong" (arXiv:2509.09414) shows
properly-tuned ItemKNN/MostPop are frequently competitive with deep models.
Include this or reviewers will.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


class ItemKNN:
    """Cosine similarity over the item-item co-occurrence matrix."""

    def __init__(self, k: int = 100, shrinkage: float = 0.0) -> None:
        self.k = k
        self.shrinkage = shrinkage
        self.sim: sp.csr_matrix | None = None
        self.n_items: int = 0

    def fit(self, interactions: pd.DataFrame, n_items: int | None = None) -> "ItemKNN":
        # full catalog size (pass it in); cold-start items must be scoreable
        self.n_items = int(n_items if n_items is not None else interactions["item_id"].max() + 1)
        # binary user-item matrix
        ui = sp.csr_matrix(
            (
                np.ones(len(interactions), dtype=np.float32),
                (interactions["user_id"].to_numpy(), interactions["item_id"].to_numpy()),
            ),
            shape=(int(interactions["user_id"].max()) + 1, n_items),
        )
        # item-item co-occurrence with cosine normalization
        co = (ui.T @ ui).tocsr().astype(np.float32)
        if self.shrinkage > 0:
            co = co * (co / (co + self.shrinkage))
        norms = np.sqrt(co.diagonal())
        norms[norms == 0] = 1.0
        inv = sp.diags(1.0 / norms)
        sim = (inv @ co @ inv).tocsr()
        # drop self-similarity
        sim.setdiag(0.0)
        # keep top-k neighbours per item
        sim = self._topk(sim, self.k)
        self.sim = sim
        return self

    @staticmethod
    def _topk(sim: sp.csr_matrix, k: int) -> sp.csr_matrix:
        if k <= 0:
            return sim
        data, indices, indptr = sim.data, sim.indices, sim.indptr
        out_data, out_ind, out_ptr = [], [], [0]
        for i in range(sim.shape[0]):
            start, end = indptr[i], indptr[i + 1]
            row_data, row_idx = data[start:end], indices[start:end]
            if len(row_data) > k:
                top = np.argpartition(row_data, -k)[-k:]
                row_data, row_idx = row_data[top], row_idx[top]
            order = np.argsort(-row_data)
            out_data.append(row_data[order])
            out_ind.append(row_idx[order])
            out_ptr.append(out_ptr[-1] + len(order))
        return sp.csr_matrix(
            (np.concatenate(out_data), np.concatenate(out_ind), out_ptr), shape=sim.shape
        )

    def score_users(self, history: np.ndarray, candidates: np.ndarray | None = None) -> np.ndarray:
        """Score every item for a batch of histories. Returns (n_users, n_items)."""
        assert self.sim is not None, "call fit() first"
        n_users = history.shape[0]
        # binary matrix of the recent history (last item wins; dedupe)
        rows, cols = [], []
        for u in range(n_users):
            seen = np.unique(history[u][history[u] >= 0])
            seen = seen[seen < self.n_items]
            rows.extend([u] * len(seen))
            cols.extend(seen.tolist())
        ui = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_users, self.n_items),
        )
        scores = (ui @ self.sim).toarray()
        if candidates is not None:
            mask = np.full(self.n_items, -np.inf, dtype=np.float32)
            mask[candidates] = 0.0
            scores = scores + mask
        return scores
