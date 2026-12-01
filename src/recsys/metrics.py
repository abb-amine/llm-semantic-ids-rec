"""Ranking metrics for recommendation: Recall@K, NDCG@K, HitRate@K.

All functions accept per-user ranks of the *target* item(s), 1-based, where
rank 1 means the target was ranked first. Users without a valid target can be
encoded as rank = inf (or a rank larger than max_k) and are handled per the
`mask` convention in `aggregate`.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    """Fraction of users whose target item appears in the top-K."""
    ranks = np.asarray(ranks, dtype=np.float64)
    return float(np.mean(ranks <= k))


def hitrate_at_k(ranks: np.ndarray, k: int) -> float:
    """Same as Recall@K for the single-target protocol."""
    return recall_at_k(ranks, k)


def ndcg_at_k(ranks: np.ndarray, k: int) -> float:
    """NDCG@K with a single relevant item: 1/log2(rank+1) if rank <= K else 0."""
    ranks = np.asarray(ranks, dtype=np.float64)
    hits = ranks <= k
    # log2(rank + 1): rank 1 -> 1.0, rank 3 -> 2 bits
    gains = np.where(hits, 1.0 / np.log2(np.minimum(ranks, np.inf) + 1.0), 0.0)
    return float(np.mean(gains))


def evaluate_ranks(ranks: np.ndarray, ks: Iterable[int] = (10, 20, 50)) -> dict[str, float]:
    """Compute all metrics for a set of ks. Returns flat dict: recall@10, ndcg@10, ..."""
    ranks = np.asarray(ranks, dtype=np.float64)
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranks, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranks, k)
        out[f"hit@{k}"] = hitrate_at_k(ranks, k)
    return out


def format_metrics(metrics: dict[str, float], precision: int = 4) -> str:
    return "  ".join(f"{k}={v:.{precision}f}" for k, v in sorted(metrics.items()))


def aggregate_across_seeds(
    runs: list[dict[str, float]],
) -> dict[str, tuple[float, float]]:
    """Mean ± std over multiple seed runs. Returns {metric: (mean, std)}."""
    if not runs:
        return {}
    keys = sorted(runs[0].keys())
    out: dict[str, tuple[float, float]] = {}
    for key in keys:
        vals = np.array([r[key] for r in runs], dtype=np.float64)
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[key] = (float(np.mean(vals)), std)
    return out


def mean_pm_std(mean: float, std: float, precision: int = 4) -> str:
    return f"{mean:.{precision}f} ± {std:.{precision}f}"


# Keep math imported for potential external use of log2 in extensions.
_ = math
