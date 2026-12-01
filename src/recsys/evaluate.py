"""Full-ranking evaluation shared by every model.

Protocol: for each user, rank ALL items (excluding items already in the
history — a user cannot be recommended something they've consumed) and record
the rank of the held-out target. This is the standard, non-sampled protocol;
sampled metrics are not comparable across papers.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import evaluate_ranks
from .data.dataset import EvalCases


def _ranks_from_scores(
    scores: np.ndarray,
    targets: np.ndarray,
    history: np.ndarray,
    pad_id: int = 0,
) -> np.ndarray:
    """Turn (n_users, n_items) score matrix into 1-based target ranks.

    Items present in the user's history (except the target itself) are
    masked to -inf so they cannot occupy the top of the list.
    """
    n_users, n_items = scores.shape
    # a NaN score would make "better items = 0" and fake a rank-1 — never allow it
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-1e30, posinf=-1e30)
    for u in range(n_users):
        seen = np.unique(history[u])
        # valid ids only; keep the target so it can be ranked
        seen = seen[(seen != pad_id) & (seen != targets[u]) & (seen < n_items)]
        scores[u, seen] = -np.inf

    target_scores = scores[np.arange(n_users), targets]
    # rank = 1 + number of items scoring strictly higher
    # ties broken deterministically in favour of the target (conservative? no —
    # we count only strictly-better items, which is the common convention)
    better = (scores > target_scores[:, None]).sum(axis=1)
    return better.astype(np.int64) + 1


@torch.no_grad()
def evaluate_model(
    model,
    cases: EvalCases,
    ks: tuple[int, ...] = (10, 20, 50),
    batch_size: int = 256,
    device: torch.device | None = None,
    score_fn=None,
    stratify_cold: bool = True,
) -> dict[str, float]:
    """Evaluate a model on fixed EvalCases.

    `score_fn(history_tensor) -> (B, n_items) np.ndarray|torch.Tensor`
      defaults to `model.score_last`.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if score_fn is None:
        score_fn = model.score_last

    all_scores: list[np.ndarray] = []
    loader = DataLoader(
        range(len(cases)), batch_size=batch_size, shuffle=False
    )
    for idx in loader:
        idx = np.asarray(idx)
        hist = torch.as_tensor(cases.history[idx], dtype=torch.long, device=device)
        s = score_fn(hist)
        if isinstance(s, torch.Tensor):
            s = s.detach().cpu().numpy()
        all_scores.append(s)

    scores = np.concatenate(all_scores, axis=0)
    ranks = _ranks_from_scores(scores, cases.targets, cases.history)

    metrics = evaluate_ranks(ranks, ks)

    if stratify_cold and cases.is_cold.any() and (~cases.is_cold).any():
        for name, mask in (("cold", cases.is_cold), ("warm", ~cases.is_cold)):
            if mask.sum() == 0:
                continue
            for k, v in evaluate_ranks(ranks[mask], ks).items():
                metrics[f"{name}/{k}"] = v
    return metrics
