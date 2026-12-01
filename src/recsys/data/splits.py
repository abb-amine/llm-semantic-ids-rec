"""Split protocols: temporal leave-one-last + cold-start item holdout.

Why temporal, not random: random splits leak the future into training and
inflate every metric (a core criticism in "We're Still Doing It (All) Wrong",
arXiv:2509.09414). We split each user's history by time.

Cold-start protocol:
  1. choose a fraction of ITEMS to be "cold"
  2. remove *all* their interactions from train (and valid) — they exist only at test
  3. report metrics separately for test targets that are cold vs warm
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_leave_one_last(
    interactions: pd.DataFrame,
    min_len: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user chronological split: last item -> test, 2nd-last -> valid, rest -> train.

    Requires >= `min_len` interactions per user (3 => at least 1 train item).

    Returns (train, valid, test), each with columns [user_id, item_id, timestamp].
    """
    inter = interactions.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
    counts = inter.groupby("user_id").size()
    inter = inter[inter["user_id"].isin(counts[counts >= min_len].index)]

    # rank position within user (0-based, chronological)
    inter = inter.copy()
    inter["pos"] = inter.groupby("user_id").cumcount()
    n = inter.groupby("user_id")["pos"].transform("max")

    is_test = inter["pos"] == n
    is_valid = inter["pos"] == (n - 1)

    train = inter[~(is_test | is_valid)][["user_id", "item_id", "timestamp"]]
    valid = inter[is_valid][["user_id", "item_id", "timestamp"]]
    test = inter[is_test][["user_id", "item_id", "timestamp"]]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def assign_cold_items(
    interactions: pd.DataFrame,
    cold_frac: float = 0.2,
    min_train_interactions_per_item: int = 1,
    seed: int = 42,
) -> tuple[pd.DataFrame, set[int]]:
    """Mark a reproducible fraction of items as COLD.

    Strategy: rank items by their number of interactions, take the *least* seen
    `cold_frac` of them (long-tail items — the realistic cold-start case),
    optionally requiring at least `min_train_interactions_per_item` so we know
    their ground-truth target exists at test time.

    Returns (train_with_flag, cold_item_ids) where train has a boolean `is_cold`
    column; callers must then DROP cold items' rows from train/valid.
    """
    if not 0.0 <= cold_frac < 1.0:
        raise ValueError("cold_frac must be in [0, 1)")

    counts = interactions.groupby("item_id").size().sort_values()
    eligible = counts[counts >= min_train_interactions_per_item].index.to_numpy()
    n_cold = int(round(len(eligible) * cold_frac))
    rng = np.random.default_rng(seed)

    # Deterministic: sort by (count, id), take the least-seen tail, shuffle order.
    ordered = sorted(eligible, key=lambda i: (int(counts[i]), int(i)))
    cold = ordered[:n_cold]
    rng.shuffle(cold)
    cold_set = set(int(i) for i in cold)

    flagged = interactions.copy()
    flagged["is_cold"] = flagged["item_id"].isin(cold_set)
    return flagged, cold_set


def drop_cold_from_train(
    flagged_train: pd.DataFrame, flagged_valid: pd.DataFrame, cold_items: set[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove every train/valid interaction involving a cold item."""
    train = flagged_train[~flagged_train["item_id"].isin(cold_items)]
    valid = flagged_valid[~flagged_valid["item_id"].isin(cold_items)]
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def split_test_by_temperature(
    test: pd.DataFrame, cold_items: set[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split test targets into (cold, warm) for separate reporting."""
    is_cold = test["item_id"].isin(cold_items)
    return test[is_cold].reset_index(drop=True), test[~is_cold].reset_index(drop=True)
