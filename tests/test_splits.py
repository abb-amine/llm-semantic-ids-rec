"""Split correctness — temporal order and cold-start purging must be exact."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.data.splits import (
    assign_cold_items,
    drop_cold_from_train,
    split_test_by_temperature,
    temporal_leave_one_last,
)


def _interactions() -> pd.DataFrame:
    rows = []
    ts = 0
    for u in range(5):
        for it in range(10):
            rows.append({"user_id": u, "item_id": it, "timestamp": ts})
            ts += 1
    return pd.DataFrame(rows)


def test_temporal_leave_one_last_sizes():
    train, valid, test = temporal_leave_one_last(_interactions(), min_len=3)
    assert len(train) == 40   # 8 per user
    assert len(valid) == 5    # 1 per user
    assert len(test) == 5     # 1 per user


def test_temporal_never_leaks_future():
    train, valid, test = temporal_leave_one_last(_interactions())
    for u in range(5):
        last_train = train[train["user_id"] == u]["timestamp"].max()
        val_ts = valid[valid["user_id"] == u]["timestamp"].iloc[0]
        test_ts = test[test["user_id"] == u]["timestamp"].iloc[0]
        assert last_train < val_ts < test_ts, "chronological order violated"


def test_min_len_filters_short_users():
    train, valid, test = temporal_leave_one_last(_interactions(), min_len=11)
    # every user has exactly 10 -> none qualify
    assert len(train) == len(valid) == len(test) == 0


def test_cold_items_are_reproducible():
    inter = _interactions()
    _, cold_a = assign_cold_items(inter, cold_frac=0.2, seed=42)
    _, cold_b = assign_cold_items(inter, cold_frac=0.2, seed=42)
    assert cold_a == cold_b, "same seed must give same cold set"
    assert len(cold_a) == 2  # 20% of 10 items
    # the least-seen items are picked first (ties broken deterministically)
    assert cold_a == {0, 1}


def test_cold_purge_removes_interactions():
    inter = _interactions()
    flagged, cold = assign_cold_items(inter, cold_frac=0.2, seed=42)
    train, valid, test = temporal_leave_one_last(flagged)
    train, valid = drop_cold_from_train(train, valid, cold)
    assert train["item_id"].isin(cold).sum() == 0, "cold item leaked into train"
    assert valid["item_id"].isin(cold).sum() == 0, "cold item leaked into valid"


def test_test_temperature_split_partitions():
    test = pd.DataFrame({"user_id": [0, 1, 2], "item_id": [1, 4, 9],
                         "timestamp": [1, 2, 3]})
    cold, warm = split_test_by_temperature(test, {1, 9})
    assert set(cold["item_id"]) == {1, 9}
    assert set(warm["item_id"]) == {4}