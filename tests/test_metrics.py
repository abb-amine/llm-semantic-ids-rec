"""Sanity tests for the metrics — a wrong metric is the worst failure mode."""

from __future__ import annotations

import math

import numpy as np
import pytest

from recsys.metrics import (
    aggregate_across_seeds,
    evaluate_ranks,
    ndcg_at_k,
    recall_at_k,
)


def test_rank_one_is_perfect():
    ranks = np.array([1, 1, 1])
    assert recall_at_k(ranks, 10) == 1.0
    assert ndcg_at_k(ranks, 10) == 1.0


def test_rank_outside_k_is_zero():
    ranks = np.array([11, 20, 100])
    assert recall_at_k(ranks, 10) == 0.0
    assert ndcg_at_k(ranks, 10) == 0.0


def test_ndcg_position_discount():
    # rank 3 -> 1/log2(4) = 0.5
    ranks = np.array([3])
    assert ndcg_at_k(ranks, 5) == pytest.approx(0.5)
    ranks = np.array([2])
    assert ndcg_at_k(ranks, 5) == pytest.approx(1 / math.log2(3))


def test_partial_hits():
    # ranks 1 and 6 are within @10 (2/3); only rank 1 is within @5 (1/3)
    ranks = np.array([1, 6, 50])
    assert recall_at_k(ranks, 10) == pytest.approx(2 / 3)
    assert recall_at_k(ranks, 5) == pytest.approx(1 / 3)


def test_evaluate_ranks_keys():
    out = evaluate_ranks(np.array([1, 2, 3]), ks=(10, 20))
    assert set(out) == {"recall@10", "ndcg@10", "hit@10", "recall@20", "ndcg@20", "hit@20"}


def test_aggregate_across_seeds():
    runs = [{"recall@10": 0.10, "ndcg@10": 0.02},
            {"recall@10": 0.20, "ndcg@10": 0.04},
            {"recall@10": 0.30, "ndcg@10": 0.06}]
    agg = aggregate_across_seeds(runs)
    assert agg["recall@10"][0] == pytest.approx(0.20)
    assert agg["recall@10"][1] == pytest.approx(0.10)