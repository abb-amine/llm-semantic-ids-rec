"""Prepare a dataset: download -> remap ids -> temporal split -> cold-start split.

Usage:
    python scripts/prepare_data.py --dataset ml-1m --cold-frac 0.2 --seed 42

Outputs (data/processed/<dataset>/):
    train.csv, valid.csv, test.csv       (user_id, item_id, timestamp)
    items.csv                            (item_id, title, genres, text)
    splits.json                          (metadata: sizes, cold list, seed)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from recsys.data.download import load_dataset, remap_ids
from recsys.data.splits import (
    assign_cold_items,
    drop_cold_from_train,
    split_test_by_temperature,
    temporal_leave_one_last,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ml-1m", choices=["ml-1m", "ml-100k"])
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--cold-frac", type=float, default=0.2)
    ap.add_argument("--min-len", type=int, default=3, help="min interactions per user")
    ap.add_argument("--min-item-train", type=int, default=1,
                    help="cold candidates need >= this many train interactions")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.data_root)
    out_dir = raw_dir / "processed" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[prepare] loading {args.dataset} ...")
    ratings, movies = load_dataset(args.dataset, raw_dir)
    ratings, movies, user2idx, item2idx = remap_ids(ratings, movies)
    print(f"[prepare] {len(ratings)} interactions, "
          f"{ratings['user_id'].nunique()} users, {ratings['item_id'].nunique()} items")

    train, valid, test = temporal_leave_one_last(ratings, min_len=args.min_len)
    print(f"[prepare] temporal split: train={len(train)} valid={len(valid)} test={len(test)}")

    # Cold-start: identify cold items, then purge them from train/valid
    flagged_train, cold_items = assign_cold_items(
        train, cold_frac=args.cold_frac,
        min_train_interactions_per_item=args.min_item_train, seed=args.seed,
    )
    flagged_valid = valid.copy()
    flagged_valid["is_cold"] = flagged_valid["item_id"].isin(cold_items)
    train_c, valid_c = drop_cold_from_train(flagged_train, flagged_valid, cold_items)
    test_cold, test_warm = split_test_by_temperature(test, cold_items)

    print(f"[prepare] cold items: {len(cold_items)} "
          f"({len(cold_items) / max(len(item2idx), 1):.1%} of catalog)")
    print(f"[prepare] purged from train: {len(train) - len(train_c)} rows")
    print(f"[prepare] test targets: cold={len(test_cold)} warm={len(test_warm)}")

    train_c.to_csv(out_dir / "train.csv", index=False)
    valid_c.to_csv(out_dir / "valid.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    test_cold.to_csv(out_dir / "test_cold.csv", index=False)
    test_warm.to_csv(out_dir / "test_warm.csv", index=False)
    movies.to_csv(out_dir / "items.csv", index=False)

    meta = {
        "dataset": args.dataset,
        "seed": args.seed,
        "cold_frac": args.cold_frac,
        "n_users": int(ratings["user_id"].nunique()),
        "n_items": int(len(item2idx)),
        "n_train": int(len(train_c)),
        "n_valid": int(len(valid_c)),
        "n_test": int(len(test)),
        "n_test_cold": int(len(test_cold)),
        "n_test_warm": int(len(test_warm)),
        "n_cold_items": len(cold_items),
        "cold_items": sorted(cold_items),
        "min_len": args.min_len,
    }
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[prepare] saved -> {out_dir}")


if __name__ == "__main__":
    main()
