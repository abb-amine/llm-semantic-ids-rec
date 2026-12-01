"""Aggregate result JSONs into paper-ready tables (mean ± std over seeds).

    python scripts/make_tables.py --dataset ml-100k --ks 10 20 50

Reads artifacts/results/*.json + artifacts/baselines/*.json, groups by
(model, text_col, seed) and prints a Markdown table. Cold/warm rows included.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def collect(patterns: list[str]) -> list[dict]:
    out: list[dict] = []
    for pat in patterns:
        for path in glob.glob(str(ROOT / pat)):
            with open(path, "r", encoding="utf-8") as f:
                rec = json.load(f)
            rec["_path"] = path
            out.append(rec)
    return out


def fmt(values: list[float]) -> str:
    m = float(np.mean(values))
    if len(values) > 1:
        return f"{m:.4f} ± {np.std(values, ddof=1):.4f}  (n={len(values)})"
    return f"{m:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ml-100k")
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 20, 50])
    args = ap.parse_args()

    recs = collect(["artifacts/results/*.json", "artifacts/baselines/*.json"])
    recs = [r for r in recs if r["dataset"] == args.dataset]
    if not recs:
        sys.exit(f"[tables] no results for dataset={args.dataset}")

    groups: dict[tuple[str, str], dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in recs:
        key = (r["model"], r.get("text_col", r["model"]))
        groups[key][r["seed"]].append(r["metrics"])

    rows = []
    for (model, variant), by_seed in sorted(groups.items()):
        metrics_list: list[dict[str, float]] = []
        for seed, lst in sorted(by_seed.items()):
            metrics_list.extend(lst)
        row = {"model": model, "variant": variant, "n_seeds": len(by_seed)}
        for metric in ("recall", "ndcg"):
            for k in args.ks:
                key = f"{metric}@{k}"
                if all(key in m for m in metrics_list):
                    row[key] = [m[key] for m in metrics_list]
        # cold/warm stratification
        for prefix in ("cold", "warm"):
            row[f"{prefix}/recall@10"] = [
                m[f"{prefix}/recall@10"] for m in metrics_list
                if f"{prefix}/recall@10" in m
            ]
        rows.append(row)

    print(f"\n## {args.dataset} — full-ranking evaluation\n")
    header = ["model", "variant", "n_seeds"] + [
        f"{m}@{k}" for m in ("recall", "ndcg") for k in args.ks
    ]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        cells = [str(row["model"]), str(row["variant"]), str(row["n_seeds"])]
        for m in ("recall", "ndcg"):
            for k in args.ks:
                key = f"{m}@{k}"
                cells.append(fmt(row[key]) if row.get(key) else "—")
        print("| " + " | ".join(cells) + " |")

    print(f"\n## {args.dataset} — cold vs warm (Recall@10)\n")
    print("| model | variant | cold/recall@10 | warm/recall@10 |")
    print("|---|---|---|---|")
    for row in rows:
        c = row.get("cold/recall@10")
        w = row.get("warm/recall@10")
        print(f"| {row['model']} | {row['variant']} | "
              f"{fmt(c) if c else '—'} | {fmt(w) if w else '—'} |")


if __name__ == "__main__":
    main()