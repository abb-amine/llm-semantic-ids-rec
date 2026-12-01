"""Enrich item metadata with an LLM (our method's first stage).

Usage:
    python scripts/enrich_items.py --dataset ml-1m
    python scripts/enrich_items.py --dataset ml-1m --model Qwen/Qwen2.5-1.5B-Instruct  # lighter

Adds a `text_enriched` column to data/processed/<dataset>/items.csv
and caches raw generations to artifacts/enrichment/<dataset>_<model>.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from recsys.enrich import enrich_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--no-4bit", action="store_true", help="disable 4-bit quantization")
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--limit", type=int, default=0, help="enrich only first N items (smoke test)")
    args = ap.parse_args()

    items_path = Path(ROOT) / "data" / "processed" / args.dataset / "items.csv"
    if not items_path.exists():
        sys.exit(f"[enrich] missing {items_path} — run scripts/prepare_data.py first")
    items = pd.read_csv(items_path)

    if args.limit > 0:
        items = items.head(args.limit).copy()
        print(f"[enrich] smoke test on first {len(items)} items")

    safe_model = args.model.replace("/", "-")
    cache = Path(ROOT) / "artifacts" / "enrichment" / f"{args.dataset}_{safe_model}.jsonl"

    from recsys.enrich import ItemEnricher

    enricher = ItemEnricher(
        model_name=args.model,
        max_new_tokens=args.max_new_tokens,
        use_4bit=not args.no_4bit,
    )
    enriched = enrich_dataset(items, cache_path=cache, enricher=enricher)

    if args.limit > 0:
        # smoke test: print examples, don't overwrite the full items.csv
        for row in enriched.head(min(3, len(enriched))).itertuples(index=False):
            print(f"\n--- item {row.item_id}: {row.title}")
            print(f"BEFORE: {row.text}")
            print(f"AFTER : {row.text_enriched}")
        return

    # merge back onto the FULL items table (cache holds all of them)
    full = pd.read_csv(items_path)
    full = full.drop(columns=["text_enriched"], errors="ignore")
    merged = full.merge(
        enriched[["item_id", "text_enriched"]], on="item_id", how="left"
    )
    merged["text_enriched"] = merged["text_enriched"].fillna(merged["text"])
    merged.to_csv(items_path, index=False)
    print(f"[enrich] wrote text_enriched for {len(merged)} items -> {items_path}")


if __name__ == "__main__":
    main()
