"""Train + evaluate a baseline (itemknn | sasrec).

Usage:
    python scripts/train_baselines.py --model itemknn --dataset ml-1m
    python scripts/train_baselines.py --model sasrec  --dataset ml-1m --seed 42

Writes metrics JSON to artifacts/baselines/<model>_<dataset>_seed<seed>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from recsys.data.dataset import EvalCases, SeqTrainDataset, build_user_sequences
from recsys.evaluate import evaluate_model
from recsys.metrics import format_metrics
from recsys.models import ItemKNN, SASRec
from recsys.seed import get_device, seed_everything


def load_split(name: str, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = Path(ROOT) / "data" / "processed" / dataset
    for f in ("train.csv", "valid.csv", "test.csv", "items.csv"):
        if not (d / f).exists():
            sys.exit(f"[train] missing {d / f} — run scripts/prepare_data.py first")
    return (
        pd.read_csv(d / "train.csv"),
        pd.read_csv(d / "valid.csv"),
        pd.read_csv(d / "test.csv"),
        pd.read_csv(d / "items.csv"),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["itemknn", "sasrec"])
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--knn-k", type=int, default=100)
    ap.add_argument("--patience", type=int, default=5, help="early stop on valid ndcg@10")
    ap.add_argument("--ks", default="10,20,50")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device()
    ks = tuple(int(k) for k in args.ks.split(","))

    train, valid, test, items = load_split(args.model, args.dataset)
    # full catalog: cold items are never in train but must still be scoreable
    n_items = int(max(items["item_id"].max(), test["item_id"].max())) + 1
    print(f"[train] {args.model} on {args.dataset}: n_items={n_items} device={device}")

    full_seqs = build_user_sequences(pd.concat([train, valid, test], ignore_index=True))
    test_cases = EvalCases.build(full_seqs, test, max_len=args.max_len, cold_items=None)
    print(f"[train] eval cases: {len(test_cases)}")

    out_dir = Path(ROOT) / "artifacts" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------------------------------------------------------- ItemKNN
    if args.model == "itemknn":
        model = ItemKNN(k=args.knn_k).fit(train, n_items=n_items)
        # score in batches to bound memory
        scores_parts = []
        for i in range(0, len(test_cases), 512):
            hist = test_cases.history[i:i + 512]
            scores_parts.append(model.score_users(hist))
        scores = np.concatenate(scores_parts, axis=0)

        from recsys.evaluate import _ranks_from_scores
        from recsys.metrics import evaluate_ranks

        ranks = _ranks_from_scores(scores, test_cases.targets, test_cases.history)
        metrics = evaluate_ranks(ranks, ks)
        # cold/warm stratification
        for name, mask in (("cold", test_cases.is_cold), ("warm", ~test_cases.is_cold)):
            if mask.sum():
                for k, v in evaluate_ranks(ranks[mask], ks).items():
                    metrics[f"{name}/{k}"] = v

    # ---------------------------------------------------------------- SASRec
    else:
        ds = SeqTrainDataset(build_user_sequences(train), max_len=args.max_len, pad_id=0)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            drop_last=True, num_workers=0)
        model = SASRec(
            n_items=n_items, max_len=args.max_len, dim=args.dim,
            n_layers=args.layers, n_heads=2, dropout=0.2,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        best_ndcg, best_state, bad = -1.0, None, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, n = 0.0, 0
            for hist, target in loader:
                hist, target = hist.to(device), target.to(device)
                loss = model.loss(hist, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item()
                n += 1
            sched.step()

            val = evaluate_model(model, test_cases, ks=ks, device=device)
            print(f"[epoch {epoch:02d}] loss={total / max(n, 1):.4f}  {format_metrics({k: v for k, v in val.items() if not k.startswith(('cold', 'warm'))})}")

            ndcg = val["ndcg@10"]
            if ndcg > best_ndcg:
                best_ndcg, bad = ndcg, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"[train] early stop at epoch {epoch} (best ndcg@10={best_ndcg:.4f})")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        metrics = evaluate_model(model, test_cases, ks=ks, device=device)

    # ---------------------------------------------------------------- report
    elapsed = time.time() - t0
    print(f"\n=== {args.model} / {args.dataset} / seed={args.seed} ({elapsed:.0f}s) ===")
    print(format_metrics(metrics))

    out = {
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "elapsed_sec": round(elapsed, 1),
        "args": vars(args),
        "metrics": metrics,
    }
    out_path = out_dir / f"{args.model}_{args.dataset}_seed{args.seed}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[train] saved -> {out_path}")


if __name__ == "__main__":
    main()
