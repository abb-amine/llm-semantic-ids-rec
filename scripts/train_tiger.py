"""Train the generative recommender over Semantic IDs (our METHOD).

    # content-only semantic IDs — the baseline
    python scripts/train_tiger.py --dataset ml-1m --text-col text

    # LLM-enriched semantic IDs — our method
    python scripts/train_tiger.py --dataset ml-1m --text-col text_enriched

Requires artifacts/rqvae/<text-col>_<dataset>/semantic_ids.npy
(train it first with scripts/train_rqvae.py).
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

from recsys.data.dataset import build_user_sequences
from recsys.evaluate import evaluate_model
from recsys.metrics import format_metrics
from recsys.models import SemanticIDRecommender
from recsys.seed import get_device, seed_everything


def load_codes(dataset: str, text_col: str, n_items: int) -> np.ndarray:
    """Return codes[n_items, n_levels] indexed by item_id."""
    d = Path(ROOT) / "data" / "processed" / dataset
    rq_dir = Path(ROOT) / "artifacts" / "rqvae" / f"{text_col}_{dataset}"
    for p in (rq_dir / "semantic_ids.npy", d / "items.csv"):
        if not p.exists():
            sys.exit(f"[tiger] missing {p} — run prepare_data.py / train_rqvae.py first")

    items = pd.read_csv(d / "items.csv")
    codes_full = np.load(rq_dir / "semantic_ids.npy").astype(np.int64)

    if len(codes_full) != len(items):
        sys.exit(f"[tiger] codes ({len(codes_full)}) vs items ({len(items)}) mismatch")

    item_ids = items["item_id"].to_numpy()
    if item_ids.max() >= n_items:
        n_items = int(item_ids.max()) + 1
    codes = np.zeros((n_items, codes_full.shape[1]), dtype=np.int64)
    codes[item_ids] = codes_full
    return codes


def build_training_examples(
    sequences: dict[int, list[int]],
    codes: np.ndarray,
    max_items: int = 50,
    bos: int = 1,
    offset: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten each user's item-code stream for next-token prediction.

    Returns (inputs, targets), left-padded with 0, shape (N, T) where
    T <= max_items * n_levels + 1.
    """
    n_levels = codes.shape[1]
    streams: list[list[int]] = []
    for seq in sequences.values():
        if len(seq) < 2:
            continue
        # [BOS, c1,c2,c3 of item1, c1,c2,c3 of item2, ...]
        toks: list[int] = [bos]
        for it in seq[-max_items:]:
            toks.extend((codes[it] + offset).tolist())   # codes -> vocab ids
        streams.append(toks)

    T = max(len(s) for s in streams)
    inputs = np.zeros((len(streams), T - 1), dtype=np.int64)
    targets = np.zeros((len(streams), T - 1), dtype=np.int64)
    for r, s in enumerate(streams):
        x, y = s[:-1], s[1:]
        # RIGHT-pad (natural order): leading PAD tokens create fully-masked
        # attention rows → NaN that contaminates the whole row.
        inputs[r, :len(x)] = x
        targets[r, :len(y)] = y
    return inputs, targets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--text-col", default="text", choices=["text", "text_enriched"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--max-items", type=int, default=50,
                    help="max history items (each item = n_levels tokens)")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--ks", default="10,20,50")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device()
    ks = tuple(int(k) for k in args.ks.split(","))

    d = Path(ROOT) / "data" / "processed" / args.dataset
    train, valid, test = (pd.read_csv(d / "train.csv"),
                          pd.read_csv(d / "valid.csv"),
                          pd.read_csv(d / "test.csv"))
    cold_items = set(json.loads((d / "splits.json").read_text(encoding="utf-8"))["cold_items"])
    n_items = int(max(train["item_id"].max(), test["item_id"].max())) + 1
    codes = load_codes(args.dataset, args.text_col, n_items)
    n_levels = codes.shape[1]
    print(f"[tiger] codes {codes.shape} | cold items: {len(cold_items)} | device {device}")

    BOS, EOS, PAD, OFFSET = 1, 2, 0, 3

    # ------------------------------------------------------------------ train
    train_seqs = build_user_sequences(train)
    inputs, targets = build_training_examples(train_seqs, codes, max_items=args.max_items)
    print(f"[tiger] {len(inputs)} training examples, seq len {inputs.shape[1]}")

    x = torch.from_numpy(inputs)
    y = torch.from_numpy(targets)
    loader = DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=args.batch_size, shuffle=True, drop_last=True,
    )

    model = SemanticIDRecommender(
        n_items=n_items, codebook_size=256, n_levels=n_levels,
        dim=args.dim, n_layers=args.layers, n_heads=args.heads,
        max_len=int(args.max_items * n_levels) + 4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[tiger] model: {n_params/1e6:.2f}M params")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ------------------------------------------------------------------ eval data
    full_seqs = build_user_sequences(pd.concat([train, valid, test], ignore_index=True))
    T_hist = args.max_items * n_levels + 1
    hist_ids, targets_u, is_cold, uids = [], [], [], []
    for row in test.itertuples(index=False):
        seq = full_seqs.get(int(row.user_id))
        if not seq or seq[-1] != int(row.item_id):
            continue
        hist = seq[:-1][-args.max_items:]
        codes_flat = (codes[hist] + 3).reshape(-1).tolist()
        tokens = [BOS] + codes_flat           # must match training layout
        pad = T_hist - len(tokens)
        hist_ids.append([0] * pad + tokens)
        uids.append(int(row.user_id))
        targets_u.append(int(row.item_id))
        is_cold.append(int(row.item_id) in cold_items)
    hist_arr = np.asarray(hist_ids, dtype=np.int64)
    print(f"[tiger] eval users: {len(hist_arr)} (history width {hist_arr.shape[1]})")

    codes_t = torch.from_numpy(codes).to(device)
    hist_t = None

    def score_fn(hist_batch: torch.Tensor) -> np.ndarray:
        hist_batch = hist_batch.to(device, dtype=torch.long)
        return model.logprob_item_codes(
            hist_batch, codes_t,
            user_chunk=max(1, args.batch_size // 16),
            item_chunk=max(64, n_items // 8),
        )

    # quick sanity probe before the loop
    with torch.no_grad():
        probe = score_fn(torch.from_numpy(hist_arr[:4]))
    print(f"[tiger] sanity probe: scores shape {probe.shape}, "
          f"finite={np.isfinite(probe).all()}")

    best, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = model.loss(xb, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            n += 1
        sched.step()

        # validation via full-ranking evaluation
        hist_t = torch.from_numpy(hist_arr).to(device)
        val_scores = []
        B = 256
        for i in range(0, len(hist_arr), B):
            chunk = torch.from_numpy(hist_arr[i:i + B]).to(device)
            val_scores.append(score_fn(chunk))
        val_scores = np.concatenate(val_scores, axis=0)

        from recsys.evaluate import _ranks_from_scores
        from recsys.metrics import evaluate_ranks

        ranks = _ranks_from_scores(val_scores, np.asarray(targets_u), hist_arr)
        val_metrics = evaluate_ranks(ranks, ks)
        print(f"[epoch {epoch:02d}] loss={total / max(n, 1):.4f} "
              f"ndcg@10={val_metrics['ndcg@10']:.4f} recall@10={val_metrics['recall@10']:.4f}")

        if val_metrics["ndcg@10"] > best:
            best, bad = val_metrics["ndcg@10"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[tiger] early stop at epoch {epoch} (best ndcg@10={best:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # ------------------------------------------------------------------ test
    from recsys.evaluate import _ranks_from_scores
    from recsys.metrics import evaluate_ranks

    B = 256
    final_scores = []
    for i in range(0, len(hist_arr), B):
        chunk = torch.from_numpy(hist_arr[i:i + B]).to(device)
        final_scores.append(score_fn(chunk))
    final_scores = np.concatenate(final_scores, axis=0)

    ranks = _ranks_from_scores(final_scores, np.asarray(targets_u), hist_arr)
    metrics = evaluate_ranks(ranks, ks)
    is_cold_arr = np.asarray(is_cold, dtype=bool)
    for name, mask in (("cold", is_cold_arr), ("warm", ~is_cold_arr)):
        if mask.sum():
            for k, v in evaluate_ranks(ranks[mask], ks).items():
                metrics[f"{name}/{k}"] = v

    elapsed = time.time() - t0
    print(f"\n=== generative / {args.text_col} / {args.dataset} / seed={args.seed} "
          f"({elapsed:.0f}s) ===")
    print(format_metrics(metrics))

    out_dir = Path(ROOT) / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tiger_{args.text_col}_{args.dataset}_seed{args.seed}.json"
    out_path.write_text(json.dumps({
        "model": "generative_semantic_ids",
        "text_col": args.text_col,
        "dataset": args.dataset,
        "seed": args.seed,
        "elapsed_sec": round(elapsed, 1),
        "n_params": n_params,
        "args": vars(args),
        "metrics": metrics,
    }, indent=2), encoding="utf-8")
    print(f"[tiger] saved -> {out_path}")


if __name__ == "__main__":
    main()