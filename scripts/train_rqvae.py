"""Train RQ-VAE to produce Semantic IDs from item embeddings.

Usage:
    # content-only (baseline semantic IDs)
    python scripts/train_rqvae.py --dataset ml-1m --text-col text

    # LLM-enriched (our method) — run scripts/enrich_items.py first
    python scripts/train_rqvae.py --dataset ml-1m --text-col text_enriched

Outputs:
    artifacts/rqvae/<text-col>_<dataset>/model.pt, semantic_ids.npy, codes.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from recsys.embed import embed_items
from recsys.models import RQVAE, RecursiveKMeansQuantizer
from recsys.seed import get_device, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--text-col", default="text",
                    choices=["text", "text_enriched"],
                    help="text = content-only baseline; text_enriched = our method")
    ap.add_argument("--quantizer", default="kmeans", choices=["kmeans", "vqvae"],
                    help="kmeans = deterministic residual k-means (default, robust); "
                         "vqvae = learned RQ-VAE (ablation)")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--n-init", type=int, default=4, help="k-means restarts (kmeans quantizer)")
    ap.add_argument("--codebook", type=int, default=256)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device()

    items_path = Path(ROOT) / "data" / "processed" / args.dataset / "items.csv"
    if not items_path.exists():
        sys.exit(f"[rqvae] missing {items_path} — run scripts/prepare_data.py first")
    items = pd.read_csv(items_path)

    if args.text_col == "text_enriched" and "text_enriched" not in items.columns:
        sys.exit("[rqvae] items.csv has no 'text_enriched' — run scripts/enrich_items.py first")

    # cache embeddings per (model, text_col)
    cache = Path(ROOT) / "artifacts" / "embeddings" / f"{args.dataset}_{args.text_col}_{args.embed_model}.npy"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        emb = np.load(cache).astype(np.float32)
        print(f"[rqvae] loaded cached embeddings {emb.shape}")
    else:
        emb, _ = embed_items(items, text_col=args.text_col, model_name=args.embed_model)
        np.save(cache, emb)
        print(f"[rqvae] computed embeddings {emb.shape} -> {cache}")

    # --------------------------------------------------- quantize -> Semantic IDs
    code_usage: dict[str, int] = {}
    residual_ratio: float | None = None
    if args.quantizer == "kmeans":
        km = RecursiveKMeansQuantizer(
            codebook_size=args.codebook, n_levels=args.levels,
            n_init=args.n_init, seed=args.seed,
        ).fit(emb)
        codes = km.encode(emb).astype(np.int32)
        # compression quality: how much of each embedding the codes explain
        recon = sum(km.centroids[l][codes[:, l]] for l in range(args.levels))
        residual_ratio = float(np.linalg.norm(emb - recon) / max(np.linalg.norm(emb), 1e-9))
        code_usage = {f"level{l}": int(len(np.unique(codes[:, l]))) for l in range(codes.shape[1])}
        print(f"[kmeans] code usage (of {args.codebook}): {code_usage} | "
              f"residual norm ratio {residual_ratio:.4f} (1.0 = no info)")
        final_loss = None
    else:
        # learned RQ-VAE (ablation path) — EMA codebook + dead-code revival
        model = RQVAE(
            in_dim=emb.shape[1], latent_dim=args.latent,
            codebook_size=args.codebook, n_levels=args.levels,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        x = torch.from_numpy(emb)
        loader = DataLoader(TensorDataset(x), batch_size=args.batch_size, shuffle=True)
        with torch.no_grad():
            model.quantizer.init_from_data(model.encoder(x[:args.batch_size].to(device)))
        print("[rqvae] codebooks initialised from data")

        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, n = 0.0, 0
            for (xb,) in loader:
                xb = xb.to(device)
                out = model(xb)
                opt.zero_grad()
                out["loss"].backward()
                opt.step()
                total += out["loss"].item()
                n += 1
            avg = total / max(n, 1)
            history.append(avg)
            with torch.no_grad():
                model.quantizer.revive_dead_codes(model.encoder(x[:args.batch_size].to(device)))
            if epoch % 10 == 0 or epoch == 1:
                print(f"[rqvae epoch {epoch:03d}] loss={avg:.4f} "
                      f"(recon={out['recon_loss'].item():.4f} vq={out['vq_loss'].item():.4f})")

        model.eval()
        with torch.no_grad():
            codes = model.encode(torch.from_numpy(emb).to(device)).cpu().numpy().astype(np.int32)
        code_usage = {f"level{l}": int(len(np.unique(codes[:, l]))) for l in range(codes.shape[1])}
        final_loss = history[-1] if history else None
        print(f"[rqvae] code usage (of {args.codebook}): {code_usage}")

    out_dir = Path(ROOT) / "artifacts" / "rqvae" / f"{args.text_col}_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "semantic_ids.npy", codes)
    if args.quantizer == "vqvae":
        torch.save(model.state_dict(), out_dir / "model.pt")  # noqa: F821

    code_df = items[["item_id", "title"]].copy()
    for l in range(codes.shape[1]):
        code_df[f"code_{l}"] = codes[:, l]
    code_df.to_csv(out_dir / "codes.csv", index=False)

    (out_dir / "meta.json").write_text(json.dumps({
        "dataset": args.dataset,
        "text_col": args.text_col,
        "embed_model": args.embed_model,
        "quantizer": args.quantizer,
        "codebook": args.codebook,
        "levels": args.levels,
        "latent": args.latent,
        "seed": args.seed,
        "code_usage": code_usage,
        "residual_norm_ratio": residual_ratio,
        "final_loss": final_loss,
    }, indent=2), encoding="utf-8")
    print(f"[{args.quantizer}] saved -> {out_dir}")


if __name__ == "__main__":
    main()
