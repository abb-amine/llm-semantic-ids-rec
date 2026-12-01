"""Embedding items into the RQ-VAE input space (content-only or LLM-enriched)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast on8GB


def embed_items(
    items: pd.DataFrame,
    text_col: str = "text",
    model_name: str = MODEL_NAME,
    batch_size: int = 64,
    normalize: bool = True,
) -> tuple[np.ndarray, dict[int, int]]:
    """Embed item texts. Returns (embeddings[n_items, d], item_id -> row index)."""
    model = SentenceTransformer(model_name)
    texts = items[text_col].fillna("").astype(str).tolist()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    ).astype(np.float32)
    index = {int(i): r for r, i in enumerate(items["item_id"])}
    return emb, index


def embed_and_save(
    items: pd.DataFrame,
    out_path: str | Path,
    text_col: str = "text",
    model_name: str = MODEL_NAME,
) -> np.ndarray:
    """Compute (or load cached) embeddings and save to .npy + sidecar index."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    emb_path = out_path.with_suffix(".npy")
    if emb_path.exists():
        print(f"[embed] loading cache {emb_path}")
        return np.load(emb_path)

    emb, _ = embed_items(items, text_col=text_col, model_name=model_name)
    np.save(emb_path, emb)
    items[["item_id"]].to_csv(out_path.with_suffix(".index.csv"), index=False)
    print(f"[embed] saved {emb.shape} -> {emb_path}")
    return emb


def torchify(emb: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(emb, dtype=np.float32))
    return t.to(device) if device else t


def _tqdm_alias() -> None:  # pragma: no cover
    _ = tqdm
