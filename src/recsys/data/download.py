"""Dataset download + loading (MovieLens 1M / 100K, and a generic CSV interface).

All loaders return a canonical schema:
    interactions: DataFrame[user_id, item_id, timestamp]   (timestamp = int, sortable)
    items:        DataFrame[item_id, title, genres, text]  (`text` may be empty)

Raw files land in <root>/raw/, processed artifacts in <root>/processed/.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    print(f"[data] downloading {url} -> {dest}")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _read_zip(zip_path: Path, member: str, **kwargs) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as fh:
        return pd.read_csv(io.BytesIO(fh.read()), **kwargs)


def load_movielens_1m(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MovieLens 1M: ratings.dat, movies.dat (latin-1 encoded)."""
    root = Path(root)
    zpath = _download(ML1M_URL, root / "raw" / "ml-1m.zip")

    ratings = _read_zip(
        zpath, "ml-1m/ratings.dat", sep="::",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python", encoding="latin-1",
    )
    movies = _read_zip(
        zpath, "ml-1m/movies.dat", sep="::",
        names=["item_id", "title", "genres"],
        engine="python", encoding="latin-1",
    )
    return ratings, movies


def load_movielens_100k(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MovieLens 100K: u.data (tsv) + u.item (pipe-separated, latin-1)."""
    root = Path(root)
    zpath = _download(ML100K_URL, root / "raw" / "ml-100k.zip")

    ratings = _read_zip(
        zpath, "ml-100k/u.data", sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    item_cols = [
        "item_id", "title", "release_date", "video_release_date", "imdb_url",
    ] + [f"genre_{i}" for i in range(19)]
    movies = _read_zip(
        zpath, "ml-100k/u.item", sep="|", header=None, names=item_cols,
        encoding="latin-1",
    )
    genre_cols = [c for c in movies.columns if c.startswith("genre_")]
    movies["genres"] = movies[genre_cols].apply(
        lambda row: "|".join(c.replace("genre_", "") for c, v in row.items() if v), axis=1
    )
    movies = movies[["item_id", "title", "genres"]]
    return ratings, movies


def build_item_text(movies: pd.DataFrame) -> pd.DataFrame:
    """Canonical `text` column: title + genres (cheap content-only description).

    This is the BASELINE input for semantic IDs. The LLM-enriched version
    (features/enrich.py) replaces it for our method.
    """
    movies = movies.copy()
    movies["title"] = movies["title"].fillna("").astype(str)
    movies["genres"] = movies["genres"].fillna("").astype(str).str.replace("|", ", ", regex=False)
    movies["text"] = (movies["title"] + " . Genres: " + movies["genres"]).str.strip()
    return movies


def load_dataset(name: str, root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch by dataset name. name in {ml-1m, ml-100k}."""
    name = name.lower()
    if name in {"ml-1m", "movielens-1m", "ml1m"}:
        ratings, movies = load_movielens_1m(root)
    elif name in {"ml-100k", "movielens-100k", "ml100k"}:
        ratings, movies = load_movielens_100k(root)
    else:
        raise ValueError(f"Unknown dataset: {name!r} (supported: ml-1m, ml-100k)")
    movies = build_item_text(movies)
    return ratings, movies


def remap_ids(
    interactions: pd.DataFrame, items: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Map raw ids -> contiguous [0, N) ids. Returns (interactions, items, user2idx, item2idx)."""
    users = sorted(interactions["user_id"].unique())
    listed = sorted(set(items["item_id"]) | set(interactions["item_id"].unique()))
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {it: i for i, it in enumerate(listed)}

    inter = interactions.copy()
    inter["user_id"] = inter["user_id"].map(user2idx)
    inter["item_id"] = inter["item_id"].map(item2idx)
    inter = inter.dropna(subset=["user_id", "item_id"]).astype({"user_id": int, "item_id": int})

    its = items.copy()
    its["item_id"] = its["item_id"].map(item2idx)
    its = its.dropna(subset=["item_id"]).astype({"item_id": int})
    return inter, its, user2idx, item2idx
