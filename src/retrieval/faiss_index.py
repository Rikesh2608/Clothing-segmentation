"""FAISS index construction and persistence.

Uses `IndexFlatIP` (exact inner-product search). Since all embeddings are
L2-normalized (see src/retrieval/dinov2.py), inner product is mathematically
equivalent to cosine similarity, giving exact nearest-neighbor cosine search
without approximation — appropriate at this dataset scale.
"""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D (N, dim), got shape {embeddings.shape}")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    return index


def save_faiss_index(index: faiss.Index, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_faiss_index(path: str | Path) -> faiss.Index:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {path}. Run scripts/build_faiss_index.py first."
        )
    return faiss.read_index(str(path))
