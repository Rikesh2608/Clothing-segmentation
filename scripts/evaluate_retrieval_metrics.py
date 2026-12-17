"""Quantitative evaluation of visual similarity retrieval:
Computes Recall@k, Mean Average Precision (mAP@k), and NDCG@k
across the indexed FAISS catalog without model retraining.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.faiss_index import load_faiss_index
from src.retrieval.embeddings import load_embedding_database
from src.retrieval.search import ClothingRetriever
from src.utils.logging import get_logger

logger = get_logger(__name__)


def compute_retrieval_metrics(
    retriever: ClothingRetriever,
    embeddings: np.ndarray,
    metadata: list[dict],
    sample_size: int = 500,
    k_vals: tuple[int, ...] = (1, 5, 10),
    seed: int = 42,
) -> dict[str, float]:
    """Sample queries and evaluate category-consistent ranking fidelity."""
    np.random.seed(seed)
    n = len(metadata)
    sample_indices = np.random.choice(n, size=min(sample_size, n), replace=False)

    recalls = {k: [] for k in k_vals}
    map_scores = []
    ndcg_scores = []

    for query_idx in sample_indices:
        query_meta = metadata[query_idx]
        query_cat = query_meta["class_name"]
        query_emb = embeddings[query_idx]

        # Retrieve top 10 from whole catalog (unconstrained) to measure semantic alignment
        results = retriever.search(query_emb, top_k=max(k_vals), category=None)
        # Skip rank 1 if it is the self-match
        filtered_results = [r for r in results if r.metadata_id != query_meta["id"]]
        if not filtered_results:
            continue

        retrieved_cats = [r.category for r in filtered_results]

        # 1. Recall@k (is at least one relevant item in top-k)
        for k in k_vals:
            top_k_cats = retrieved_cats[:k]
            hit = 1.0 if query_cat in top_k_cats else 0.0
            recalls[k].append(hit)

        # 2. Average Precision @ 10
        hits = 0
        sum_precisions = 0.0
        dcg = 0.0
        idcg = 0.0

        for rank, cat in enumerate(retrieved_cats[:10], start=1):
            is_relevant = 1 if cat == query_cat else 0
            if is_relevant:
                hits += 1
                sum_precisions += hits / rank
                dcg += 1.0 / np.log2(rank + 1)
            idcg += 1.0 / np.log2(rank + 1)

        ap = (sum_precisions / hits) if hits > 0 else 0.0
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        map_scores.append(ap)
        ndcg_scores.append(ndcg)

    metrics = {
        "sample_size": len(sample_indices),
        "catalog_size": n,
        "mAP@10": float(np.mean(map_scores)),
        "NDCG@10": float(np.mean(ndcg_scores)),
    }
    for k in k_vals:
        metrics[f"Recall@{k}"] = float(np.mean(recalls[k]))

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate visual similarity retrieval metrics.")
    parser.add_argument("--embeddings_dir", default="embeddings", help="Directory containing embeddings and FAISS index.")
    parser.add_argument("--samples", type=int, default=300, help="Number of query samples to evaluate.")
    args = parser.parse_args()

    emb_dir = Path(args.embeddings_dir)
    embeddings, metadata = load_embedding_database(emb_dir)
    index = load_faiss_index(emb_dir / "faiss.index")
    retriever = ClothingRetriever(index, metadata)

    logger.info(f"Evaluating retrieval metrics over {args.samples} samples...")
    metrics = compute_retrieval_metrics(retriever, embeddings, metadata, sample_size=args.samples)

    print("\n" + "=" * 50)
    print("  QUANTITATIVE VISUAL RETRIEVAL EVALUATION")
    print("=" * 50)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:15s}: {v:.4f} ({v*100:.2f}%)")
        else:
            print(f"  {k:15s}: {v}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()

