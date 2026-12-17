"""
Top-K visual similarity search over the FAISS embedding database, with
optional class-aware (category) filtering: a shirt query should prefer
searching within `shirt`-class crops rather than shoes/bags/pants.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import faiss
import numpy as np


@dataclass
class RetrievalResult:
    rank: int
    category: str
    similarity: float
    image_path: str
    crop_path: str
    metadata_id: str
    consolidated_category: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class ClothingRetriever:
    def __init__(self, index: faiss.Index, metadata: list[dict]):
        from collections import defaultdict
        try:
            from backend.utils.taxonomy_mapping import map_raw_to_consolidated
        except ImportError:
            try:
                import sys
                from pathlib import Path
                sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
                from backend.utils.taxonomy_mapping import map_raw_to_consolidated
            except Exception:
                map_raw_to_consolidated = lambda x: x

        self.index = index
        self.metadata = metadata
        self.map_raw_to_consolidated = map_raw_to_consolidated
        if index.ntotal != len(metadata):
            raise ValueError(
                f"FAISS index has {index.ntotal} vectors but metadata has "
                f"{len(metadata)} entries — index and metadata are out of sync."
            )

        # Inverted category index: pre-map class_name -> int64 candidate indices.
        # This replaces the O(N) 273k linear scan on every search with an O(1) lookup.
        cat_map = defaultdict(list)
        cons_map = defaultdict(list)
        for i, m in enumerate(self.metadata):
            c_name = m["class_name"]
            cat_map[c_name].append(i)
            c_cons = map_raw_to_consolidated(c_name)
            cons_map[c_cons].append(i)

        self.category_to_ids: dict[str, np.ndarray] = {
            cat: np.array(ids, dtype=np.int64) for cat, ids in cat_map.items()
        }
        self.consolidated_to_ids: dict[str, np.ndarray] = {
            cat: np.array(ids, dtype=np.int64) for cat, ids in cons_map.items()
        }

        # Pre-instantiate FAISS IDSelectorArray for each category
        self.category_selectors: dict[str, faiss.IDSelectorArray] = {}
        for cat, ids_arr in self.category_to_ids.items():
            try:
                self.category_selectors[cat] = faiss.IDSelectorArray(ids_arr)
            except Exception:
                pass

        self.consolidated_selectors: dict[str, faiss.IDSelectorArray] = {}
        for cat, ids_arr in self.consolidated_to_ids.items():
            try:
                self.consolidated_selectors[cat] = faiss.IDSelectorArray(ids_arr)
            except Exception:
                pass

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        category: Optional[str] = None,
    ) -> list[RetrievalResult]:
        """
        Args:
            query_embedding: (embed_dim,) or (1, embed_dim) L2-normalized
                query vector (e.g. from DINOv2FeatureExtractor.extract()).
            top_k: number of results to return.
            category: if given, restrict the search to crops whose
                class_name or consolidated_category equals this value
                (class-aware retrieval). If None, search the full catalog.
        """
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)

        if category is not None:
            # Check consolidated taxonomy first, then raw fine-grained class
            if category in self.consolidated_to_ids:
                candidate_ids = self.consolidated_to_ids[category]
                selector = self.consolidated_selectors.get(category)
            elif category in self.category_to_ids:
                candidate_ids = self.category_to_ids[category]
                selector = self.category_selectors.get(category)
            else:
                return []

            k = min(top_k, len(candidate_ids))

            if selector is not None:
                try:
                    params = faiss.SearchParameters(sel=selector)
                    similarities, indices = self.index.search(query, k, params=params)
                except (AttributeError, TypeError, RuntimeError):
                    similarities, indices = self._brute_force_search(query, candidate_ids, k)
            else:
                similarities, indices = self._brute_force_search(query, candidate_ids, k)
        else:
            k = min(top_k, self.index.ntotal)
            similarities, indices = self.index.search(query, k)

        results = []
        for rank, (idx, sim) in enumerate(zip(indices[0], similarities[0]), start=1):
            if idx < 0:
                continue
            meta = self.metadata[int(idx)]
            raw_cat = meta["class_name"]
            results.append(
                RetrievalResult(
                    rank=rank,
                    category=raw_cat,
                    similarity=round(float(sim), 4),
                    image_path=meta["image_path"],
                    crop_path=meta["crop_path"],
                    metadata_id=meta["id"],
                    consolidated_category=self.map_raw_to_consolidated(raw_cat),
                )
            )
        return results

    def _brute_force_search(self, query: np.ndarray, candidate_ids: list[int], k: int):
        vectors = np.vstack([self.index.reconstruct(i) for i in candidate_ids])
        sims = (vectors @ query.T).reshape(-1)  # inner product == cosine (L2-normalized)
        top_local = np.argsort(-sims)[:k]
        top_global = np.array([candidate_ids[i] for i in top_local])
        top_sims = sims[top_local]
        return top_sims.reshape(1, -1), top_global.reshape(1, -1)
