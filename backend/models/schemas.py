"""Small helpers that build the JSON response shapes used across routes,
so every endpoint returns a consistent structure for the same concepts
(a detected clothing region, a retrieval result)."""
from __future__ import annotations

from pathlib import Path

from src.segmentation.crop_extraction import ClothingCrop
from src.retrieval.search import RetrievalResult
from backend.utils.taxonomy_mapping import map_raw_to_consolidated


def clothing_crop_to_dict(crop: ClothingCrop, crop_url: str) -> dict:
    return {
        "class_id": crop.class_id,
        "class_name": crop.class_name,
        "consolidated_category": map_raw_to_consolidated(crop.class_name),
        "bbox": list(crop.bbox),
        "confidence": crop.confidence,
        "pixel_area": crop.pixel_area,
        "crop_url": crop_url,
    }


def retrieval_result_to_dict(result: RetrievalResult, catalog_url_fn) -> dict:
    cons_cat = getattr(result, "consolidated_category", "") or map_raw_to_consolidated(result.category)
    return {
        "rank": result.rank,
        "category": result.category,
        "consolidated_category": cons_cat,
        "similarity": result.similarity,
        "image": f"/static/catalog-original/{Path(result.image_path).name}",
        "crop": catalog_url_fn(result.crop_path) if catalog_url_fn else result.crop_path,
    }
