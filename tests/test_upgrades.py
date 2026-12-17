"""Unit tests for non-retraining upgrades:
1. Inverted category indexing
2. Dominant color extraction
3. Spatial hierarchy and parent-child association
4. Analysis result caching
5. Outfit styling recommender
"""
import numpy as np

from backend.utils.color_extractor import extract_dominant_colors
from backend.utils.hierarchy import associate_garment_hierarchy
from backend.services.cache_service import AnalysisCache
from backend.services.recommendation_service import OutfitRecommender


def test_dominant_color_extraction():
    # Synthetic navy-blue patch with white stripes
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (30, 58, 138)  # Navy Blue
    img[40:60, :] = (245, 245, 245)  # White band

    colors = extract_dominant_colors(img, num_colors=2)
    assert len(colors) >= 1
    assert any("Blue" in c["name"] or "Navy" in c["name"] for c in colors)
    assert sum(c["percent"] for c in colors) > 70


def test_spatial_hierarchy_association():
    items = [
        {
            "crop_id": "req/crop_000.png",
            "class_name": "jacket",
            "bbox": (100, 100, 400, 400),
            "confidence": 0.95,
        },
        {
            "crop_id": "req/crop_001.png",
            "class_name": "lapel",
            "bbox": (150, 120, 250, 280),  # fully inside jacket
            "confidence": 0.92,
        },
        {
            "crop_id": "req/crop_002.png",
            "class_name": "pants",
            "bbox": (120, 410, 380, 500),  # below jacket
            "confidence": 0.97,
        },
    ]

    linked = associate_garment_hierarchy(items)
    jacket = next(i for i in linked if i["class_name"] == "jacket")
    lapel = next(i for i in linked if i["class_name"] == "lapel")
    pants = next(i for i in linked if i["class_name"] == "pants")

    # Lapel should be child of jacket
    assert lapel["parent_crop_id"] == jacket["crop_id"]
    assert any(sub["class_name"] == "lapel" for sub in jacket["sub_parts"])

    # Pants should not be child of jacket
    assert pants["parent_crop_id"] is None


def test_analysis_cache():
    cache = AnalysisCache(max_size=3)
    data = {"status": "ok", "items": [1, 2, 3]}

    h1 = cache.compute_hash(b"test_image_1")
    h2 = cache.compute_hash(b"test_image_2")

    cache.put(h1, data)
    assert cache.get(h1) == data
    assert cache.get(h2) is None


def test_outfit_recommender():
    meta = [
        {"image_path": "img1.jpg", "class_name": "jacket"},
        {"image_path": "img1.jpg", "class_name": "pants"},
        {"image_path": "img1.jpg", "class_name": "shoe"},
        {"image_path": "img2.jpg", "class_name": "jacket"},
        {"image_path": "img2.jpg", "class_name": "pants"},
    ]
    rec = OutfitRecommender(meta)
    comps = rec.get_complementary_categories("jacket", top_n=2)
    assert "pants" in comps
