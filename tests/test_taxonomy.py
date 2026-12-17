"""Unit tests for Virtual Taxonomy Mapping and Consolidated Retrieval."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np

from backend.utils.taxonomy_mapping import (
    CONSOLIDATED_TAXONOMY,
    RAW_TO_CONSOLIDATED,
    map_raw_to_consolidated,
    get_member_classes,
    aggregate_probabilities,
    compute_consolidated_confidence,
    get_taxonomy_overview,
)
from src.retrieval.search import ClothingRetriever, RetrievalResult


def test_taxonomy_coverage():
    """Verify all 46 FGVC7 categories are accounted for with 0 overlaps and 0 omissions."""
    assert len(CONSOLIDATED_TAXONOMY) == 17
    all_members = []
    for cat_name, info in CONSOLIDATED_TAXONOMY.items():
        assert len(info["members"]) > 0
        all_members.extend(info["members"])

    assert len(all_members) == 46
    assert len(set(all_members)) == 46, "Duplicate member found across categories"

    # Test mapping
    assert map_raw_to_consolidated("shirt, blouse") == "Tops & Shirts"
    assert map_raw_to_consolidated("top, t-shirt, sweatshirt") == "Tops & Shirts"
    assert map_raw_to_consolidated("jacket") == "Jackets & Outerwear"
    assert map_raw_to_consolidated("coat") == "Jackets & Outerwear"
    assert map_raw_to_consolidated("pants") == "Pants & Trousers"
    assert map_raw_to_consolidated("shoe") == "Footwear"


def test_bi_directional_mapping():
    """Test get_member_classes returns lists for macro categories and identity for raw."""
    top_members = get_member_classes("Tops & Shirts")
    assert "shirt, blouse" in top_members
    assert "top, t-shirt, sweatshirt" in top_members

    outerwear_members = get_member_classes("Jackets & Outerwear")
    assert set(outerwear_members) == {"jacket", "vest", "coat", "cape"}

    raw_members = get_member_classes("pants")
    assert raw_members == ["pants"]


def test_probability_aggregation():
    """Test aggregate_probabilities sums member classes cleanly."""
    class_names = ["background", "shirt, blouse", "top, t-shirt, sweatshirt", "pants", "shoe"]
    probs = np.array([0.05, 0.45, 0.35, 0.10, 0.05], dtype=np.float32)

    agg = aggregate_probabilities(probs, class_names)
    assert agg["Tops & Shirts"] == 0.80  # 0.45 + 0.35
    assert agg["Pants & Trousers"] == 0.10
    assert agg["Footwear"] == 0.05


def test_consolidated_confidence_computation():
    """Test compute_consolidated_confidence over a synthetic crop mask."""
    class_names = ["background", "shirt, blouse", "top, t-shirt, sweatshirt", "pants"]
    probs = np.zeros((4, 20, 20), dtype=np.float32)
    # Inside the crop (5:15, 5:15), set shirt prob = 0.50, t-shirt prob = 0.40
    probs[1, 5:15, 5:15] = 0.50
    probs[2, 5:15, 5:15] = 0.40

    mask_crop = np.ones((10, 10), dtype=bool)
    bbox = (5, 5, 15, 15)

    cons_conf = compute_consolidated_confidence(
        mask_crop, bbox, probs, class_names, "Tops & Shirts"
    )
    assert round(cons_conf, 2) == 0.90


def test_retriever_consolidated_search():
    """Test that ClothingRetriever correctly builds consolidated inverted index and retrieves across members."""
    dim = 8
    # 3 vectors: 1 shirt, 1 t-shirt, 1 pants
    vectors = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # shirt
        [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # t-shirt
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # pants
    ], dtype=np.float32)

    # Normalize vectors
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    metadata = [
        {"id": "0", "class_name": "shirt, blouse", "image_path": "a.jpg", "crop_path": "a_crop.jpg"},
        {"id": "1", "class_name": "top, t-shirt, sweatshirt", "image_path": "b.jpg", "crop_path": "b_crop.jpg"},
        {"id": "2", "class_name": "pants", "image_path": "c.jpg", "crop_path": "c_crop.jpg"},
    ]

    retriever = ClothingRetriever(index, metadata)

    assert "Tops & Shirts" in retriever.consolidated_to_ids
    assert len(retriever.consolidated_to_ids["Tops & Shirts"]) == 2  # both shirt and t-shirt
    assert "Pants & Trousers" in retriever.consolidated_to_ids
    assert len(retriever.consolidated_to_ids["Pants & Trousers"]) == 1

    query = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Search by consolidated category: should return BOTH shirt and t-shirt, excluding pants
    results = retriever.search(query, top_k=5, category="Tops & Shirts")
    assert len(results) == 2
    cats = [r.category for r in results]
    assert "shirt, blouse" in cats
    assert "top, t-shirt, sweatshirt" in cats
    assert all(r.consolidated_category == "Tops & Shirts" for r in results)

    # Search by raw category: should return ONLY shirt
    results_raw = retriever.search(query, top_k=5, category="shirt, blouse")
    assert len(results_raw) == 1
    assert results_raw[0].category == "shirt, blouse"


def test_taxonomy_overview():
    """Verify overview generates supercategories, stats, and reduction metrics."""
    overview = get_taxonomy_overview({"shirt, blouse": 100, "pants": 200})
    assert overview["total_raw_classes"] == 46
    assert overview["total_consolidated_categories"] == 17
    assert overview["reduction_percentage"] == 63.0
    assert len(overview["supercategories"]) > 0


if __name__ == "__main__":
    test_taxonomy_coverage()
    test_bi_directional_mapping()
    test_probability_aggregation()
    test_consolidated_confidence_computation()
    test_retriever_consolidated_search()
    test_taxonomy_overview()
    print("ALL TAXONOMY TESTS PASSED SUCCESSFULLY!")
