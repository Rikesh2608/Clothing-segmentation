"""GET /api/taxonomy

Returns the complete hierarchical ontology of the system:
- 17 consolidated macro categories
- 46 raw iMaterialist FGVC7 classes
- Mapping table and reduction metrics
- Real-time catalog item distribution across all 273,416 items
"""
from __future__ import annotations

from flask import Blueprint, jsonify

from backend.services.model_service import model_service
from backend.utils.taxonomy_mapping import get_taxonomy_overview, CONSOLIDATED_TAXONOMY

taxonomy_bp = Blueprint("taxonomy", __name__)


@taxonomy_bp.route("/api/taxonomy", methods=["GET"])
def get_taxonomy():
    catalog_counts = None
    if model_service.retriever and hasattr(model_service.retriever, "category_to_ids"):
        catalog_counts = {
            cat: len(ids) for cat, ids in model_service.retriever.category_to_ids.items()
        }

    overview = get_taxonomy_overview(catalog_counts=catalog_counts)
    return jsonify({
        "status": "success",
        "taxonomy": overview,
    })

