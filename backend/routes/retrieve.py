"""POST /api/retrieve

JSON body:
    {
        "crop_id": "<request_id>/crop_000.png",   // from a prior /api/segment response
        "top_k": 5,                                // optional, default from config.yaml
        "category": "shirt, blouse"                // optional — class-aware filtering
    }

Embeds the referenced crop with DINOv2 and returns ranked similar
clothing from the FAISS catalog.
"""
from __future__ import annotations

import cv2
from flask import Blueprint, jsonify, request

from backend.config import backend_config
from backend.services.model_service import model_service
from backend.models.schemas import retrieval_result_to_dict
from backend.utils.file_utils import catalog_crop_url
from backend.utils.taxonomy_mapping import map_raw_to_consolidated

retrieve_bp = Blueprint("retrieve", __name__)


@retrieve_bp.route("/api/retrieve", methods=["POST"])
def retrieve():
    body = request.get_json(silent=True) or {}
    crop_id = body.get("crop_id")
    if not crop_id:
        return jsonify({"error": "bad_request",
                         "message": "'crop_id' is required (from a prior /api/segment call)."}), 400

    top_k = int(body.get("top_k", backend_config.project_cfg.raw["retrieval"]["top_k"]))
    category = body.get("category")
    if category is not None and not backend_config.project_cfg.raw["retrieval"]["category_filter"]:
        category = None  # category filtering disabled server-side

    crop_path = backend_config.generated_dir / crop_id
    if not crop_path.exists():
        return jsonify({"error": "not_found",
                         "message": f"No crop found for crop_id='{crop_id}'."}), 404

    image_bgr = cv2.imread(str(crop_path))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    embedding = model_service.embed_crop(image_rgb)
    results = model_service.search(embedding, top_k=top_k, category=category)

    catalog_url_fn = lambda p: catalog_crop_url(p, backend_config.catalog_crops_dir)

    return jsonify({
        "crop_id": crop_id,
        "category_filter": category,
        "consolidated_filter": map_raw_to_consolidated(category) if category else None,
        "top_k": top_k,
        "results": [retrieval_result_to_dict(r, catalog_url_fn) for r in results],
    })
