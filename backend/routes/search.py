"""POST /api/search

Multipart form-data:
    image: an image file that is ALREADY a single garment (e.g. a product
           photo), not a full person photo. Use /api/segment + /api/retrieve
           (or /api/analyze) instead when the upload contains a person
           wearing multiple garments.
    top_k: optional form field, default from config.yaml
    category: optional form field — class-aware filtering
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.config import backend_config
from backend.services.model_service import model_service
from backend.models.schemas import retrieval_result_to_dict
from backend.utils.file_utils import validate_and_read_image, catalog_crop_url
from backend.utils.color_extractor import extract_dominant_colors
from backend.utils.taxonomy_mapping import map_raw_to_consolidated

search_bp = Blueprint("search", __name__)


@search_bp.route("/api/search", methods=["POST"])
def search():
    image_rgb = validate_and_read_image(
        request.files.get("image"), backend_config.allowed_extensions
    )

    top_k = int(request.form.get("top_k", backend_config.project_cfg.raw["retrieval"]["top_k"]))
    category = request.form.get("category") or None
    if category is not None and not backend_config.project_cfg.raw["retrieval"]["category_filter"]:
        category = None

    embedding = model_service.embed_crop(image_rgb)
    results = model_service.search(embedding, top_k=top_k, category=category)

    catalog_url_fn = lambda p: catalog_crop_url(p, backend_config.catalog_crops_dir)
    colors = extract_dominant_colors(image_rgb)

    return jsonify({
        "category_filter": category,
        "consolidated_filter": map_raw_to_consolidated(category) if category else None,
        "top_k": top_k,
        "colors": colors,
        "results": [retrieval_result_to_dict(r, catalog_url_fn) for r in results],
    })
