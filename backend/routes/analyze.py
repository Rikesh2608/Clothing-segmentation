"""POST /api/analyze

The full pipeline in one call: upload -> segmentation -> clothing
extraction -> dominant color analysis -> DINOv2 embedding -> FAISS retrieval
-> 'Complete the Look' styling -> parent-child hierarchy association.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.config import backend_config
from backend.services.model_service import model_service
from backend.services.cache_service import analysis_cache
from backend.models.schemas import clothing_crop_to_dict, retrieval_result_to_dict
from backend.utils.color_extractor import extract_dominant_colors
from backend.utils.hierarchy import associate_garment_hierarchy
from backend.utils.taxonomy_mapping import map_raw_to_consolidated, compute_consolidated_confidence
from backend.utils.file_utils import (
    validate_and_read_image, new_request_dir, save_rgb_image,
    to_static_url, catalog_crop_url,
)
from src.utils.visualization import mask_to_rgb, overlay_mask, _color_palette

analyze_bp = Blueprint("analyze", __name__)


@analyze_bp.route("/api/analyze", methods=["POST"])
def analyze():
    file_storage = request.files.get("image")
    file_bytes = b""
    if file_storage:
        file_bytes = file_storage.read()
        file_storage.seek(0)

    top_k = int(request.form.get("top_k", backend_config.project_cfg.raw["retrieval"]["top_k"]))
    max_items = int(request.form.get("max_items", 8))

    # Check deterministic cache
    if file_bytes:
        image_hash = analysis_cache.compute_hash(file_bytes)
        cached_result = analysis_cache.get(image_hash)
        if cached_result:
            return jsonify(cached_result)

    image_rgb = validate_and_read_image(
        file_storage, backend_config.allowed_extensions
    )

    resized_rgb, pred_mask, probs = model_service.segment(image_rgb)
    crops = model_service.extract_crops(resized_rgb, pred_mask, probs)

    request_id, request_dir = new_request_dir(backend_config.generated_dir)

    palette = _color_palette(model_service.label_map.num_classes)
    mask_rgb = mask_to_rgb(pred_mask, palette)
    overlay = overlay_mask(resized_rgb, mask_rgb)
    save_rgb_image(resized_rgb, request_dir / "input.jpg")
    save_rgb_image(mask_rgb, request_dir / "mask.png")
    save_rgb_image(overlay, request_dir / "overlay.png")

    catalog_url_fn = lambda p: catalog_crop_url(p, backend_config.catalog_crops_dir)
    catalog_available = model_service.retriever is not None

    items = []
    for i, crop in enumerate(crops[:max_items]):
        crop_filename = f"crop_{i:03d}.png"
        crop_path = request_dir / crop_filename
        save_rgb_image(crop.image_crop, crop_path)

        # 1. Dominant color extraction
        colors = extract_dominant_colors(crop.image_crop, crop.mask_crop, num_colors=3)

        # 2. Virtual consolidated taxonomy mapping & aggregated confidence
        cons_cat = map_raw_to_consolidated(crop.class_name)
        cons_conf = compute_consolidated_confidence(
            crop.mask_crop, crop.bbox, probs, model_service.label_map.class_names, cons_cat
        )

        item = {
            "crop_id": f"{request_id}/{crop_filename}",
            **clothing_crop_to_dict(crop, to_static_url(crop_path, backend_config.static_dir)),
            "consolidated_category": cons_cat,
            "consolidated_confidence": cons_conf,
            "colors": colors,
            "similar_items": [],
            "complete_the_look": [],
        }

        if catalog_available:
            embedding = model_service.embed_crop(crop.image_crop)
            # Retrieve within the consolidated category to find best matches across member classes
            results = model_service.search(embedding, top_k=top_k, category=cons_cat)
            item["similar_items"] = [retrieval_result_to_dict(r, catalog_url_fn) for r in results]

            # 3. 'Complete the Look' cross-category styling
            if model_service.recommender:
                comp_cats = model_service.recommender.get_complementary_categories(crop.class_name, top_n=2)
                for comp_cat in comp_cats:
                    comp_results = model_service.search(embedding, top_k=3, category=comp_cat)
                    if comp_results:
                        item["complete_the_look"].append({
                            "category": comp_cat,
                            "items": [retrieval_result_to_dict(r, catalog_url_fn) for r in comp_results],
                        })

        items.append(item)

    # 3. Structural parent-child hierarchy association
    items = associate_garment_hierarchy(items)

    response_payload = {
        "request_id": request_id,
        "input": to_static_url(request_dir / "input.jpg", backend_config.static_dir),
        "mask": to_static_url(request_dir / "mask.png", backend_config.static_dir),
        "overlay": to_static_url(request_dir / "overlay.png", backend_config.static_dir),
        "detected_clothing": items,
        "retrieval_available": catalog_available,
    }

    if file_bytes:
        analysis_cache.put(image_hash, response_payload)

    return jsonify(response_payload)
