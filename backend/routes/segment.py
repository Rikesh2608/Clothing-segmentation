"""POST /api/segment

Multipart form-data with an 'image' file. Runs SegFormer-B2 segmentation
and individual clothing-crop extraction; returns URLs to the generated
mask/overlay/crop images rather than embedding them as base64.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.config import backend_config
from backend.services.model_service import model_service
from backend.models.schemas import clothing_crop_to_dict
from backend.utils.file_utils import validate_and_read_image, new_request_dir, save_rgb_image, to_static_url
from src.utils.visualization import mask_to_rgb, overlay_mask, _color_palette

segment_bp = Blueprint("segment", __name__)


@segment_bp.route("/api/segment", methods=["POST"])
def segment():
    image_rgb = validate_and_read_image(
        request.files.get("image"), backend_config.allowed_extensions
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

    crops_response = []
    for i, crop in enumerate(crops):
        crop_filename = f"crop_{i:03d}.png"
        crop_path = request_dir / crop_filename
        save_rgb_image(crop.image_crop, crop_path)
        crops_response.append({
            "crop_id": f"{request_id}/{crop_filename}",
            **clothing_crop_to_dict(crop, to_static_url(crop_path, backend_config.static_dir)),
        })

    return jsonify({
        "request_id": request_id,
        "input": to_static_url(request_dir / "input.jpg", backend_config.static_dir),
        "mask": to_static_url(request_dir / "mask.png", backend_config.static_dir),
        "overlay": to_static_url(request_dir / "overlay.png", backend_config.static_dir),
        "detected_clothing": crops_response,
    })
