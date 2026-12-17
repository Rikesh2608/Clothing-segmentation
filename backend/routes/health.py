"""GET /api/health"""
from __future__ import annotations

from flask import Blueprint, jsonify

from backend.services.model_service import model_service

health_bp = Blueprint("health", __name__)


@health_bp.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if model_service.ready else "loading",
        "device": str(model_service.device) if model_service.device else None,
        "segformer_loaded": model_service.segformer is not None,
        "dinov2_loaded": model_service.dinov2 is not None,
        "faiss_loaded": model_service.retriever is not None,
        "catalog_size": model_service.retriever.index.ntotal if model_service.retriever else 0,
        "num_classes": model_service.label_map.num_classes if model_service.label_map else None,
    })
