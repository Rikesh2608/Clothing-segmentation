"""
Flask REST API entrypoint.

    python backend/app.py

Loads SegFormer-B2 / DINOv2 / FAISS exactly once at startup (see
backend/services/model_service.py), then serves:

    GET  /api/health
    POST /api/segment
    POST /api/retrieve
    POST /api/search
    POST /api/analyze
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask
from flask_cors import CORS

from backend.config import backend_config
from backend.services.model_service import model_service
from backend.utils.errors import register_error_handlers
from backend.routes.health import health_bp
from backend.routes.segment import segment_bp
from backend.routes.retrieve import retrieve_bp
from backend.routes.search import search_bp
from backend.routes.analyze import analyze_bp
from backend.routes.taxonomy import taxonomy_bp
from src.utils.logging import get_logger

logger = get_logger(__name__)


def create_app() -> Flask:
    app = Flask(__name__, static_folder=str(backend_config.static_dir), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = backend_config.max_content_length
    CORS(app)

    register_error_handlers(app)

    for bp in (health_bp, segment_bp, retrieve_bp, search_bp, analyze_bp, taxonomy_bp):
        app.register_blueprint(bp)

    logger.info("Loading models (SegFormer-B2, DINOv2, FAISS) — this happens once at startup ...")
    model_service.initialize(backend_config)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=backend_config.host, port=backend_config.port, debug=backend_config.debug)
