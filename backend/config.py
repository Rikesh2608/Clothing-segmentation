"""Flask backend configuration.

Loads the shared project `config.yaml` (dataset/model/retrieval settings)
and layers on backend-specific settings (upload dir, static serving dir,
host/port, checkpoint paths). Keeping one config.yaml as the source of
truth for model/retrieval settings avoids the segmentation pipeline and
the API drifting out of sync.
"""
from __future__ import annotations

import os
from pathlib import Path

from src.utils.config import load_config

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent


class BackendConfig:
    def __init__(self):
        self.project_cfg = load_config(
            PROJECT_ROOT / "config.yaml",
            dataset_root_override=os.environ.get("DATASET_ROOT"),
        )

        self.host = os.environ.get("FLASK_HOST", "0.0.0.0")
        self.port = int(os.environ.get("FLASK_PORT", "5000"))
        self.debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

        self.segmentation_checkpoint = Path(
            os.environ.get("SEGMENTATION_CHECKPOINT", PROJECT_ROOT / "checkpoints" / "best_model")
        )
        self.embeddings_dir = Path(
            os.environ.get("EMBEDDINGS_DIR", PROJECT_ROOT / "embeddings")
        )
        self.faiss_index_path = self.embeddings_dir / "faiss.index"

        self.static_dir = BACKEND_DIR / "static"
        self.generated_dir = self.static_dir / "generated"
        self.generated_dir.mkdir(parents=True, exist_ok=True)

        # Source directory of catalog crops produced by
        # scripts/build_faiss_index.py (outside backend/static/); exposed
        # for serving via a symlink created in ModelService.initialize().
        self.catalog_crops_dir = Path(
            os.environ.get("CATALOG_CROPS_DIR", PROJECT_ROOT / "outputs" / "clothing_crops")
        )
        self.catalog_static_dir = self.static_dir / "catalog"

        # 16 MB upload limit -- enough for a single high-res product photo,
        # small enough to protect the server from oversized uploads.
        self.max_content_length = 16 * 1024 * 1024

        self.allowed_extensions = {"jpg", "jpeg", "png"}


backend_config = BackendConfig()
