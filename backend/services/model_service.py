"""Singleton model loading service.

SegFormer-B2, DINOv2, and the FAISS index are expensive to load (weights
+ GPU memory). This module loads each exactly once, at server startup,
and hands out the same in-memory instances to every request — never
reloaded per-request.

Import `model_service` (the module-level singleton at the bottom) from
route handlers rather than instantiating ModelService yourself.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logging import get_logger  # noqa: E402
from src.dataset.labels import load_label_map, LabelMap  # noqa: E402
from src.dataset.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.segmentation.model import build_model, SegFormerB2  # noqa: E402
from src.segmentation.train import load_checkpoint  # noqa: E402
from src.segmentation.crop_extraction import extract_clothing_crops, ClothingCrop  # noqa: E402
from src.retrieval.dinov2 import build_feature_extractor, DINOv2FeatureExtractor  # noqa: E402
from src.retrieval.faiss_index import load_faiss_index  # noqa: E402
from src.retrieval.embeddings import load_embedding_database  # noqa: E402
from src.retrieval.search import ClothingRetriever  # noqa: E402
from backend.services.recommendation_service import OutfitRecommender  # noqa: E402

logger = get_logger(__name__)


class ModelService:
    """Loaded once via `initialize()` when the Flask app starts."""

    def __init__(self):
        self.ready = False
        self.device: Optional[torch.device] = None

        self.label_map: Optional[LabelMap] = None
        self.segformer: Optional[SegFormerB2] = None
        self.dinov2: Optional[DINOv2FeatureExtractor] = None
        self.retriever: Optional[ClothingRetriever] = None
        self.recommender: Optional[OutfitRecommender] = None

        self._load_error: Optional[str] = None

    def initialize(self, backend_config) -> None:
        cfg = backend_config.project_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing ModelService on device={self.device} ...")

        try:
            label_desc_path = cfg.dataset_root / cfg.raw["paths"]["label_descriptions"]
            self.label_map = load_label_map(label_desc_path)
            cfg.raw["dataset"]["num_classes"] = self.label_map.num_classes

            logger.info("Loading SegFormer-B2 checkpoint ...")
            self.segformer = build_model(cfg).to(self.device)
            load_checkpoint(backend_config.segmentation_checkpoint, self.segformer,
                             map_location=self.device)
            self.segformer.eval()

            logger.info("Loading DINOv2 feature extractor ...")
            self.dinov2 = build_feature_extractor(cfg)

            if backend_config.faiss_index_path.exists():
                logger.info("Loading FAISS index + metadata ...")
                index = load_faiss_index(backend_config.faiss_index_path)
                _, metadata = load_embedding_database(backend_config.embeddings_dir)
                self.retriever = ClothingRetriever(index, metadata)
                self.recommender = OutfitRecommender(metadata)
            else:
                logger.warning(
                    f"No FAISS index found at {backend_config.faiss_index_path} — "
                    "/api/retrieve, /api/search and the retrieval part of /api/analyze "
                    "will be unavailable until scripts/build_faiss_index.py has been run."
                )

            self.cfg = cfg
            self.ready = True

            self._link_catalog_static_dir(backend_config)
            logger.info("ModelService ready.")
        except Exception as e:
            self._load_error = str(e)
            logger.error(f"ModelService failed to initialize: {e}")
            raise

    @staticmethod
    def _link_catalog_static_dir(backend_config) -> None:
        """Expose outputs/clothing_crops/ at backend/static/catalog/.

        On Windows, use a directory junction instead of a symlink because
        directory symlinks may require Administrator/Developer privileges.
        """

        target = backend_config.catalog_static_dir
        source = backend_config.catalog_crops_dir

        if target.exists() or target.is_symlink():
            return

        if not source.exists():
            logger.warning(
                f"Catalog crops dir {source} does not exist yet — "
                "run scripts/build_faiss_index.py before serving retrieval crops."
            )
            return

        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Windows: directory junction does not require symlink privilege.
            import os

            if os.name == "nt":
                os.system(f'mklink /J "{target}" "{source}"')
            else:
                target.symlink_to(source, target_is_directory=True)

        except Exception as e:
            logger.error(f"Failed to expose catalog directory: {e}")
            """Expose outputs/clothing_crops/ (the FAISS catalog's source
            crops) at backend/static/catalog/ so retrieval results can be
            served as plain static URLs instead of base64."""
            target = backend_config.catalog_static_dir
            source = backend_config.catalog_crops_dir
            if target.exists() or target.is_symlink():
                return
            if not source.exists():
                logger.warning(f"Catalog crops dir {source} does not exist yet — "
                                "run scripts/build_faiss_index.py before serving retrieval crops.")
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=True)

        # -- Inference helpers used by route handlers ---------------------------

    def segment(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (resized_image_rgb, pred_mask, probs)."""
        import cv2

        size = self.cfg.image_size
        resized = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        normalized = (resized.astype(np.float32) / 255.0 - mean) / std
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.segformer(tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
            pred_mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        return resized, pred_mask, probs

    def extract_crops(self, image_rgb: np.ndarray, pred_mask: np.ndarray,
                       probs: np.ndarray) -> list[ClothingCrop]:
        retrieval_cfg = self.cfg.raw["retrieval"]
        return extract_clothing_crops(
            image_rgb, pred_mask, self.label_map.class_names,
            padding=retrieval_cfg["crop_padding"],
            min_area_px=retrieval_cfg["min_crop_area_px"],
            probs=probs,
        )

    def embed_crop(self, crop_image_rgb: np.ndarray) -> np.ndarray:
        return self.dinov2.extract([crop_image_rgb])[0]

    def search(self, embedding: np.ndarray, top_k: int, category: Optional[str] = None):
        if self.retriever is None:
            raise RuntimeError(
                "Retrieval catalog not loaded. Run scripts/build_faiss_index.py first."
            )
        return self.retriever.search(embedding, top_k=top_k, category=category)


model_service = ModelService()
