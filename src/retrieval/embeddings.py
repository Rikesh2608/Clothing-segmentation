"""
Embedding database construction.

Given a catalog directory of clothing crop images (produced by running
src/segmentation/inference.py over a set of catalog images, or by any
process that writes crops + a manifest), this module extracts DINOv2
embeddings in batches and persists:

    embeddings/embeddings.npy   # (N, embed_dim) float32, L2-normalized
    embeddings/metadata.json    # list of {id, image_path, class_name, class_id, crop_path}
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.retrieval.dinov2 import DINOv2FeatureExtractor


def build_embedding_database(
    crop_records: list[dict],
    feature_extractor: DINOv2FeatureExtractor,
    output_dir: str | Path,
    batch_size: int = 32,
) -> None:
    """
    Args:
        crop_records: list of dicts, each with at least:
            {"crop_path": str, "image_path": str, "class_name": str, "class_id": int}
            (as produced by src/segmentation/inference.py's results.json
            "detected_clothing" entries, one per source image, concatenated
            across a whole catalog).
        feature_extractor: a loaded DINOv2FeatureExtractor.
        output_dir: directory to write embeddings.npy / metadata.json into.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not crop_records:
        raise ValueError("crop_records is empty — nothing to embed.")

    images_rgb = []
    valid_records = []
    for record in crop_records:
        crop_path = Path(record["crop_path"])
        img_bgr = cv2.imread(str(crop_path))
        if img_bgr is None:
            continue  # skip unreadable/corrupt crop rather than crash the whole build
        images_rgb.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        valid_records.append(record)

    if len(valid_records) < len(crop_records):
        print(f"Warning: skipped {len(crop_records) - len(valid_records)} "
              "unreadable crop(s) while building the embedding database.")

    embeddings = feature_extractor.extract(images_rgb, batch_size=batch_size)

    metadata = []
    for record in valid_records:
        metadata.append(
            {
                "id": record.get("id") or str(uuid.uuid4()),
                "image_path": record.get("image_path", ""),
                "class_name": record["class_name"],
                "class_id": record["class_id"],
                "crop_path": record["crop_path"],
            }
        )

    np.save(output_dir / "embeddings.npy", embeddings)
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def load_embedding_database(input_dir: str | Path) -> tuple[np.ndarray, list[dict]]:
    input_dir = Path(input_dir)
    embeddings_path = input_dir / "embeddings.npy"
    metadata_path = input_dir / "metadata.json"

    if not embeddings_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Embedding database not found under {input_dir}. "
            "Run scripts/build_faiss_index.py first."
        )

    embeddings = np.load(embeddings_path)
    with open(metadata_path) as f:
        metadata = json.load(f)

    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"embeddings.npy has {embeddings.shape[0]} rows but metadata.json "
            f"has {len(metadata)} entries — the database is corrupt/out of sync."
        )
    return embeddings, metadata
