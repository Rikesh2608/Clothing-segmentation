"""File handling helpers shared by route handlers.

Generated images (masks, overlays, crops) are written under
backend/static/generated/<request_id>/ and served by Flask's static file
handling, so responses return small URLs instead of large base64 blobs.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import numpy as np
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


class InvalidUploadError(ValueError):
    pass


def validate_and_read_image(file: FileStorage, allowed_extensions: set[str]) -> np.ndarray:
    if file is None or file.filename == "":
        raise InvalidUploadError("No file provided under the 'image' form field.")

    filename = secure_filename(file.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in allowed_extensions:
        raise InvalidUploadError(
            f"Unsupported file extension '.{ext}'. Allowed: {sorted(allowed_extensions)}"
        )

    file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise InvalidUploadError("Could not decode image — the file may be corrupt.")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def new_request_dir(generated_dir: Path) -> tuple[str, Path]:
    request_id = uuid.uuid4().hex[:12]
    request_dir = generated_dir / request_id
    request_dir.mkdir(parents=True, exist_ok=True)
    return request_id, request_dir


def save_rgb_image(image_rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def to_static_url(path: Path, static_dir: Path) -> str:
    """Build a `/static/...` relative URL Flask will serve for a file
    written under backend/static/."""
    rel = path.resolve().relative_to(static_dir.resolve())
    return f"/static/{rel.as_posix()}"


def catalog_crop_url(crop_path: str | Path, catalog_source_dir: Path) -> str:
    """Build a `/static/catalog/...` URL for a FAISS-catalog crop that
    lives under outputs/clothing_crops/ (outside backend/static/), via the
    `backend/static/catalog` symlink created at startup — see
    backend/services/model_service.py:initialize()."""
    crop_path = Path(crop_path).resolve()
    try:
        rel = crop_path.relative_to(catalog_source_dir.resolve())
    except ValueError:
        return str(crop_path)  # not under the known catalog dir — return as-is
    return f"/static/catalog/{rel.as_posix()}"
