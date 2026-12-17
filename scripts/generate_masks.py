"""
Convert the iMaterialist Fashion 2020 (FGVC7) `train.csv` RLE annotations
into single-channel semantic segmentation PNG masks.

Real annotation format (train.csv), one row per garment instance:

    ImageId, EncodedPixels, Height, Width, ClassId, AttributesIds

- EncodedPixels: run-length encoding of a binary mask, 1-indexed,
  COLUMN-MAJOR (Fortran) order, flattened over (Height, Width) — these are
  the *original* image's dimensions for that row, not a resized version.
  Format: "start1 len1 start2 len2 ..." (space separated).
- ClassId: 0-indexed category id (see label_descriptions.json -> categories).
  NOTE: in the raw competition CSV, ClassId can appear as "12_0_5" style
  strings for fine-grained cases in some exports — this script only trusts
  the leading integer before any underscore, matching the official
  category id space (0-45). Everything else (AttributesIds) is ignored
  for Phase 1 semantic segmentation.
- Multiple rows share the same ImageId when an image has multiple garments.
  Because this is *semantic* (not instance) segmentation, overlapping
  pixels are resolved by painting rows in increasing mask-area order so
  smaller/foreground garments are not hidden by larger ones (e.g. a belt
  drawn after a dress it sits on top of).

Output: data/masks/<ImageId>.png — single channel, pixel value = mask
class id (0 = background, category_id + 1 otherwise). Also copies/resizes
the corresponding source image into data/images/<ImageId>.jpg so that
images and masks are trivially pairable by filename.

Usage:
    python scripts/generate_masks.py
    python scripts/generate_masks.py --limit 500   # smoke test on a subset
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.dataset.labels import load_label_map, BACKGROUND_MASK_ID  # noqa: E402

logger = get_logger(__name__)


def decode_rle(encoded: str, height: int, width: int) -> np.ndarray:
    """Decode a single 1-indexed, column-major RLE string into an (H, W)
    boolean mask."""
    s = encoded.split()
    starts = np.asarray(s[0::2], dtype=np.int64) - 1  # to 0-indexed
    lengths = np.asarray(s[1::2], dtype=np.int64)
    ends = starts + lengths

    mask_flat = np.zeros(height * width, dtype=np.uint8)
    for start, end in zip(starts, ends):
        mask_flat[start:end] = 1

    # column-major (Fortran order) reshape, per the competition spec
    return mask_flat.reshape((height, width), order="F").astype(bool)


def parse_class_id(raw_class_id) -> int:
    """train.csv sometimes exports ClassId as e.g. '23' or '23_4_11'
    (category_attr1_attr2...). We only need the leading category id."""
    s = str(raw_class_id)
    return int(s.split("_")[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N unique images (smoke test).")
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)

    train_csv_path = cfg.dataset_root / cfg.raw["paths"]["train_csv"]
    label_desc_path = cfg.dataset_root / cfg.raw["paths"]["label_descriptions"]
    src_images_dir = cfg.dataset_root / cfg.raw["paths"]["train_images_dir"]

    for p, desc in [(train_csv_path, "train.csv"),
                    (label_desc_path, "label_descriptions.json"),
                    (src_images_dir, "train images dir")]:
        if not p.exists():
            raise FileNotFoundError(
                f"Expected {desc} at {p} but it does not exist. Check "
                "paths.dataset_root in config.yaml / --dataset_root."
            )

    label_map = load_label_map(label_desc_path)
    logger.info(f"Loaded {len(label_map.category_id_to_name)} categories "
                f"-> {label_map.num_classes} mask classes (incl. background).")

    out_images_dir = cfg.images_dir
    out_masks_dir = cfg.masks_dir
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading {train_csv_path} ...")
    df = pd.read_csv(train_csv_path)
    required_cols = {"ImageId", "EncodedPixels", "Height", "Width", "ClassId"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"train.csv is missing expected column(s) {missing_cols}. "
            f"Found columns: {list(df.columns)}. Refusing to guess a schema."
        )

    image_ids = df["ImageId"].unique().tolist()
    if args.limit:
        image_ids = image_ids[: args.limit]
    logger.info(f"Generating masks for {len(image_ids)} images ...")

    n_ok, n_failed = 0, 0
    for image_id in tqdm(image_ids, desc="generate_masks"):
        rows = df[df["ImageId"] == image_id]
        try:
            height = int(rows.iloc[0]["Height"])
            width = int(rows.iloc[0]["Width"])

            mask = np.full((height, width), BACKGROUND_MASK_ID, dtype=np.uint8)

            # Paint smallest-area instances last so they stay visible on top
            # of larger, overlapping garments.
            areas = []
            for _, row in rows.iterrows():
                binary = decode_rle(row["EncodedPixels"], height, width)
                areas.append((binary.sum(), row))
            areas.sort(key=lambda t: t[0], reverse=True)  # largest first, painted first

            for _, row in areas:
                binary = decode_rle(row["EncodedPixels"], height, width)
                category_id = parse_class_id(row["ClassId"])
                if category_id not in label_map.category_id_to_mask_id:
                    logger.warning(
                        f"ImageId={image_id}: unknown category_id={category_id} "
                        "not found in label_descriptions.json — skipping this instance."
                    )
                    continue
                mask_id = label_map.category_id_to_mask_id[category_id]
                mask[binary] = mask_id

            # Resize mask (nearest-neighbor — never interpolate class ids)
            # and image to the configured training resolution now, so
            # downstream dataloading is a straight file read.
            size = cfg.image_size
            mask_resized = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_masks_dir / f"{image_id}.png"), mask_resized)

            src_img_path = _find_source_image(src_images_dir, image_id)
            image = cv2.imread(str(src_img_path))
            if image is None:
                raise IOError(f"Could not read source image: {src_img_path}")
            image_resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(out_images_dir / f"{image_id}.jpg"), image_resized)

            n_ok += 1
        except Exception as e:
            n_failed += 1
            logger.error(f"Failed to process ImageId={image_id}: {e}")

    label_map.to_json(cfg.processed_root / "label_map.json")
    logger.info(f"Done. {n_ok} images processed successfully, {n_failed} failed.")


def _find_source_image(src_images_dir: Path, image_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = src_images_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No source image found for ImageId={image_id} in {src_images_dir} "
        "(tried .jpg/.jpeg/.png)"
    )


if __name__ == "__main__":
    main()
