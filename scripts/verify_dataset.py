"""
Verify the prepared dataset: detect corrupt/missing images or masks,
check image/mask size alignment, and print class-frequency statistics.

Usage:
    python scripts/verify_dataset.py
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.dataset.labels import load_label_map  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)

    images_dir = cfg.images_dir
    masks_dir = cfg.masks_dir
    splits_dir = cfg.splits_dir
    label_map_path = cfg.processed_root / "label_map.json"

    class_names = None
    if label_map_path.exists():
        import json
        with open(label_map_path) as f:
            class_names = json.load(f)["class_names"]

    problems = []
    class_pixel_counts: Counter = Counter()

    for split in ["train", "val", "test"]:
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            logger.warning(f"Missing split file: {split_file} (run scripts/create_split.py)")
            continue

        with open(split_file) as f:
            ids = [line.strip() for line in f if line.strip()]

        logger.info(f"Verifying split '{split}' ({len(ids)} entries) ...")
        for image_id in tqdm(ids, desc=f"verify:{split}"):
            img_path = images_dir / f"{image_id}.jpg"
            mask_path = masks_dir / f"{image_id}.png"

            if not img_path.exists():
                problems.append(f"[{split}] missing image: {img_path}")
                continue
            if not mask_path.exists():
                problems.append(f"[{split}] missing mask: {mask_path}")
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                problems.append(f"[{split}] corrupt image: {img_path}")
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                problems.append(f"[{split}] corrupt mask: {mask_path}")
                continue

            if img.shape[:2] != mask.shape[:2]:
                problems.append(
                    f"[{split}] size mismatch for {image_id}: "
                    f"image={img.shape[:2]} mask={mask.shape[:2]}"
                )
                continue

            if split == "train":
                vals, counts = _unique_counts(mask)
                for v, c in zip(vals, counts):
                    class_pixel_counts[int(v)] += int(c)

    logger.info("=" * 60)
    if problems:
        logger.error(f"Found {len(problems)} problem(s):")
        for p in problems[:50]:
            logger.error(f"  - {p}")
        if len(problems) > 50:
            logger.error(f"  ... and {len(problems) - 50} more")
    else:
        logger.info("No missing/corrupt files or size mismatches found.")

    logger.info("Class pixel distribution (train split):")
    total_pixels = sum(class_pixel_counts.values()) or 1
    for class_id, count in sorted(class_pixel_counts.items(), key=lambda kv: -kv[1]):
        name = class_names[class_id] if class_names and class_id < len(class_names) else str(class_id)
        pct = 100.0 * count / total_pixels
        logger.info(f"  class {class_id:>3} ({name:<30}): {pct:6.2f}%")
    logger.info("=" * 60)

    if problems:
        sys.exit(1)


def _unique_counts(mask):
    import numpy as np
    flat = mask.reshape(-1)
    return np.unique(flat, return_counts=True)


if __name__ == "__main__":
    main()
