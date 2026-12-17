"""
Create deterministic train/val/test splits over the prepared images.

Splits by image_id (all garments/pixels for one image stay together, so
there is no leakage of the same image across splits). Writes:

    data/splits/train.txt
    data/splits/val.txt
    data/splits/test.txt

Usage:
    python scripts/create_split.py
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)
    seed = cfg.raw["seed"]

    images_dir = cfg.images_dir
    masks_dir = cfg.masks_dir
    if not images_dir.exists() or not masks_dir.exists():
        raise FileNotFoundError(
            f"{images_dir} / {masks_dir} not found. Run "
            "scripts/generate_masks.py before creating splits."
        )

    image_ids = sorted(p.stem for p in images_dir.glob("*.jpg"))
    mask_ids = set(p.stem for p in masks_dir.glob("*.png"))
    image_ids = [i for i in image_ids if i in mask_ids]

    if not image_ids:
        raise ValueError(
            f"No paired (image, mask) files found under {images_dir} / {masks_dir}."
        )

    logger.info(f"{len(image_ids)} paired image/mask files found.")

    rng = random.Random(seed)
    shuffled = image_ids[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_ratio = cfg.raw["dataset"]["train_split"]
    val_ratio = cfg.raw["dataset"]["val_split"]

    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # remainder goes to test, guarantees no double counting from rounding
    n_test = n - n_train - n_val

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train:n_train + n_val]
    test_ids = shuffled[n_train + n_val:]

    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0

    splits_dir = cfg.splits_dir
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        out_path = splits_dir / f"{name}.txt"
        with open(out_path, "w") as f:
            f.write("\n".join(ids) + "\n")
        logger.info(f"{name}: {len(ids)} images -> {out_path}")

    logger.info(
        f"Split complete (seed={seed}): "
        f"train={n_train} ({n_train/n:.1%}), "
        f"val={n_val} ({n_val/n:.1%}), "
        f"test={n_test} ({n_test/n:.1%})"
    )


if __name__ == "__main__":
    main()
