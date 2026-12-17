"""
Run trained SegFormer-B2 on a single image: produces the segmentation
mask, an overlay, individual clothing crops, and class labels with
per-region confidence.

Usage:
    python src/segmentation/inference.py --image path/to/image.jpg
    python src/segmentation/inference.py --image test.jpg --checkpoint checkpoints/best_model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.visualization import mask_to_rgb, overlay_mask, _color_palette  # noqa: E402
from src.dataset.labels import load_label_map  # noqa: E402
from src.dataset.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.segmentation.model import build_model  # noqa: E402
from src.segmentation.train import load_checkpoint  # noqa: E402
from src.segmentation.crop_extraction import extract_clothing_crops  # noqa: E402

logger = get_logger(__name__)


def preprocess(image_bgr: np.ndarray, image_size: int, device) -> tuple[torch.Tensor, np.ndarray]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    normalized = (resized.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return tensor, resized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model")
    parser.add_argument("--output_dir", type=str, default="outputs/inference")
    parser.add_argument("--padding", type=int, default=12,
                         help="Pixel padding added around each clothing crop's bbox.")
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label_desc_path = cfg.dataset_root / cfg.raw["paths"]["label_descriptions"]
    label_map = load_label_map(label_desc_path)
    cfg.raw["dataset"]["num_classes"] = label_map.num_classes
    class_names = label_map.class_names

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise IOError(f"Failed to read image (possibly corrupt): {image_path}")

    model = build_model(cfg).to(device)
    load_checkpoint(Path(args.checkpoint), model, map_location=device)
    model.eval()
    logger.info(f"Loaded checkpoint from {args.checkpoint}")

    tensor, resized_rgb = preprocess(image_bgr, cfg.image_size, device)

    with torch.inference_mode():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()   # (C, H, W)
        pred_mask = logits.argmax(dim=1)[0].cpu().numpy()   # (H, W)

    out_dir = Path(args.output_dir) / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    palette = _color_palette(len(class_names))
    mask_rgb = mask_to_rgb(pred_mask.astype(np.uint8), palette)
    overlay = overlay_mask(resized_rgb, mask_rgb)

    cv2.imwrite(str(out_dir / "mask.png"), cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "input.jpg"), cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR))

    crops = extract_clothing_crops(
        resized_rgb, pred_mask.astype(np.uint8), class_names,
        padding=args.padding, probs=probs,
    )

    crops_meta = []
    for i, crop in enumerate(crops):
        crop_filename = f"{crop.class_name.replace(', ', '_').replace(' ', '_')}_{i:03d}.png"
        crop_path = out_dir / crop_filename
        cv2.imwrite(str(crop_path), cv2.cvtColor(crop.image_crop, cv2.COLOR_RGB2BGR))
        crops_meta.append(
            {
                "crop_path": str(crop_path),
                "class_id": crop.class_id,
                "class_name": crop.class_name,
                "bbox": crop.bbox,
                "confidence": crop.confidence,
                "pixel_area": crop.pixel_area,
            }
        )
        logger.info(
            f"  -> {crop.class_name} (conf={crop.confidence:.3f} "
            f"area={crop.pixel_area}px) saved to {crop_path}"
            if crop.confidence is not None else
            f"  -> {crop.class_name} (area={crop.pixel_area}px) saved to {crop_path}"
        )

    with open(out_dir / "results.json", "w") as f:
        json.dump(
            {
                "image": str(image_path),
                "mask": str(out_dir / "mask.png"),
                "overlay": str(out_dir / "overlay.png"),
                "detected_clothing": crops_meta,
            },
            f,
            indent=2,
        )

    logger.info(f"Detected {len(crops)} clothing region(s). Results saved to {out_dir}")


if __name__ == "__main__":
    main()
