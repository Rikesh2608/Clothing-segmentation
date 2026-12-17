"""
Evaluate a trained SegFormer-B2 checkpoint on the held-out test split.

Usage:
    python src/segmentation/evaluate.py --checkpoint checkpoints/best_model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.metrics import ConfusionMatrixMeter  # noqa: E402
from src.utils.visualization import save_prediction_grid  # noqa: E402
from src.dataset.dataset import ClothingSegmentationDataset  # noqa: E402
from src.dataset.transforms import build_eval_transforms, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.dataset.labels import load_label_map  # noqa: E402
from src.segmentation.model import build_model  # noqa: E402
from src.segmentation.train import load_checkpoint  # noqa: E402

logger = get_logger(__name__)


def denormalize(image_tensor: torch.Tensor) -> "np.ndarray":
    import numpy as np
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = image_tensor.cpu() * std + mean
    img = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--num_examples", type=int, default=10,
                         help="Number of qualitative examples to save.")
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label_desc_path = cfg.dataset_root / cfg.raw["paths"]["label_descriptions"]
    label_map = load_label_map(label_desc_path)
    cfg.raw["dataset"]["num_classes"] = label_map.num_classes

    ds = ClothingSegmentationDataset(
        cfg.images_dir, cfg.masks_dir, cfg.splits_dir / f"{args.split}.txt",
        transforms=build_eval_transforms(cfg),
    )
    loader = DataLoader(ds, batch_size=cfg.raw["dataloader"]["batch_size"], shuffle=False,
                         num_workers=cfg.raw["dataloader"]["num_workers"])

    model = build_model(cfg).to(device)
    load_checkpoint(Path(args.checkpoint), model, map_location=device)
    model.eval()
    logger.info(f"Loaded checkpoint from {args.checkpoint}")

    meter = ConfusionMatrixMeter(
        num_classes=cfg.raw["dataset"]["num_classes"],
        ignore_index=cfg.raw["dataset"]["ignore_index"],
    )

    examples_dir = Path(cfg.raw["paths"]["outputs_dir"]) / "segmentation_examples"
    saved_examples = 0

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"evaluate:{args.split}"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            meter.update(preds, masks)

            if saved_examples < args.num_examples:
                for i in range(images.shape[0]):
                    if saved_examples >= args.num_examples:
                        break
                    img_np = denormalize(images[i])
                    save_prediction_grid(
                        img_np,
                        masks[i].cpu().numpy(),
                        preds[i].cpu().numpy(),
                        num_classes=cfg.raw["dataset"]["num_classes"],
                        out_path=examples_dir / f"{batch['image_id'][i]}.png",
                        ignore_index=cfg.raw["dataset"]["ignore_index"],
                        title=batch["image_id"][i],
                    )
                    saved_examples += 1

    metrics = meter.compute(class_names=label_map.class_names)
    logger.info(
        f"[{args.split}] mIoU={metrics.mean_iou:.4f} mDice={metrics.mean_dice:.4f} "
        f"pixel_acc={metrics.pixel_accuracy:.4f}"
    )

    out_dir = Path(cfg.raw["paths"]["outputs_dir"])
    metrics.save_json(out_dir / "metrics.json")
    metrics.save_per_class_csv(out_dir / "per_class_metrics.csv")
    logger.info(f"Saved metrics.json and per_class_metrics.csv under {out_dir}")
    logger.info(f"Saved {saved_examples} qualitative examples under {examples_dir}")


if __name__ == "__main__":
    main()
