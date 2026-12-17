"""
Build the FAISS retrieval catalog:

    catalog images -> SegFormer-B2 inference -> clothing crops
        -> DINOv2 ViT-S/14 embeddings -> FAISS IndexFlatIP

Usage:
    python scripts/build_faiss_index.py --catalog_dir data/images --checkpoint checkpoints/best_model

By default this reuses the prepared `data/images/` directory (e.g. the
train split) as the retrieval catalog — point --catalog_dir at a
different folder of images to build a catalog from arbitrary product
photos instead.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.dataset.labels import load_label_map  # noqa: E402
from src.dataset.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.segmentation.model import build_model  # noqa: E402
from src.segmentation.train import load_checkpoint  # noqa: E402
from src.segmentation.crop_extraction import extract_clothing_crops  # noqa: E402
from src.retrieval.dinov2 import build_feature_extractor  # noqa: E402
from src.retrieval.embeddings import build_embedding_database  # noqa: E402
from src.retrieval.faiss_index import build_faiss_index, save_faiss_index  # noqa: E402

logger = get_logger(__name__)


def segformer_preprocess(image_bgr: np.ndarray, image_size: int) -> tuple[torch.Tensor, np.ndarray]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    normalized = (resized.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, resized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--catalog_dir", type=str, default="data/images")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model")
    parser.add_argument("--crops_dir", type=str, default="outputs/clothing_crops")
    parser.add_argument("--embeddings_dir", type=str, default="embeddings")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N catalog images (smoke test).")
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label_desc_path = cfg.dataset_root / cfg.raw["paths"]["label_descriptions"]
    label_map = load_label_map(label_desc_path)
    cfg.raw["dataset"]["num_classes"] = label_map.num_classes
    class_names = label_map.class_names

    model = build_model(cfg).to(device)
    load_checkpoint(Path(args.checkpoint), model, map_location=device)
    model.eval()
    logger.info(f"Loaded segmentation checkpoint from {args.checkpoint}")

    catalog_dir = Path(args.catalog_dir)
    image_paths = sorted(list(catalog_dir.glob("*.jpg")) + list(catalog_dir.glob("*.png")))
    if args.limit:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise FileNotFoundError(f"No images found in catalog dir: {catalog_dir}")
    logger.info(f"Building catalog from {len(image_paths)} images in {catalog_dir}")

    retrieval_cfg = cfg.raw["retrieval"]
    crops_dir = Path(args.crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    crop_records: list[dict] = []
    with torch.inference_mode():
        for image_path in tqdm(image_paths, desc="segment + extract crops"):
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                logger.warning(f"Skipping unreadable image: {image_path}")
                continue

            tensor, resized_rgb = segformer_preprocess(image_bgr, cfg.image_size)
            tensor = tensor.to(device)
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
            pred_mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

            crops = extract_clothing_crops(
                resized_rgb, pred_mask, class_names,
                padding=retrieval_cfg["crop_padding"],
                min_area_px=retrieval_cfg["min_crop_area_px"],
                probs=probs,
            )

            for i, crop in enumerate(crops):
                crop_filename = (
                    f"{image_path.stem}__{crop.class_name.replace(', ', '_').replace(' ', '_')}_{i}.png"
                )
                crop_path = crops_dir / crop_filename
                cv2.imwrite(str(crop_path), cv2.cvtColor(crop.image_crop, cv2.COLOR_RGB2BGR))
                crop_records.append(
                    {
                        "image_path": str(image_path),
                        "crop_path": str(crop_path),
                        "class_id": crop.class_id,
                        "class_name": crop.class_name,
                    }
                )

    logger.info(f"Extracted {len(crop_records)} clothing crops across the catalog.")
    if not crop_records:
        raise RuntimeError(
            "No clothing crops were extracted from any catalog image — "
            "check that the checkpoint is trained and min_crop_area_px isn't too high."
        )

    logger.info(f"Loading DINOv2 ({retrieval_cfg['model']}) feature extractor ...")
    feature_extractor = build_feature_extractor(cfg)
    logger.info(f"Embedding dim: {feature_extractor.embedding_dim}")

    build_embedding_database(
        crop_records, feature_extractor, args.embeddings_dir,
        batch_size=retrieval_cfg["batch_size"],
    )
    logger.info(f"Saved embeddings.npy / metadata.json to {args.embeddings_dir}")

    embeddings = np.load(Path(args.embeddings_dir) / "embeddings.npy")
    index = build_faiss_index(embeddings)
    save_faiss_index(index, Path(args.embeddings_dir) / "faiss.index")
    logger.info(f"FAISS index built with {index.ntotal} vectors, "
                f"saved to {Path(args.embeddings_dir) / 'faiss.index'}")


if __name__ == "__main__":
    main()
