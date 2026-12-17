"""
SegFormer-B2 training loop for clothing segmentation.

Single GPU:
    python src/segmentation/train.py

Multi-GPU (2x T4 on Kaggle, DistributedDataParallel):
    torchrun --nproc_per_node=2 src/segmentation/train.py

Resume from a checkpoint:
    python src/segmentation/train.py --resume checkpoints/last_model

GPU count/availability is auto-detected via torch.cuda.device_count();
this script never hard-codes device ids and works identically on 1 or 2
GPUs (or CPU, for a slow correctness check).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config, Config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_seed, seed_worker, get_generator  # noqa: E402
from src.utils.metrics import ConfusionMatrixMeter  # noqa: E402
from src.utils.visualization import save_loss_curve  # noqa: E402
from src.dataset.dataset import ClothingSegmentationDataset  # noqa: E402
from src.dataset.transforms import build_train_transforms, build_eval_transforms  # noqa: E402
from src.dataset.labels import load_label_map  # noqa: E402
from src.segmentation.model import build_model  # noqa: E402
from src.segmentation.loss import build_loss  # noqa: E402

logger = get_logger(__name__, log_file="outputs/logs/train.log")


# --------------------------------------------------------------------------
# Distributed setup
# --------------------------------------------------------------------------

def is_distributed_launch() -> bool:
    """True when launched via `torchrun` (RANK/WORLD_SIZE env vars set)."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed() -> tuple[int, int, int]:
    """Returns (rank, world_size, local_rank). No-op values (0, 1, 0) when
    not running under torchrun."""
    if not is_distributed_launch():
        return 0, 1, 0

    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


# --------------------------------------------------------------------------
# LR scheduling
# --------------------------------------------------------------------------

def build_scheduler(optimizer, cfg, steps_per_epoch: int):
    sched_cfg = cfg.raw["scheduler"]
    total_epochs = cfg.raw["training"]["epochs"]
    warmup_steps = sched_cfg["warmup_epochs"] * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        if sched_cfg["name"] == "cosine":
            import math
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        # polynomial (default)
        power = sched_cfg.get("power", 1.0)
        return (1.0 - progress) ** power

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# --------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------

def save_checkpoint(path: Path, model, optimizer, scheduler, scaler, epoch: int,
                     best_metric: float, cfg: Config) -> None:
    path.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DDP) else model
    torch.save(
        {
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "num_classes": cfg.raw["dataset"]["num_classes"],
        },
        path / "checkpoint.pt",
    )


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None, scaler=None,
                     map_location="cpu") -> dict:
    ckpt_file = path / "checkpoint.pt"
    if not ckpt_file.exists():
        raise FileNotFoundError(f"No checkpoint found at {ckpt_file}")
    ckpt = torch.load(ckpt_file, map_location=map_location)

    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict"):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt


# --------------------------------------------------------------------------
# Train / validate for one epoch
# --------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, scheduler, criterion, scaler,
                     device, cfg, epoch, rank) -> float:
    model.train()
    grad_accum_steps = cfg.raw["training"]["gradient_accumulation_steps"]
    mixed_precision = cfg.raw["training"]["mixed_precision"]
    log_every = cfg.raw["training"]["log_every_n_steps"]
    grad_clip = cfg.raw["optimizer"]["gradient_clip"]

    running_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()

    iterator = tqdm(loader, desc=f"train epoch {epoch}", disable=(rank != 0))
    for step, batch in enumerate(iterator):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                             enabled=mixed_precision):
            logits = model(images)
            loss, loss_parts = criterion(logits, masks)
            loss = loss / grad_accum_steps

        if scaler is not None and mixed_precision:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            if scaler is not None and mixed_precision:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        running_loss += loss_parts["total"]
        n_batches += 1

        if rank == 0 and step % log_every == 0:
            lr = scheduler.get_last_lr()[0]
            mem = (f"{torch.cuda.memory_allocated(device) / 1e9:.2f}GB"
                   if device.type == "cuda" else "n/a")
            iterator.set_postfix(loss=f"{loss_parts['total']:.4f}", lr=f"{lr:.2e}", gpu_mem=mem)

    return running_loss / max(1, n_batches)


@torch.no_grad()
def validate(model, loader, criterion, device, cfg, class_names, rank) -> tuple[float, dict]:
    model.eval()
    running_loss = 0.0
    n_batches = 0
    meter = ConfusionMatrixMeter(
        num_classes=cfg.raw["dataset"]["num_classes"],
        ignore_index=cfg.raw["dataset"]["ignore_index"],
    )

    for batch in tqdm(loader, desc="validate", disable=(rank != 0)):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                             enabled=cfg.raw["training"]["mixed_precision"]):
            logits = model(images)
            loss, _ = criterion(logits, masks)

        preds = logits.argmax(dim=1)
        meter.update(preds, masks)
        running_loss += loss.item()
        n_batches += 1

    metrics = meter.compute(class_names=class_names)
    return running_loss / max(1, n_batches), {
        "mean_iou": metrics.mean_iou,
        "mean_dice": metrics.mean_dice,
        "pixel_accuracy": metrics.pixel_accuracy,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to a checkpoint directory, e.g. checkpoints/last_model")
    args = parser.parse_args()

    cfg = load_config(args.config, dataset_root_override=args.dataset_root)
    set_seed(cfg.raw["seed"])

    rank, world_size, local_rank = setup_distributed()
    n_gpus = torch.cuda.device_count()

    if is_main_process(rank):
        logger.info(f"GPU count detected: {n_gpus}")
        for i in range(n_gpus):
            logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        logger.info(f"World size: {world_size} | Distributed: {is_distributed_launch()}")

    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
        if is_main_process(rank):
            logger.warning("CUDA not available — training on CPU will be extremely slow. "
                            "This is only useful for a correctness smoke test.")

    # ---- Label map / num_classes -----------------------------------------
    label_desc_path = cfg.dataset_root / cfg.raw["paths"]["label_descriptions"]
    label_map = load_label_map(label_desc_path)
    if cfg.raw["dataset"]["num_classes"] == "AUTO":
        cfg.raw["dataset"]["num_classes"] = label_map.num_classes
    if is_main_process(rank):
        logger.info(f"num_classes = {cfg.raw['dataset']['num_classes']} "
                    f"(46 iMaterialist categories + background)")

    # ---- Data --------------------------------------------------------------
    train_ds = ClothingSegmentationDataset(
        cfg.images_dir, cfg.masks_dir, cfg.splits_dir / "train.txt",
        transforms=build_train_transforms(cfg),
    )
    val_ds = ClothingSegmentationDataset(
        cfg.images_dir, cfg.masks_dir, cfg.splits_dir / "val.txt",
        transforms=build_eval_transforms(cfg),
    )

    dl_cfg = cfg.raw["dataloader"]
    num_workers = dl_cfg["num_workers"]
    # Defensively reduce workers in environments where multiprocessing is
    # flaky (e.g. some restricted containers) instead of hanging silently.
    try:
        import multiprocessing
        multiprocessing.get_context("fork")
    except Exception:
        num_workers = min(num_workers, 2)

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=dl_cfg["batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=dl_cfg["pin_memory"],
        persistent_workers=dl_cfg["persistent_workers"] and num_workers > 0,
        worker_init_fn=seed_worker,
        generator=get_generator(cfg.raw["seed"]),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=dl_cfg["batch_size"],
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=dl_cfg["pin_memory"],
    )

    effective_batch_size = (
        dl_cfg["batch_size"]
        * cfg.raw["training"]["gradient_accumulation_steps"]
        * max(1, world_size)
    )
    if is_main_process(rank):
        logger.info(
            f"Per-GPU batch_size={dl_cfg['batch_size']} x "
            f"grad_accum={cfg.raw['training']['gradient_accumulation_steps']} x "
            f"world_size={max(1, world_size)} => effective batch size = {effective_batch_size}"
        )

    # ---- Model / loss / optimizer ------------------------------------------
    try:
        model = build_model(cfg).to(device)
    except torch.cuda.OutOfMemoryError:
        _print_oom_help()
        raise

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    criterion = build_loss(cfg)

    opt_cfg = cfg.raw["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opt_cfg["learning_rate"], weight_decay=opt_cfg["weight_decay"]
    )
    steps_per_epoch = len(train_loader) // cfg.raw["training"]["gradient_accumulation_steps"]
    scheduler = build_scheduler(optimizer, cfg, max(1, steps_per_epoch))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.raw["training"]["mixed_precision"] and device.type == "cuda")

    start_epoch = 0
    best_metric = -1.0
    if args.resume:
        ckpt = load_checkpoint(Path(args.resume), model, optimizer, scheduler, scaler,
                                map_location=device)
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt["best_metric"]
        if is_main_process(rank):
            logger.info(f"Resumed from {args.resume} at epoch {start_epoch}, "
                        f"best_metric={best_metric:.4f}")

    # ---- Training loop -------------------------------------------------------
    train_losses, val_losses = [], []
    epochs_no_improve = 0
    patience = cfg.raw["training"]["early_stopping_patience"]
    total_epochs = cfg.raw["training"]["epochs"]

    for epoch in range(start_epoch, total_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        t0 = time.time()
        try:
            train_loss = train_one_epoch(
                model, train_loader, optimizer, scheduler, criterion, scaler,
                device, cfg, epoch, rank,
            )
        except torch.cuda.OutOfMemoryError:
            _print_oom_help()
            raise
        epoch_time = time.time() - t0

        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, cfg, label_map.class_names, rank
        )

        if is_main_process(rank):
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            logger.info(
                f"Epoch {epoch}/{total_epochs - 1} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"val_mIoU={val_metrics['mean_iou']:.4f} "
                f"val_mDice={val_metrics['mean_dice']:.4f} "
                f"pixel_acc={val_metrics['pixel_accuracy']:.4f} | "
                f"time={epoch_time:.1f}s | lr={scheduler.get_last_lr()[0]:.2e}"
            )

            save_checkpoint(Path(cfg.checkpoints_dir) / "last_model", model, optimizer,
                             scheduler, scaler, epoch, best_metric, cfg)

            # if (epoch + 1) % cfg.raw["training"]["save_every_n_epochs"] == 0:
            #     save_checkpoint(Path(cfg.checkpoints_dir) / f"checkpoint_epoch_{epoch}",
            #                      model, optimizer, scheduler, scaler, epoch, best_metric, cfg)

            if val_metrics["mean_iou"] > best_metric:
                best_metric = val_metrics["mean_iou"]
                epochs_no_improve = 0
                save_checkpoint(Path(cfg.checkpoints_dir) / "best_model", model, optimizer,
                                 scheduler, scaler, epoch, best_metric, cfg)
                logger.info(f"  -> new best model (val_mIoU={best_metric:.4f})")
            else:
                epochs_no_improve += 1

            save_loss_curve(train_losses, val_losses,
                             Path(cfg.raw["paths"]["outputs_dir"]) / "loss_curve.png")

            if epochs_no_improve >= patience:
                logger.info(f"Early stopping: no improvement for {patience} epochs.")
                break

    if is_main_process(rank):
        logger.info(f"Training complete. Best val_mIoU={best_metric:.4f}")

    cleanup_distributed()


def _print_oom_help() -> None:
    logger.error(
        "\nCUDA out of memory.\n\nTry:\n"
        "  1. Reduce dataloader.batch_size in config.yaml\n"
        "  2. Reduce dataset.image_size (e.g. 512 -> 384)\n"
        "  3. Increase training.gradient_accumulation_steps to keep the "
        "effective batch size the same with a smaller per-step batch\n"
        "  4. Make sure training.mixed_precision is true\n"
    )


if __name__ == "__main__":
    main()
