"""
Configuration loading and validation.

All scripts in this repo call `load_config()` to get a single, validated
config object. Values can be overridden from the CLI (e.g. --dataset_root)
or from the DATASET_ROOT environment variable, which is convenient when
switching between a local machine and Kaggle without editing config.yaml.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


class ConfigError(ValueError):
    """Raised when config.yaml is missing required keys or has bad values."""


@dataclass
class Config:
    raw: dict[str, Any] = field(repr=False)
    path: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, *keys: str, default: Any = None) -> Any:
        """Nested get, e.g. cfg.get('training', 'epochs')."""
        node = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    # Convenience properties for the most commonly used paths -------------
    @property
    def dataset_root(self) -> Path:
        return Path(self.raw["paths"]["dataset_root"])

    @property
    def processed_root(self) -> Path:
        return Path(self.raw["paths"]["processed_root"])

    @property
    def images_dir(self) -> Path:
        return Path(self.raw["paths"]["images_dir"])

    @property
    def masks_dir(self) -> Path:
        return Path(self.raw["paths"]["masks_dir"])

    @property
    def splits_dir(self) -> Path:
        return Path(self.raw["paths"]["splits_dir"])

    @property
    def checkpoints_dir(self) -> Path:
        return Path(self.raw["paths"]["checkpoints_dir"])

    @property
    def image_size(self) -> int:
        size = int(self.raw["dataset"]["image_size"])
        if size not in (384, 512, 640):
            raise ConfigError(
                f"dataset.image_size must be one of 384/512/640, got {size}"
            )
        return size


REQUIRED_TOP_LEVEL_KEYS = ["paths", "dataset", "dataloader", "model", "loss",
                            "optimizer", "scheduler", "training", "hardware"]


def load_config(
    config_path: str | Path = "config.yaml",
    dataset_root_override: Optional[str] = None,
) -> Config:
    """Load config.yaml, apply overrides, and validate required keys.

    Args:
        config_path: path to the YAML config file.
        dataset_root_override: if given (or if DATASET_ROOT env var is set),
            overrides paths.dataset_root. CLI args should take priority
            over the env var, which takes priority over config.yaml.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in raw]
    if missing:
        raise ConfigError(f"config.yaml is missing required section(s): {missing}")

    env_override = os.environ.get("DATASET_ROOT")
    override = dataset_root_override or env_override
    if override:
        raw["paths"]["dataset_root"] = override

    # Basic sanity checks on split ratios.
    splits = raw["dataset"]
    total = splits["train_split"] + splits["val_split"] + splits["test_split"]
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(
            f"dataset train/val/test splits must sum to 1.0, got {total}"
        )

    return Config(raw=raw, path=config_path)
