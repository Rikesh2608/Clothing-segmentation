"""
Download / locate the iMaterialist Fashion 2020 (FGVC7) dataset.

On Kaggle, the dataset is normally attached to the notebook directly
(Add Data -> imaterialist-fashion-2020-fgvc7) and appears under
/kaggle/input/imaterialist-fashion-2020-fgvc7 — no download step needed.

This script exists for local/CI use, where it uses the official Kaggle
API (`kaggle competitions download`) if credentials are configured.
It does NOT scrape or mirror the data from anywhere else.

Usage:
    python scripts/download_dataset.py --dest data/raw
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

COMPETITION_SLUG = "imaterialist-fashion-2020-fgvc7"


def running_on_kaggle() -> bool:
    return Path("/kaggle/input").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=str, default="data/raw",
                         help="Where to extract the dataset locally.")
    args = parser.parse_args()

    if running_on_kaggle():
        candidate = Path("/kaggle/input") / COMPETITION_SLUG
        if candidate.exists():
            logger.info(f"Running on Kaggle — dataset already available at {candidate}. "
                        "No download needed; point config.yaml paths.dataset_root at it.")
            return
        logger.warning(
            f"Running on Kaggle but {candidate} does not exist. "
            "Attach the '%s' dataset to this notebook via Add Data.", COMPETITION_SLUG
        )
        return

    if shutil.which("kaggle") is None:
        raise EnvironmentError(
            "The 'kaggle' CLI is not installed or not on PATH. Install it with "
            "'pip install kaggle' and place your API token at ~/.kaggle/kaggle.json, "
            "or download the dataset manually from "
            f"https://www.kaggle.com/competitions/{COMPETITION_SLUG}/data"
        )

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading '{COMPETITION_SLUG}' via Kaggle API into {dest} ...")
    result = subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION_SLUG, "-p", str(dest)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"kaggle competitions download failed:\n{result.stderr}\n"
            "Make sure you have accepted the competition rules on the Kaggle website "
            "and that ~/.kaggle/kaggle.json is valid."
        )

    zip_path = dest / f"{COMPETITION_SLUG}.zip"
    if zip_path.exists():
        logger.info(f"Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest)
        logger.info(f"Dataset ready at {dest}")
    else:
        logger.warning(
            f"Expected zip {zip_path} not found after download; check {dest} manually."
        )


if __name__ == "__main__":
    main()
