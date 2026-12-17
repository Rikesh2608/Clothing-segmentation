"""
End-to-end dataset preparation orchestrator: generate masks from the raw
iMaterialist CSV, create the train/val/test split, then verify everything.

This is a thin wrapper around generate_masks.py / create_split.py /
verify_dataset.py so a single command does the whole Phase 1 data setup:

    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --limit 500   # smoke test

Each step can also be run individually (useful for re-running just one
stage, e.g. after tweaking config.yaml's split ratios).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

SCRIPTS_DIR = Path(__file__).resolve().parent


def run_step(script_name: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name), *extra_args]
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"{script_name} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None,
                         help="Smoke-test on only the first N images.")
    parser.add_argument("--skip_verify", action="store_true")
    args = parser.parse_args()

    common = ["--config", args.config]
    if args.dataset_root:
        common += ["--dataset_root", args.dataset_root]

    gen_args = list(common)
    if args.limit:
        gen_args += ["--limit", str(args.limit)]

    logger.info("STEP 1/3 — generating semantic masks from RLE annotations")
    run_step("generate_masks.py", gen_args)

    logger.info("STEP 2/3 — creating deterministic train/val/test split")
    run_step("create_split.py", common)

    if not args.skip_verify:
        logger.info("STEP 3/3 — verifying dataset integrity")
        run_step("verify_dataset.py", common)
    else:
        logger.info("STEP 3/3 — skipped (--skip_verify)")

    logger.info("Dataset preparation complete.")


if __name__ == "__main__":
    main()
