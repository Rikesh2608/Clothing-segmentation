"""Shared logging setup.

Every entry-point script calls `get_logger(__name__)` so log format is
consistent and (optionally) written to a file under outputs/logs/.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_CONFIGURED = False


def _configure_root(log_file: Optional[Path] = None, level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
    _CONFIGURED = True


def get_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    _configure_root(Path(log_file) if log_file else None)
    return logging.getLogger(name)
