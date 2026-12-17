"""Reproducibility helpers.

Note: exact bit-for-bit reproducibility is not guaranteed across different
GPU models/driver versions even with seeds fixed, due to nondeterministic
CUDA kernels (e.g. some cuDNN convolution algorithms). This gives the best
practical reproducibility across runs on the same hardware.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Pass as `worker_init_fn` to DataLoader so each worker gets a
    deterministic but distinct seed derived from torch's initial seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int = 42) -> torch.Generator:
    """A torch.Generator for DataLoader(generator=...) so shuffling order
    is also deterministic."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
