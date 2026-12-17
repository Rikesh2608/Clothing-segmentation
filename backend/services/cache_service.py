"""LRU in-memory cache for repeated image analysis requests."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Any


class AnalysisCache:
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    @staticmethod
    def compute_hash(image_bytes: bytes) -> str:
        return hashlib.sha256(image_bytes).hexdigest()

    def get(self, image_hash: str) -> dict[str, Any] | None:
        if image_hash in self._cache:
            self._cache.move_to_end(image_hash)
            return self._cache[image_hash]
        return None

    def put(self, image_hash: str, data: dict[str, Any]) -> None:
        if image_hash in self._cache:
            self._cache.move_to_end(image_hash)
        self._cache[image_hash] = data
        if len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()


analysis_cache = AnalysisCache(max_size=100)

