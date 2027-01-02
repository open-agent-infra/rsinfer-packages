"""Compile kv.store from the same snapshot the unit loads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from platforms.torch_eager.build import cuda_available, extension


def build() -> Any:
    if not cuda_available():
        return None
    unit = Path(__file__).parent
    return extension("rsinfer_kernels_cuda", [unit / "kv_store.cu"], unit=unit)


def kv_store(module: Any, k_cache: torch.Tensor, v_cache: torch.Tensor, loc: torch.Tensor, cache_k: torch.Tensor,
             cache_v: torch.Tensor) -> None:
    """``kv.store@1`` in one kernel (``kv_store.cu``). Converts first, as the reference does, when
    the pool has another dtype; stores as the reference does when the kernel does not take the
    tensors (``store`` says so before it launches anything)."""
    if cache_k.dtype != k_cache.dtype:
        cache_k = cache_k.to(k_cache.dtype)
        cache_v = cache_v.to(v_cache.dtype)
    if not module.store(k_cache, v_cache, loc, cache_k, cache_v):
        k_cache[loc] = cache_k
        v_cache[loc] = cache_v


if __name__ == "__main__":
    build()
