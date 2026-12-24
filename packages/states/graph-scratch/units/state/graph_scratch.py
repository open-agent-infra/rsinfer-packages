"""One arena per synchronized lifetime. Disjoint streams and layouts never alias."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from platforms.cuda_graph import capturing, pin_descriptor, pin_storage


class GraphPinnedScratch:
    """Warm largest buckets first. A sealed arena may grow only by explicit reservation."""

    def __init__(self, dtype: torch.dtype, floor: int = 0, *, fill: float | None = None) -> None:
        self.dtype, self.floor, self.fill = dtype, floor, fill
        self.data: torch.Tensor | None = None
        self.sealed = False

    def _allocate(self, device: torch.device, count: int) -> torch.Tensor:
        if capturing():
            raise RuntimeError("scratch capacity must be reserved before capture")
        with torch.inference_mode(False):
            value = torch.empty(max(self.floor, count), device=device, dtype=self.dtype)
            if self.fill is not None:
                value.fill_(self.fill)
        return value

    def reserve(self, device: torch.device, buckets: Iterable[int]) -> torch.Tensor:
        size = max(buckets)
        if self.data is None or self.data.device != device or self.data.numel() < size:
            self.data, self.sealed = self._allocate(device, size), False
        return self.data

    def get(self, device: torch.device, size: int) -> torch.Tensor:
        value = self.data
        if value is None or value.device != device or value.numel() < size:
            value = self._allocate(device, size)
            if not self.sealed:
                self.data = value
        if capturing():
            self.sealed = True
            pin_storage(value)
        return value

    def close(self) -> None:
        self.data, self.sealed = None, False


class ScratchPlan:
    """Compile a stream/layout schedule to stable arena references during setup."""

    def __init__(self) -> None:
        self.arenas: dict[tuple[str, int, str, torch.dtype], GraphPinnedScratch] = {}

    def bind(self, domain: str, stream: int, layout: str, dtype: torch.dtype) -> GraphPinnedScratch:
        key = domain, stream, layout, dtype
        if key not in self.arenas:
            self.arenas[key] = GraphPinnedScratch(dtype)
        return self.arenas[key]

    def close(self) -> None:
        self.arenas.clear()


class Descriptors:
    def __init__(self) -> None:
        self.entries: dict[tuple[Any, ...], tuple[torch.Tensor, Any]] = {}

    def get(self, tensor: torch.Tensor, tile: tuple[int, ...], make: Callable[..., Any]) -> Any:
        key = tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tile
        if key not in self.entries:
            self.entries[key] = tensor, make(tensor, list(tile))
        backing, descriptor = self.entries[key]
        pin_descriptor(descriptor, backing)
        return descriptor

    def clear(self) -> None:
        self.entries.clear()
