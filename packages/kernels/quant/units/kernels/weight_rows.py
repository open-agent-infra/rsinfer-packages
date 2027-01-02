"""Declarative row packing. Offsets, not arrival order, determine completion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch


@dataclass
class PackedRows:
    params: Mapping[str, torch.Tensor]
    spans: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    def put(self, name: str, start: int, width: int, source: torch.Tensor, *, rank: int | None = None, pad: bool = False) -> None:
        target = self.params[name]
        end = start + width
        spans = self.spans.setdefault(name, [])
        stop = target.shape[0] if pad else end
        if width < 1 or any(start < hi and lo < stop for lo, hi in spans):
            raise ValueError(f"overlapping rows for {name} [{start}, {stop})")
        if rank is not None:
            source = source.narrow(0, rank * width, width)
        out = target.narrow(0, start, width)
        out.copy_(source.reshape_as(out))
        if pad:
            target[end:].zero_()
        spans.append((start, stop))

    def complete(self) -> set[str]:
        return {name for name, spans in self.spans.items()
                if sum(end - start for start, end in spans) == self.params[name].shape[0]}
