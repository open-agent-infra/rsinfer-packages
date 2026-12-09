"""What one item of a state kind is made of, in the stores the executor attaches.

A store keeps item ``i`` at index ``i + 1`` of every buffer it binds (``StateStore``; index 0 is
SGLang's padding item), so each (layer, tensor) buffer, viewed as ``[capacity + 1, -1]``, has an
item per row: a page of a paged kind (all its entries), a slot of a slot kind. That row is a
*segment* of the item. The host keeps an item as its segments side by side in one fixed-size host
slot, each in a region of its own per segment (``DirectPool``), so a batch of items moves with one
gather and one copy per segment.

The fingerprint names a layout: two caches whose fingerprints differ never exchange bytes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from core.contracts.state import StateDecl

ALIGN = 64
"""Byte alignment of every segment's region in a host slab."""


@dataclass(frozen=True)
class Segment:
    layer: int
    name: str
    dtype: torch.dtype
    elements: int
    """Elements of one item's row."""

    @property
    def nbytes(self) -> int:
        return self.elements * self.dtype.itemsize


@dataclass(frozen=True)
class Layout:
    """One state kind's items: what a host slot of it holds."""

    kind: str
    segments: tuple[Segment, ...]

    @property
    def item_bytes(self) -> int:
        return sum(s.nbytes for s in self.segments)

    @property
    def fingerprint(self) -> str:
        described = repr((self.kind, [(s.layer, s.name, str(s.dtype), s.elements) for s in self.segments]))
        return hashlib.sha256(described.encode()).hexdigest()[:16]


def rows(store: Any, layer: int, name: str) -> torch.Tensor:
    """``layer``'s buffer ``name`` as ``[capacity + 1, -1]``: one row per item, the padding item first."""
    buffer = store.bind(layer).buffers()[name]
    count = store.capacity() + 1
    if buffer.shape[0] % count or not buffer.is_contiguous():
        raise ValueError(f"layer {layer}'s {name} ({tuple(buffer.shape)}) does not hold {count} items in rows")
    return buffer.view(count, -1)


def layouts(stores: Mapping[str, Any], states: Sequence[StateDecl]) -> tuple[Layout, Layout]:
    """The page kind's layout and the slot kind's: the prefix cache keeps checkpoints of one paged
    kind and one slot kind (``core.state.alloc``)."""
    kinds: dict[str, list[StateDecl]] = {}
    for d in states:
        kinds.setdefault(d.kind, []).append(d)
    paged = sorted(k for k, ds in kinds.items() if ds[0].lifetime == "request")
    slots = sorted(k for k, ds in kinds.items() if ds[0].lifetime == "slot")
    if len(paged) != 1 or len(slots) != 1:
        raise ValueError(f"the host cache keeps checkpoints of one paged kind and one slot kind; the model "
                         f"declares {sorted(kinds)}: set hicache.capacity_bytes = 0")
    out: list[Layout] = []
    for kind in (paged[0], slots[0]):
        store = stores.get(kind)
        if store is None:
            raise ValueError(f"no store of {kind} was attached")
        segments: list[Segment] = []
        for d in sorted(kinds[kind], key=lambda d: d.layer):
            for name in sorted(d.tensors):
                view = rows(store, d.layer, name)
                segments.append(Segment(d.layer, name, view.dtype, view.shape[1]))
        out.append(Layout(kind, tuple(segments)))
    return out[0], out[1]
