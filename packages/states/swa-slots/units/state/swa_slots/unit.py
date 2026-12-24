"""``state.swa_slots``: fixed-size per-request state slots (``state.swa.slots@1``): per layer the
sliding-window KV (a ring of the last ``window`` tokens' latents), compression-group tails, and
Engram n-gram token tails.

The layout follows ``state.gdn_slots``: per layer and tensor one buffer ``[slots + 1, ...]``, item
``i`` at index ``i + 1``, index 0 the padding slot (scratch item ``-1``). Unlike the GDN states, the
layers need not declare the same tensors.
"""

from __future__ import annotations

from core.common.pinned import PinnedRing
from core.context.resources import ResourceKind

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from core.contracts.state import StateDecl
from core.contracts.storage import TransferBufferDesc

KIND = "swa.slots"


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host ``values`` on ``device`` without waiting for the work queued there (pinned, non-blocking)."""
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass(frozen=True)
class LayerState:
    """``Binding`` of one layer: its tensors by the names it declared them with."""

    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


@dataclass
class SlotPool:
    """``state.swa.slots@1``."""

    platform: Any
    size: int
    """Usable slots; 0: as many as the holder gives ``swa.slots`` (``state.holder@1``), taken again at
    every declaration."""
    holder: Any = None
    cuda_copy: bool = False
    copy_backend: str = "triton"
    decls: list[StateDecl] = field(default_factory=list[StateDecl])
    tensors: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict[int, dict[str, torch.Tensor]])
    allocated: list[Any] = field(default_factory=list[Any])
    generation: int = 0
    configured: int = field(init=False, default=0)
    """``state.swa.slots``; 0: the holder's count."""
    _triton_meta: tuple[int, torch.Tensor, torch.Tensor, int, PinnedRing] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.configured = self.size

    def _count(self) -> int:
        if self.holder is not None and self.holder.asleep:
            return 1
        if self.configured:
            return self.configured
        return self.holder.items(KIND) if self.holder is not None else 0

    def declare(self, decls: Sequence[StateDecl]) -> None:
        decls = sorted(decls, key=lambda d: d.layer)
        size = self._count() if decls else self.size
        if decls == self.decls and size == self.size:
            return
        if not size:
            raise RuntimeError(f"{KIND}: no slot count: set state.swa.slots, or size the states first (state.holder@1)")
        if any(d.kind != KIND or d.lifetime != "slot" for d in decls):
            raise ValueError(f"{KIND} holds slot states only")
        self.free()
        self.size = size
        torch.cuda.empty_cache()  # as state.gdn_slots: give freed blocks back before allocating
        for d in decls:
            bufs = {name: self.platform.alloc(0, 0, shape=(size + 1, *shape), dtype=dtype)
                    for name, (shape, dtype) in d.tensors.items()}
            self.allocated += list(bufs.values())
            layer_t = {name: self.platform.tensor(buf) for name, buf in bufs.items()}
            for t in layer_t.values():
                t.zero_()
            self.tensors[d.layer] = layer_t
        self.decls = list(decls)
        self._triton_meta = None

    def bind(self, layer: int) -> LayerState:
        return LayerState(self.generation, self.tensors[layer])

    def capacity(self) -> int:
        return self.size

    def scratch(self) -> Sequence[int]:
        return [-1]

    def indices(self, items: Sequence[int]) -> torch.Tensor:
        first = next(iter(self.tensors.values()), None)
        device = next(iter(first.values())).device if first else torch.device("cpu")
        return on_device(torch.tensor(list(items), dtype=torch.int64) + 1, device)

    def _buffers(self) -> Iterator[torch.Tensor]:
        return (buf for layer in self.tensors.values() for buf in layer.values())

    def _cuda_copy(self) -> bool:
        buf = next(self._buffers(), None)
        return self.cuda_copy and buf is not None and buf.is_cuda

    def _clone_and_zero(self, pairs: list[tuple[int, int]], zeros: list[int]) -> None:
        from .slot_copy import operator, triton_clone_and_zero

        buffers = list(self._buffers())
        if self.copy_backend == "triton":
            self._triton_meta = triton_clone_and_zero(buffers, pairs, zeros, meta_cache=self._triton_meta,
                                                      generation=self.generation)
        if self._triton_meta is None:
            operator().clone_and_zero(buffers, pairs, zeros)

    def copy(self, src: Sequence[int], dst: Sequence[int]) -> None:
        """Copy complete slots on the current stream. Ping-pong restores and snapshots are disjoint."""
        pairs = [(s + 1, d + 1) for s, d in zip(src, dst, strict=True) if s != d]
        if not pairs:
            return
        if set(src).intersection(dst):
            # Preserve simultaneous reads if someone copies a permutation, e.g. A -> B, B -> A.
            source, target = self.indices(src), self.indices(dst)
            for buf in self._buffers():
                buf[target] = buf[source]
        elif self._cuda_copy():
            self._clone_and_zero(pairs, [])
        else:
            for buf in self._buffers():
                for s, d in pairs:
                    buf[d].copy_(buf[s], non_blocking=True)

    def clear(self, items: Sequence[int]) -> None:
        if not items:
            return
        if self._cuda_copy():
            self._clone_and_zero([], [i + 1 for i in items])
        else:
            index = self.indices(items)
            for buf in self._buffers():
                buf.index_fill_(0, index, 0)

    def invalidate(self) -> None:
        """Nothing to do here: a slot is cleared or restored before a request reads it."""

    def transfer_buffers(self, *, optional_layers: frozenset[int] = frozenset()) -> list[TransferBufferDesc]:
        """Self-describing contiguous buffer descriptors for ``TransferableStore``."""
        out: list[TransferBufferDesc] = []
        for layer in sorted(self.tensors):
            is_optional = int(layer) in optional_layers
            for name in sorted(self.tensors[layer]):
                tensor = self.tensors[layer][name]
                if not tensor.is_contiguous():
                    raise ValueError(f"{KIND} transfer requires contiguous tensor layer={layer} {name}")
                item_stride = int(tensor.stride(0) * tensor.element_size())
                storage = tensor.untyped_storage()
                out.append(TransferBufferDesc(
                    kind=KIND,
                    key=f"L{layer}.{name}",
                    tensor=tensor,
                    base_ptr=int(tensor.data_ptr()),
                    storage_ptr=int(storage.data_ptr()),
                    storage_nbytes=int(storage.nbytes()),
                    item_stride_bytes=item_stride,
                    per_item_rows=1,
                    shape=tuple(int(x) for x in tensor.shape[1:]),
                    dtype_str=str(tensor.dtype),
                    optional=is_optional,
                ))
        return out

    def item_nbytes(self) -> int:
        return sum(
            tensor[0].numel() * tensor.element_size()
            for fields in self.tensors.values()
            for tensor in fields.values()
        )

    def item_views(self, item: int) -> dict[int, dict[str, torch.Tensor]]:
        """Direct contiguous slices of one usable slot across all SWA layers."""
        if item < 0 or item >= self.size:
            raise ValueError("SWA export items outside usable slots")
        slot = item + 1
        return {
            layer: {name: tensor[slot : slot + 1].detach() for name, tensor in fields.items()}
            for layer, fields in self.tensors.items()
        }

    def export_items(self, items: Sequence[int], *, pin_memory: bool = False,
                     non_blocking: bool = False) -> dict[int, dict[str, torch.Tensor]]:
        """Independent CPU checkpoints of every layer's SWA slot state."""
        if any(i < 0 or i >= self.size for i in items):
            raise ValueError("SWA export items outside usable slots")
        out: dict[int, dict[str, torch.Tensor]] = {}
        for layer, fields in self.tensors.items():
            layer_out: dict[str, torch.Tensor] = {}
            for name, tensor in fields.items():
                is_cuda = tensor.device.type == "cuda"
                pin = pin_memory and is_cuda
                nb = non_blocking and is_cuda
                dst = torch.empty((len(items), *tensor.shape[1:]), dtype=tensor.dtype,
                                  device="cpu", pin_memory=pin)
                for idx, sid in enumerate(items):
                    slot = sid + 1
                    dst[idx : idx + 1].copy_(tensor[slot : slot + 1], non_blocking=nb)
                layer_out[name] = dst
            out[layer] = layer_out
        return out

    def validate_items(self, items: Sequence[int], snapshot: Mapping[int, Mapping[str, torch.Tensor]]) -> None:
        if len(set(items)) != len(items) or any(i < 0 or i >= self.size for i in items):
            raise ValueError("SWA restore items must be distinct usable slots")
        if set(snapshot) != set(self.tensors):
            raise ValueError("SWA snapshot layers do not match")
        for layer, tensors in self.tensors.items():
            if snapshot[layer].keys() != tensors.keys():
                raise ValueError("SWA snapshot fields do not match")
            for name, tensor in tensors.items():
                source = snapshot[layer][name]
                if (source.device.type != "cpu" or source.dtype != tensor.dtype
                        or tuple(source.shape) != (len(items), *tensor.shape[1:])):
                    raise ValueError("SWA snapshot shape, dtype or device does not match")

    def import_items(self, items: Sequence[int], snapshot: Mapping[int, Mapping[str, torch.Tensor]], *,
                     non_blocking: bool = False) -> None:
        self.validate_items(items, snapshot)
        for layer, tensors in self.tensors.items():
            for name, tensor in tensors.items():
                nb = non_blocking and tensor.device.type == "cuda"
                source = snapshot[layer][name]
                for idx, sid in enumerate(items):
                    slot = sid + 1
                    tensor[slot : slot + 1].copy_(source[idx : idx + 1], non_blocking=nb)

    def free(self) -> None:
        for buf in self.allocated:
            self.platform.free(buf)
        self.generation += bool(self.allocated)
        self.allocated, self.tensors, self.decls = [], {}, []
        self._triton_meta = None


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        cuda_copy = bool(config["state.swa.cuda_copy"])
        slots = int(config["state.swa.slots"])
        backend = config["state.swa.copy_backend"]
        if backend not in ("triton", "cuda"):
            raise ValueError(f"unknown slot copy backend: {backend}")
        self.pool = SlotPool(ctx.platform, slots, holder=ctx.use("state.holder@1"), cuda_copy=cuda_copy,
                             copy_backend=backend)
        ctx.on_config("state.swa.cuda_copy", lambda value: setattr(self.pool, "cuda_copy", bool(value)))
        ctx.retire("swa states", self.pool.free, ResourceKind.BACKING)
        ctx.provide("state.swa.slots@1", self.pool)
