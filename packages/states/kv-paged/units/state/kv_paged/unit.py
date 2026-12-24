# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``state.kv_paged``: paged KV of the attention layers (``state.kv.paged@1``). Adapted from
SGLang's ``MHATokenToKVPool`` (srt/mem_cache/memory_pool.py, e838360; LICENSE.sglang): per layer
one buffer ``[size + page_size, ...]`` indexed by token slot for each tensor the layer declares, the
page of slot 0 absorbing padded-token writes. An item is a page: item ``i`` is page ``i + 1``, the
pages SGLang's ``PagedTokenToKVPoolAllocator`` hands out, so its slots are ``(i + 1) * page_size + j``
and page 0 is the scratch item ``-1``.

Qwen3.8's full-attention layers declare ``k`` and ``v`` ``[page_size, kv_heads, head_dim]``. DS 1017's
layers that produce compressed KV declare the latent ``kv`` and the indexer's key ``ik`` (2026-11-14):
a latent stands for ``ratio`` tokens, so a page holds ``page_size / ratio`` of them
(a tensor declared ``[entries, ...]`` with ``entries`` dividing ``page_size``): the buffer
is ``[(pages + 1) * entries, ...]``, entry ``e`` of page ``p`` at row ``p * entries + e``.
"""

from __future__ import annotations

from core.context.resources import ResourceKind

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from core.contracts.state import StateDecl
from core.contracts.storage import TransferBufferDesc

KIND = "kv.paged"


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host ``values`` on ``device`` without waiting for the work queued there: from pinned memory,
    ``non_blocking``, as SGLang's ``ForwardBatch`` copies its inputs. A blocking copy would wait
    for the step still running, and so would the next step's preparation."""
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass(frozen=True)
class LayerBuffers:
    """``Binding`` of one layer: its tensors by the names it declared them with."""

    generation: int
    tensors: Mapping[str, torch.Tensor]

    @property
    def k(self) -> torch.Tensor:
        return self.tensors["k"]

    @property
    def v(self) -> torch.Tensor:
        return self.tensors["v"]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


@dataclass
class KVPool:
    """``state.kv.paged@1``."""

    platform: Any
    page_size: int
    pages: int
    """Usable pages; 0: as many as the holder gives ``kv.paged`` (``state.holder@1``), taken again
    at every declaration (``_count``)."""
    holder: Any = None
    decls: dict[int, StateDecl] = field(default_factory=dict[int, StateDecl])
    tensors: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict[int, dict[str, torch.Tensor]])
    """Layer -> name -> its buffer."""
    allocated: dict[int, list[Any]] = field(default_factory=dict[int, list[Any]])
    generation: int = 0
    sized_from: dict[str, Any] = field(default_factory=dict[str, Any])
    """The dtype key the model declares the KV in. Read here so that changing it reloads this
    unit, which ``core.deps`` refuses in place while it holds state (§5.5.5); what ``auto`` follows
    (``model.dtype``) the weight store reads."""
    configured: int = field(init=False, default=0)
    """``state.kv.pages``; 0: the holder's count."""

    def __post_init__(self) -> None:
        self.configured = self.pages

    @property
    def size(self) -> int:
        """Token slots requests can use."""
        return self.pages * self.page_size

    @property
    def k_buffer(self) -> dict[int, torch.Tensor]:
        """Each layer's ``k``, of the layers that declare one."""
        return {layer: t["k"] for layer, t in self.tensors.items() if "k" in t}

    @property
    def v_buffer(self) -> dict[int, torch.Tensor]:
        return {layer: t["v"] for layer, t in self.tensors.items() if "v" in t}

    def _count(self) -> int:
        """The pages to hold. The model sizes the states again each time it allocates its weights
        (``state.holder@1``), and weights of another size (``model.dtype``) leave another budget,
        though this unit is not reloaded: a pool kept at the old count in a larger dtype took more
        than the budget, and a hot ``model.dtype`` change from bf16 to f32 ran out of memory where a
        cold start fits."""
        if self.holder is not None and self.holder.asleep:
            return 1  # asleep (holder.sleep): whatever state.kv.pages says
        if self.configured:
            return self.configured
        return self.holder.items(KIND) if self.holder is not None else 0

    def declare(self, decls: Sequence[StateDecl]) -> None:
        decls = list(decls)
        seen: set[int] = set()
        for d in decls:
            if d.layer in seen:
                raise ValueError(f"{KIND}: duplicate layer declaration {d.layer}")
            if d.kind != KIND or d.tokens_per_item != self.page_size:
                raise ValueError(f"{KIND} holds pages of {self.page_size} tokens, not {d.kind} {d.tokens_per_item}")
            for name, (shape, _) in d.tensors.items():
                if not shape or shape[0] <= 0 or self.page_size % shape[0]:
                    raise ValueError(f"{KIND}: layer {d.layer}'s {name} has {shape[:1]} entries a page, which does not "
                                     f"divide a page of {self.page_size} tokens")
            seen.add(d.layer)
        pages = self._count() if decls else 0  # nothing declared: nothing held
        if decls and pages <= 0:
            raise RuntimeError(f"{KIND}: invalid page count {pages}: set state.kv.pages > 0, "
                               f"or size the states first (state.holder@1)")
        known = self.decls.keys() | self.allocated.keys()
        generation = self.generation
        removed = known if pages != self.pages else known - seen  # another count: every layer is allocated again
        for layer in removed:
            self._free_layer(layer)
        self.pages = pages
        changed = [d for d in decls if self.decls.get(d.layer) != d]
        for d in changed:
            self._free_layer(d.layer)
        if known and (removed or changed) and self.generation == generation:
            self.generation += 1  # before alloc, so a mid-loop OOM still invalidates bindings
        if removed or changed:
            # As in state.gdn_slots: give the freed buffers (these, or those of a store the same
            # change rebuilds) back before allocating, or these allocations may split them.
            torch.cuda.empty_cache()
        for d in changed:
            # The padded page (slot 0's page) absorbs dummy padded-token writes.
            bufs = {name: self.platform.alloc(0, 0, shape=((self.pages + 1) * shape[0], *shape[1:]), dtype=dtype)
                    for name, (shape, dtype) in d.tensors.items()}
            self.allocated[d.layer] = list(bufs.values())
            self.tensors[d.layer] = {name: self.platform.tensor(buf) for name, buf in bufs.items()}
            self.decls[d.layer] = d

    def bind(self, layer: int) -> LayerBuffers:
        return LayerBuffers(self.generation, self.tensors[layer])

    def capacity(self) -> int:
        return self.pages

    def scratch(self) -> Sequence[int]:
        return [-1]

    def slots(self, items: Sequence[int], entries: int = 0) -> torch.Tensor:
        """The rows of ``items``, in order, on the device of the buffers: their token slots, or with
        ``entries`` the rows of a tensor holding that many entries a page."""
        per = entries or self.page_size
        first = next(iter(self.tensors.values()), None)
        device = next(iter(first.values())).device if first else torch.device("cpu")
        return on_device(((torch.tensor(list(items), dtype=torch.int64)[:, None] + 1) * per
                          + torch.arange(per)).flatten(), device)

    def copy(self, src: Sequence[int], dst: Sequence[int]) -> None:
        """``move_kv_cache`` by page: every layer's ``buffer[dst rows] = buffer[src rows]``."""
        for layer, tensors in self.tensors.items():
            for name, buffer in tensors.items():
                per = self.decls[layer].tensors[name][0][0]
                buffer[self.slots(dst, per)] = buffer[self.slots(src, per)]

    def clear(self, items: Sequence[int]) -> None:
        """Nothing: attention reads only the slots a request wrote (SGLang never zeroes KV)."""

    def item_nbytes(self) -> int:
        return sum(self.decls[layer].tensors[name][0][0] * tensor[0].numel() * tensor.element_size()
                   for layer, tensors in self.tensors.items() for name, tensor in tensors.items())

    def item_views(self, item: int) -> dict[int, dict[str, torch.Tensor]]:
        """Direct contiguous slices of one usable page across all layers and fields."""
        if item < 0 or item >= self.pages:
            raise ValueError("KV export items outside usable pages")
        out: dict[int, dict[str, torch.Tensor]] = {}
        for layer, tensors in self.tensors.items():
            layer_out: dict[str, torch.Tensor] = {}
            for name, tensor in tensors.items():
                per = self.decls[layer].tensors[name][0][0]
                base = (item + 1) * per
                layer_out[name] = tensor[base : base + per].detach()
            out[layer] = layer_out
        return out

    def export_items(self, items: Sequence[int], *, pin_memory: bool = False,
                     non_blocking: bool = False) -> dict[int, dict[str, torch.Tensor]]:
        """Independent CPU copies of complete pages, including compressed KV fields.

        Uses direct contiguous per-page slices rather than index gathers, avoiding
        temporary device index allocations and per-call ``pin_memory`` overhead.
        """
        if any(i < 0 or i >= self.pages for i in items):
            raise ValueError("KV export items outside usable pages")
        out: dict[int, dict[str, torch.Tensor]] = {}
        for layer, tensors in self.tensors.items():
            layer_out: dict[str, torch.Tensor] = {}
            for name, tensor in tensors.items():
                per = self.decls[layer].tensors[name][0][0]
                is_cuda = tensor.device.type == "cuda"
                pin = pin_memory and is_cuda
                nb = non_blocking and is_cuda
                dst = torch.empty((len(items) * per, *tensor.shape[1:]), dtype=tensor.dtype,
                                  device="cpu", pin_memory=pin)
                for idx, pid in enumerate(items):
                    base = (pid + 1) * per
                    dst[idx * per : (idx + 1) * per].copy_(tensor[base : base + per], non_blocking=nb)
                layer_out[name] = dst
            out[layer] = layer_out
        return out

    def validate_items(self, items: Sequence[int], snapshot: Mapping[int, Mapping[str, torch.Tensor]]) -> None:
        """Validate the whole snapshot before any destination page is overwritten."""
        if len(set(items)) != len(items) or any(i < 0 or i >= self.pages for i in items):
            raise ValueError("KV restore items must be distinct usable pages")
        if snapshot.keys() != self.tensors.keys():
            raise ValueError("KV snapshot layers do not match")
        for layer, tensors in self.tensors.items():
            if snapshot[layer].keys() != tensors.keys():
                raise ValueError("KV snapshot fields do not match")
            for name, tensor in tensors.items():
                source = snapshot[layer][name]
                per = self.decls[layer].tensors[name][0][0]
                if (source.device.type != "cpu" or source.dtype != tensor.dtype
                        or tuple(source.shape) != (len(items) * per, *tensor.shape[1:])):
                    raise ValueError("KV snapshot shape, dtype or device does not match")

    def import_items(self, items: Sequence[int], snapshot: Mapping[int, Mapping[str, torch.Tensor]], *,
                     non_blocking: bool = False) -> None:
        self.validate_items(items, snapshot)
        for layer, tensors in self.tensors.items():
            for name, tensor in tensors.items():
                per = self.decls[layer].tensors[name][0][0]
                nb = non_blocking and tensor.device.type == "cuda"
                source = snapshot[layer][name]
                for idx, pid in enumerate(items):
                    base = (pid + 1) * per
                    tensor[base : base + per].copy_(source[idx * per : (idx + 1) * per], non_blocking=nb)

    def invalidate(self) -> None:
        """Nothing to do here: the ledger drops its prefix index, so no request reads old contents."""

    def transfer_buffers(self, *, optional_layers: frozenset[int] = frozenset()) -> list[TransferBufferDesc]:
        """Self-describing contiguous buffer descriptors for ``TransferableStore``."""
        out: list[TransferBufferDesc] = []
        for layer in sorted(self.tensors):
            decl = self.decls[layer]
            is_optional = int(layer) in optional_layers
            for name in sorted(self.tensors[layer]):
                tensor = self.tensors[layer][name]
                if not tensor.is_contiguous():
                    raise ValueError(f"{KIND} transfer requires contiguous tensor layer={layer} {name}")
                per = int(decl.tensors[name][0][0])
                item_stride = per * tensor[0].numel() * tensor.element_size()
                storage = tensor.untyped_storage()
                out.append(TransferBufferDesc(
                    kind=KIND,
                    key=f"L{layer}.{name}",
                    tensor=tensor,
                    base_ptr=int(tensor.data_ptr()),
                    storage_ptr=int(storage.data_ptr()),
                    storage_nbytes=int(storage.nbytes()),
                    item_stride_bytes=item_stride,
                    per_item_rows=per,
                    shape=(per, *tuple(int(x) for x in tensor.shape[1:])),
                    dtype_str=str(tensor.dtype),
                    optional=is_optional,
                ))
        return out

    def _free_layer(self, layer: int) -> None:
        """Its buffers go, and so does its declaration: declared again (a rollback declares the
        old one), the layer is allocated again rather than taken as unchanged."""
        bufs = self.allocated.pop(layer, [])
        for buf in bufs:
            self.platform.free(buf)
        self.generation += bool(bufs)  # its bindings are stale
        self.tensors.pop(layer, None)
        self.decls.pop(layer, None)

    def free(self) -> None:
        for layer in self.decls.keys() | self.allocated.keys():
            self._free_layer(layer)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        self.pool = KVPool(ctx.platform, config["state.kv.page_size"], config["state.kv.pages"],
                           ctx.use("state.holder@1"), sized_from={"state.kv.dtype": config["state.kv.dtype"]})
        ctx.retire("kv buffers", self.pool.free, ResourceKind.BACKING)
        ctx.provide("state.kv.paged@1", self.pool)
