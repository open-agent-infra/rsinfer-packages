# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``state.gdn_slots``: the conv and temporal states of the GDN layers (``state.gdn.slots@1``).
Adapted from SGLang's ``MambaPool`` (srt/mem_cache/memory_pool.py, e838360; LICENSE.sglang):
conv ``[num_mamba_layers, size + 1, conv_dim, K - 1]`` and temporal
``[num_mamba_layers, size + 1, HV, V, K]``, zero-filled; slot 0 is the padding slot. An item is a
slot: item ``i`` is slot ``i + 1``, the slots SGLang's ``MambaSlotAllocator`` hands out, and slot 0
is the scratch item ``-1``. ``copy`` is ``copy_from`` and ``clear`` is ``clear_slots``.
"""

from __future__ import annotations

from core.context.resources import ResourceKind

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
import threading
from typing import Any

from core.common.pinned import PinnedRing

import torch

from core.contracts.state import StateDecl
from core.contracts.storage import TransferBufferDesc

KIND = "gdn.slots"
DTYPE_BYTES = MappingProxyType({"u8": 1, "i8": 1, "bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8, "f64": 8})


@dataclass(frozen=True)
class LayerState:
    """``Binding`` of one layer: ``conv`` ``[size + 1, conv_dim, K - 1]`` and ``temporal``."""

    generation: int
    conv: torch.Tensor
    temporal: torch.Tensor

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return {"conv": self.conv, "temporal": self.temporal}


@dataclass
class MambaPool:
    """``state.gdn.slots@1``."""

    platform: Any
    size: int
    """Usable slots; 0: as many as the holder gives ``gdn.slots`` (``state.holder@1``), taken again
    at every declaration (as ``state.kv_paged`` does)."""
    holder: Any = None
    mamba_layer_ids: list[int] = field(default_factory=list[int])
    decls: list[StateDecl] = field(default_factory=list[StateDecl])
    conv: torch.Tensor | None = None
    temporal: torch.Tensor | None = None
    allocated: list[Any] = field(default_factory=list[Any])
    generation: int = 0
    sized_from: dict[str, Any] = field(default_factory=dict[str, Any])
    """The dtype keys the model declares the states in. Read here so that changing one reloads this
    unit, which ``core.deps`` refuses in place while it holds state (§5.5.5); what ``auto`` follows
    (the checkpoint's config) the weight store reads."""
    configured: int = field(init=False, default=0)
    """``state.gdn.slots``; 0: the holder's count."""
    spec_steps: int = 0
    """Speculation (doc/specs/mtp.md): the D tokens a verify step keeps a state after, per lane; 0 off."""
    spec_lanes: int = 0
    """Lanes of the intermediate buffers: the rows one step runs at most (``batch.max_rows``)."""
    replayssm: bool = False
    """ReplaySSM mode: replace per-step SSM snapshots with compact per-slot K/V/g/beta rings."""
    replayssm_rawk_dtype: str = "f32"
    """ReplaySSM rawk ring dtype (``f32`` for Qwen3.8 GDN, ``bf16`` for KDA fused fold)."""
    intermediate: tuple[torch.Tensor, torch.Tensor] | None = None
    """SGLang's ``intermediate_conv_window`` and ``intermediate_ssm``: ``[layers, lanes, D, ...]`` of conv
    and temporal, what a verify step leaves after each of its tokens."""
    replay_rings: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    """ReplaySSM buffers: ``(iconv, rawv, rawk, g, beta)`` across all layers."""
    commit_lock: threading.RLock = field(init=False, default_factory=threading.RLock)
    _uploads: PinnedRing = field(init=False, default_factory=PinnedRing)
    _pending_commit: Any = field(init=False, default=None)
    """CUDA event for an asynchronous linear-state commit stream overlapping draft_extend/draft."""
    _last_commit_event: Any = field(init=False, default=None)
    """Thread-safe snapshot of the most recent linear-state commit event for PD export synchronization."""
    pending_ssm_steps: torch.Tensor | None = field(init=False, default=None)
    pending_track_dst: torch.Tensor | None = field(init=False, default=None)
    pending_track_steps: torch.Tensor | None = field(init=False, default=None)
    _deferred_flush_fn: Any = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.configured = self.size

    def set_pending_commit(self, event: Any) -> None:
        self._pending_commit = event
        self._last_commit_event = event

    def wait_pending_event(self) -> None:
        ev = self._pending_commit
        if ev is not None:
            self._pending_commit = None
            torch.cuda.current_stream().wait_event(ev)

    def synchronize_commit(self) -> None:
        """Publish deferred state and wait for writes before external readers can see a slot."""
        with self.commit_lock:
            ev = self._last_commit_event
            if ev is not None and not ev.query():
                ev.synchronize()
            self.flush_deferred_ssm()
            if self._last_commit_event is not ev:
                self._last_commit_event.synchronize()

    def _reset(self, items: Sequence[int], *, clear_state: bool) -> None:
        pending = self.pending_ssm_buffers()
        if not items or not (clear_state or pending):
            return
        states = self._tensors() if clear_state else ()
        replay = tuple(zip(pending, (-1, 0, -1), strict=True)) if pending else ()
        # Keep small clears on the original contiguous path, including replay metadata.
        if len(items) <= 16:
            i = 0
            while i < len(items):
                start = items[i] + 1
                end = start + 1
                i += 1
                while i < len(items) and items[i] + 1 == end:
                    end += 1
                    i += 1
                for state in states:
                    if state.numel():
                        state[:, start:end].zero_()
                for target, fill in replay:
                    target[start:end].fill_(fill)
            return
        idx = self.indices(items)
        for state in states:
            if state.numel():
                state.index_fill_(1, idx, 0)
        for target, fill in replay:
            target.index_fill_(0, idx, fill)

    def prepare_import_slots(self, items: Sequence[int]) -> None:
        if any(i < 0 or i >= self.size for i in items):
            raise ValueError("invalid imported state slot")
        with self.commit_lock:
            self.synchronize_commit()
            self._reset(items, clear_state=False)
            if self.pending_ssm_steps is not None and self.pending_ssm_steps.is_cuda:
                torch.cuda.current_stream(self.pending_ssm_steps.device).synchronize()

    def set_deferred_ssm(self, flush_fn: Any) -> None:
        self._deferred_flush_fn = flush_fn

    def clear_deferred_ssm_flag(self) -> None:
        self._deferred_flush_fn = None

    def flush_deferred_ssm(self) -> None:
        with self.commit_lock:
            if self._deferred_flush_fn is not None:
                self._deferred_flush_fn()
                self._deferred_flush_fn = None

    def wait_pending_commit(self) -> None:
        self.wait_pending_event()
        self.flush_deferred_ssm()

    def pending_ssm_buffers(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if (self.pending_ssm_steps is None or self.pending_track_dst is None
                or self.pending_track_steps is None):
            return None
        return self.pending_ssm_steps, self.pending_track_dst, self.pending_track_steps

    def _count(self) -> int:
        """The slots to hold, as ``state.kv_paged`` counts its pages: the holder's count may change
        while this unit stays (weights of another size)."""
        if self.holder is not None and self.holder.asleep:
            return 1  # asleep (holder.sleep): whatever state.gdn.slots says
        if self.configured:
            return self.configured
        return self.holder.items(KIND) if self.holder is not None else 0

    def spec_fixed_bytes(self, decls: Sequence[StateDecl]) -> int:
        """Per-lane fixed bytes allocated for speculation (not scaling with slot count)."""
        if not self.spec_steps or not decls:
            return 0
        (conv_shape, conv_dtype), (temporal_shape, ssm_dtype) = decls[0].tensors["conv"], decls[0].tensors["temporal"]
        n = len(decls)
        conv_bytes = math.prod(conv_shape) * DTYPE_BYTES[conv_dtype]
        if self.replayssm:
            return n * self.spec_lanes * self.spec_steps * conv_bytes
        temporal_bytes = math.prod(temporal_shape) * DTYPE_BYTES[ssm_dtype]
        return n * self.spec_lanes * self.spec_steps * (conv_bytes + temporal_bytes)

    def spec_slot_bytes(self, decls: Sequence[StateDecl]) -> int:
        """Incremental per-slot bytes allocated for ReplaySSM rings across all layers."""
        if not self.spec_steps or not self.replayssm or not decls:
            return 0
        (_, conv_dtype), (temporal_shape, _) = decls[0].tensors["conv"], decls[0].tensors["temporal"]
        hv, v_dim, k_dim = temporal_shape
        per_layer_step = (
            hv * v_dim * DTYPE_BYTES[conv_dtype]                # rawv (conv_dtype)
            + hv * k_dim * DTYPE_BYTES[self.replayssm_rawk_dtype]  # rawk
            + hv * k_dim * 4                                    # gk (f32)
            + hv * 4                                            # beta (f32)
        )
        return len(decls) * self.spec_steps * per_layer_step

    def declare(self, decls: Sequence[StateDecl]) -> None:
        decls = sorted(decls, key=lambda d: d.layer)
        if len({d.layer for d in decls}) != len(decls):
            raise ValueError(f"{KIND}: duplicate layer declaration")
        if decls:
            if any(d.kind != KIND or d.tensors != decls[0].tensors for d in decls):
                raise ValueError(f"{KIND} holds one state shape for every GDN layer")
            if "conv" not in decls[0].tensors or "temporal" not in decls[0].tensors:
                raise ValueError(f"{KIND} requires 'conv' and 'temporal' tensors in each declaration")
            if self.spec_steps and self.replayssm and len(decls[0].tensors["temporal"][0]) != 3:
                raise ValueError(f"{KIND}: ReplaySSM requires 3D 'temporal' shape (HV, V, K)")
        size = self._count() if decls else 0  # nothing declared: nothing held
        if decls and size <= 0:
            raise RuntimeError(f"{KIND}: invalid slot count {size}: set state.gdn.slots > 0, "
                               f"or size the states first (state.holder@1)")
        if decls == self.decls and size == self.size:
            return
        if not decls:
            had_state = bool(self.allocated or self.decls)
            self.free()
            self.size = 0
            if had_state:
                torch.cuda.empty_cache()
            return
        (conv_shape, conv_dtype), (temporal_shape, ssm_dtype) = decls[0].tensors["conv"], decls[0].tensors["temporal"]
        self.free()
        self.size = size
        # Freed buffers stay in PyTorch's cache, and the next allocation may take part of a freed
        # block: a new pool a little larger than the old one then fits neither there nor in what the
        # device has left. Give them back first (doc/framework-bugs/2026-11-10-gdn-ssm-dtype-rebuild-oom.md).
        torch.cuda.empty_cache()
        n = len(decls)
        conv = self.platform.alloc(0, 0, shape=(n, self.size + 1, *conv_shape), dtype=conv_dtype)
        temporal = self.platform.alloc(0, 0, shape=(n, self.size + 1, *temporal_shape), dtype=ssm_dtype)
        self.allocated = [conv, temporal]
        self.conv, self.temporal = self.platform.tensor(conv), self.platform.tensor(temporal)
        if self.spec_steps:
            lanes = (n, self.spec_lanes, self.spec_steps)
            iconv = self.platform.alloc(0, 0, shape=(*lanes, *conv_shape), dtype=conv_dtype)
            if self.replayssm:
                hv, v_dim, k_dim = temporal_shape
                rawv = self.platform.alloc(0, 0, shape=(n, self.size + 1, hv, self.spec_steps, v_dim), dtype=conv_dtype)
                rawk = self.platform.alloc(0, 0, shape=(n, self.size + 1, hv, self.spec_steps, k_dim),
                                           dtype=self.replayssm_rawk_dtype)
                gk = self.platform.alloc(0, 0, shape=(n, self.size + 1, hv, self.spec_steps, k_dim), dtype="f32")
                beta = self.platform.alloc(0, 0, shape=(n, self.size + 1, hv, self.spec_steps), dtype="f32")
                self.allocated += [iconv, rawv, rawk, gk, beta]
                self.replay_rings = (self.platform.tensor(iconv), self.platform.tensor(rawv),
                                     self.platform.tensor(rawk), self.platform.tensor(gk), self.platform.tensor(beta))
                assert self.temporal is not None
                dev = self.temporal.device
                self.pending_ssm_steps = torch.full((self.size + 1,), -1, dtype=torch.int64, device=dev)
                self.pending_track_dst = torch.zeros((self.size + 1,), dtype=torch.int32, device=dev)
                self.pending_track_steps = torch.full((self.size + 1,), -1, dtype=torch.int64, device=dev)
            else:
                itemporal = self.platform.alloc(0, 0, shape=(*lanes, *temporal_shape), dtype=ssm_dtype)
                self.allocated += [iconv, itemporal]
                self.intermediate = (self.platform.tensor(iconv), self.platform.tensor(itemporal))
                self.pending_ssm_steps = None
                self.pending_track_dst = None
                self.pending_track_steps = None
        self.mamba_layer_ids, self.decls = [d.layer for d in decls], list(decls)

    def _tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.conv is None or self.temporal is None:
            raise RuntimeError(f"{KIND} has no declarations")
        return self.conv, self.temporal

    def bind(self, layer: int) -> LayerState:
        conv, temporal = self._tensors()
        i = self.mamba_layer_ids.index(layer)
        return LayerState(self.generation, conv[i], temporal[i])

    def capacity(self) -> int:
        return self.size

    def graph_storage(self) -> tuple[torch.Tensor, ...]:
        return (*(self.intermediate or ()), *(self.replay_rings or ()), *(self.pending_ssm_buffers() or ()))

    def verify_buffers(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``layer``'s intermediate conv windows and states ``[lanes, D, ...]`` for a verify step."""
        if self.intermediate is None:
            raise RuntimeError(f"{KIND} keeps no intermediate states: speculation is off")
        i = self.mamba_layer_ids.index(layer)
        return self.intermediate[0][i], self.intermediate[1][i]

    def verify_pools(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Every layer's intermediate buffers ``[layers, lanes, D, ...]``, for the commit."""
        if self.intermediate is None:
            raise RuntimeError(f"{KIND} keeps no intermediate states: speculation is off")
        return self.intermediate

    def verify_replay_buffers(self, layer: int
                              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``layer``'s ReplaySSM buffers ``(iconv, rawv, rawk, g, beta)`` for a verify step."""
        if self.replay_rings is None:
            raise RuntimeError(f"{KIND} keeps no ReplaySSM rings")
        i = self.mamba_layer_ids.index(layer)
        r = self.replay_rings
        return r[0][i], r[1][i], r[2][i], r[3][i], r[4][i]

    def verify_replay_pools(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Every layer's ReplaySSM buffers ``(iconv, rawv, rawk, g, beta)``, for the commit."""
        if self.replay_rings is None:
            raise RuntimeError(f"{KIND} keeps no ReplaySSM rings")
        return self.replay_rings

    def pools(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        """``conv`` and ``temporal`` of every layer, ``[layers, size + 1, ...]``, and the last GDN layer:
        what ``track_mamba_states_all_layers`` copies, once that layer ran (``_track_pools``)."""
        conv, temporal = self._tensors()
        return conv, temporal, self.mamba_layer_ids[-1]

    def scratch(self) -> Sequence[int]:
        return [-1]

    def indices(self, items: Sequence[int]) -> torch.Tensor:
        """The slots of ``items``, on the device of the states (``index_fill_`` wants them there)."""
        conv, _ = self._tensors()
        return self._uploads.indices([i + 1 for i in items], conv.device)

    def copy(self, src: Sequence[int], dst: Sequence[int]) -> None:
        """``copy_from``: clone conv and temporal state from ``src`` slots into ``dst`` slots."""
        if not src:
            return
        self.wait_pending_commit()
        conv, temporal = self._tensors()
        src_list, dst_list = [int(x) for x in src], [int(x) for x in dst]
        if len(src_list) <= 16 and set(src_list).isdisjoint(dst_list):
            for s, d in zip(src_list, dst_list, strict=True):
                if s != d:
                    conv[:, d + 1].copy_(conv[:, s + 1])
                    if temporal.numel() > 0:
                        temporal[:, d + 1].copy_(temporal[:, s + 1])
            return
        src_indices, dst_indices = self.indices(src_list), self.indices(dst_list)
        conv[:, dst_indices] = conv[:, src_indices]
        temporal[:, dst_indices] = temporal[:, src_indices]

    def clear(self, items: Sequence[int]) -> None:
        """``clear_slots``: zero out the state at the given slots."""
        if not items:
            return
        if any(i < -1 or i >= self.size for i in items):
            raise ValueError("invalid state slot")
        self.wait_pending_commit()
        self._reset(items, clear_state=True)

    def invalidate(self) -> None:
        """Nothing to do here: a slot is cleared or restored before a request reads it."""

    def transfer_buffers(self, *, optional_layers: frozenset[int] = frozenset()) -> list[TransferBufferDesc]:
        """Self-describing contiguous buffer descriptors for ``TransferableStore``."""
        if self.conv is None or self.temporal is None:
            return []
        if not self.conv.is_contiguous() or not self.temporal.is_contiguous():
            raise ValueError(f"{KIND} transfer requires contiguous conv/temporal pools")
        conv_storage = self.conv.untyped_storage()
        temp_storage = self.temporal.untyped_storage()
        out: list[TransferBufferDesc] = []
        for idx, layer_id in enumerate(self.mamba_layer_ids):
            is_optional = int(layer_id) in optional_layers
            for field_name, full_t, storage in (
                ("conv", self.conv, conv_storage),
                ("temporal", self.temporal, temp_storage),
            ):
                lt = full_t[idx]
                item_stride = int(lt.stride(0) * lt.element_size())
                out.append(TransferBufferDesc(
                    kind=KIND,
                    key=f"L{layer_id}.{field_name}",
                    tensor=lt,
                    base_ptr=int(lt.data_ptr()),
                    storage_ptr=int(storage.data_ptr()),
                    storage_nbytes=int(storage.nbytes()),
                    item_stride_bytes=item_stride,
                    per_item_rows=1,
                    shape=tuple(int(x) for x in lt.shape[1:]),
                    dtype_str=str(lt.dtype),
                    optional=is_optional,
                ))
        return out

    def item_nbytes(self) -> int:
        return sum(tensor[0].numel() * tensor.element_size()
                   for layer in self.mamba_layer_ids for tensor in self.bind(layer).buffers().values())

    def bulk_slot_buffers(self) -> tuple[list[int], int, dict[str, torch.Tensor]] | None:
        """Expose contiguous ``[layers, size + 1, ...]`` backing tensors for generic bulk H2D scatter."""
        if (
            self.conv is None
            or self.temporal is None
            or not self.mamba_layer_ids
            or not self.conv.is_contiguous()
            or not self.temporal.is_contiguous()
        ):
            return None
        return list(self.mamba_layer_ids), self.size, {"conv": self.conv, "temporal": self.temporal}

    def item_views(self, item: int) -> dict[int, dict[str, torch.Tensor]]:
        """Direct contiguous slices of one usable slot across all GDN layers."""
        self.wait_pending_commit()
        if item < 0 or item >= self.size:
            raise ValueError("GDN export items outside usable slots")
        slot = item + 1
        return {
            layer: {name: tensor[slot : slot + 1].detach() for name, tensor in self.bind(layer).buffers().items()}
            for layer in self.mamba_layer_ids
        }

    def export_items(self, items: Sequence[int], *, pin_memory: bool = False,
                     non_blocking: bool = False) -> dict[int, dict[str, torch.Tensor]]:
        """Independent CPU checkpoints of every layer's conv and recurrent state."""
        self.wait_pending_commit()
        if any(i < 0 or i >= self.size for i in items):
            raise ValueError("GDN export items outside usable slots")
        out: dict[int, dict[str, torch.Tensor]] = {}
        for layer in self.mamba_layer_ids:
            layer_out: dict[str, torch.Tensor] = {}
            for name, tensor in self.bind(layer).buffers().items():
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
            raise ValueError("GDN restore items must be distinct usable slots")
        if set(snapshot) != set(self.mamba_layer_ids):
            raise ValueError("GDN snapshot layers do not match")
        for layer in self.mamba_layer_ids:
            tensors = self.bind(layer).buffers()
            if snapshot[layer].keys() != tensors.keys():
                raise ValueError("GDN snapshot fields do not match")
            for name, tensor in tensors.items():
                source = snapshot[layer][name]
                if (source.device.type != "cpu" or source.dtype != tensor.dtype
                        or tuple(source.shape) != (len(items), *tensor.shape[1:])):
                    raise ValueError("GDN snapshot shape, dtype or device does not match")

    def import_items(self, items: Sequence[int], snapshot: Mapping[int, Mapping[str, torch.Tensor]], *,
                     non_blocking: bool = False) -> None:
        self.validate_items(items, snapshot)
        self.wait_pending_commit()
        self._reset(items, clear_state=False)
        for layer in self.mamba_layer_ids:
            for name, tensor in self.bind(layer).buffers().items():
                nb = non_blocking and tensor.device.type == "cuda"
                source = snapshot[layer][name]
                for idx, sid in enumerate(items):
                    slot = sid + 1
                    tensor[slot : slot + 1].copy_(source[idx : idx + 1], non_blocking=nb)

    def free(self) -> None:
        """The buffers go, and so do the declarations: declared again (a rollback declares the old
        ones), the states are allocated again rather than taken as unchanged."""
        self.wait_pending_commit()
        self.synchronize_commit()
        self._last_commit_event = self._pending_commit = None
        self.pending_ssm_steps = self.pending_track_dst = self.pending_track_steps = None
        for buf in self.allocated:
            self.platform.free(buf)
        self.generation += bool(self.allocated)  # their bindings are stale
        self.allocated, self.conv, self.temporal, self.decls, self.mamba_layer_ids = [], None, None, [], []
        self.intermediate = None
        self.replay_rings = None


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        steps = config["spec.num_draft_tokens"] if config["spec.algorithm"] else 0
        self.pool = MambaPool(ctx.platform, config["state.gdn.slots"], holder=ctx.use("state.holder@1"), sized_from={
            "state.gdn.ssm_dtype": config["state.gdn.ssm_dtype"], "state.gdn.conv_dtype": config["state.gdn.conv_dtype"]},
            spec_steps=steps, spec_lanes=config["batch.max_rows"] if steps else 0,
            replayssm=bool(config["state.gdn.replayssm"]) if steps else False,
            replayssm_rawk_dtype=str(config["state.gdn.replayssm_rawk_dtype"]))
        ctx.retire("gdn states", self.pool.free, ResourceKind.BACKING)
        ctx.provide("state.gdn.slots@1", self.pool)
