"""Mooncake TransferEngine wrapper for one-sided GPU-Direct RDMA KV + GDN/SWA state pulls.

Kept strictly instance-owned (no mutable module globals) so it conforms to RSInfer's
manifest rules and survives hot-reloads of model, layer, kernel, plan, and executor units.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from typing import Any

_DEFAULT_MAX_BATCH_SEGMENTS = 2048


def _resolve_max_batch_segments(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    raw = os.environ.get("RSINFER_MOONCAKE_MAX_BATCH_SEGMENTS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return _DEFAULT_MAX_BATCH_SEGMENTS


def resolve_local_ip(explicit: str = "") -> str:
    """Resolve a routable host IP without hard-coding loopback addresses (P7)."""
    if explicit:
        return explicit
    return socket.gethostbyname(socket.gethostname())


class MooncakeBackend:
    """Lifecycle-managed wrapper around ``mooncake.engine.TransferEngine``."""

    def __init__(
        self,
        *,
        protocol: str = "rdma",
        device_name: str = "",
        metadata_server: str = "P2PHANDSHAKE",
        local_hostname: str = "",
        max_batch_segments: int | None = None,
    ) -> None:
        try:
            from mooncake.engine import TransferEngine  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Mooncake RDMA requires 'mooncake.engine.TransferEngine'"
            ) from exc
        self._lock = threading.Lock()
        self._engine: Any = TransferEngine()
        host_ip = resolve_local_ip(local_hostname)
        rc = self._engine.initialize(host_ip, metadata_server, protocol, device_name)
        if rc != 0:
            raise RuntimeError(
                f"Mooncake TransferEngine.initialize({host_ip!r}, {metadata_server!r}, "
                f"{protocol!r}, {device_name!r}) failed with rc={rc}"
            )
        rpc_port = int(self._engine.get_rpc_port())
        self.session_id = f"{host_ip}:{rpc_port}"
        self._registered: dict[int, int] = {}
        self._aux_registered: dict[int, int] = {}
        self._max_batch_segments = _resolve_max_batch_segments(max_batch_segments)

    def _unregister(self, pointers: list[int]) -> None:
        rc = self._engine.batch_unregister_memory(pointers)
        if rc != 0:
            raise RuntimeError(f"Mooncake batch_unregister_memory failed with rc={rc}, retaining backing")

    def register_memory(self, ptr: int, nbytes: int) -> None:
        """Register an auxiliary staging buffer without disturbing primary KV pool MRs."""
        if nbytes <= 0:
            return
        with self._lock:
            if self._aux_registered.get(ptr) == nbytes:
                return
            if ptr in self._aux_registered:
                self._unregister([ptr])
                self._aux_registered.pop(ptr, None)
            rc = self._engine.batch_register_memory([ptr], [nbytes])
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake batch_register_memory failed with rc={rc} for aux buffer "
                    f"(ptr=0x{ptr:x}, nbytes={nbytes}). "
                    "Ensure PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False on CUDA workers."
                )
            self._aux_registered[ptr] = nbytes

    def unregister_memory(self, ptr: int) -> None:
        """Unregister a previously registered auxiliary staging buffer."""
        with self._lock:
            if ptr not in self._aux_registered:
                return
            self._unregister([ptr])
            self._aux_registered.pop(ptr, None)

    def register_regions(self, regions: list[tuple[int, int]]) -> None:
        """Idempotently register ``(base_ptr, nbytes)`` memory regions for RDMA.

        No-op when the exact same regions are already registered (preserves MRs across hot-apply).
        """
        desired: dict[int, int] = {}
        for ptr, nbytes in regions:
            if nbytes <= 0:
                continue
            prev = desired.get(ptr, 0)
            if nbytes > prev:
                desired[ptr] = nbytes
        with self._lock:
            if desired == self._registered:
                return
            stale = [(ptr, sz) for ptr, sz in self._registered.items() if desired.get(ptr) != sz]
            if stale:
                ptrs = [ptr for ptr, _ in stale]
                self._unregister(ptrs)
                for ptr in ptrs:
                    self._registered.pop(ptr, None)
            fresh = [(ptr, sz) for ptr, sz in desired.items() if self._registered.get(ptr) != sz]
            if fresh:
                ptrs = [ptr for ptr, _ in fresh]
                sizes = [sz for _, sz in fresh]
                rc = self._engine.batch_register_memory(ptrs, sizes)
                if rc != 0:
                    raise RuntimeError(
                        f"Mooncake batch_register_memory failed with rc={rc} for {len(fresh)} region(s). "
                        "Ensure PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False on CUDA workers."
                    )
                for ptr, sz in fresh:
                    self._registered[ptr] = sz

    def read_segments(
        self,
        target_session_id: str,
        local_addrs: list[int],
        remote_addrs: list[int],
        lengths: list[int],
    ) -> tuple[float, int]:
        """Execute batched one-sided RDMA READs from ``target_session_id`` with bounded sub-batches."""
        n_total = len(lengths)
        if n_total == 0:
            return 0.0, 0
        max_batch = getattr(self, "_max_batch_segments", _DEFAULT_MAX_BATCH_SEGMENTS)
        total_bytes = sum(lengths)
        t0 = time.perf_counter()
        if max_batch <= 0 or n_total <= max_batch:
            rc = self._engine.batch_transfer_sync_read(target_session_id, local_addrs, remote_addrs, lengths)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake batch_transfer_sync_read from {target_session_id!r} failed with rc={rc} "
                    f"({n_total} segments, {total_bytes} bytes)"
                )
            return dt_ms, total_bytes
        for off in range(0, n_total, max_batch):
            end = min(off + max_batch, n_total)
            sub_la = local_addrs[off:end]
            sub_ra = remote_addrs[off:end]
            sub_ln = lengths[off:end]
            rc = self._engine.batch_transfer_sync_read(target_session_id, sub_la, sub_ra, sub_ln)
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake batch_transfer_sync_read from {target_session_id!r} failed with rc={rc} "
                    f"(chunk [{off}:{end}] of {n_total} segments, {sum(sub_ln)} / {total_bytes} bytes)"
                )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return dt_ms, total_bytes

    def close(self) -> None:
        with self._lock:
            all_ptrs = list(self._registered) + list(self._aux_registered)
            if all_ptrs:
                self._unregister(all_ptrs)
                self._registered.clear()
                self._aux_registered.clear()
