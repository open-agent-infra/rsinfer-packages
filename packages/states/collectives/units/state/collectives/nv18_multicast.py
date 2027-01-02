# type: ignore
# Copyright 2026 RSInfer Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVLink 18 (SM103) hardware multicast staging allocator compatible with per-worker GPU isolation.

RSInfer spawns each TP worker process with ``CUDA_VISIBLE_DEVICES=<single_gpu>`` and sets
``TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES=1``. In that configuration, PyTorch's
``torch.distributed._symmetric_memory.rendezvous()`` succeeds for P2P buffers and
``signal_pad_ptrs_dev``, but skips ``cuMulticastCreate`` and leaves ``multicast_ptr == 0``
because every rank reports logical device index ``0``.

This module preserves the fast PyTorch ``symm.rendezvous`` path whenever all ranks obtain a
non-zero ``multicast_ptr``, and seamlessly falls back to direct CUDA Driver API multicast
allocation (``cuMulticastCreate`` + POSIX FD export over Unix ``SCM_RIGHTS`` + per-rank
``cuMulticastAddDevice`` on each rank's local device 0 + ``cuMulticastBindMem`` + ``cuMemMap``)
while obtaining ``signal_pad_ptrs_dev`` from a tiny 64-byte symmetric rendezvous.

Every phase enforces a 4-rank collective consensus (``all_ranks_ok``) so a failure on any single
rank never hangs peers and all ranks cleanly release partial handles and fall back together.
"""

from __future__ import annotations

import ctypes
from functools import cache
from secrets import token_hex
import math
import os
import socket
import struct
import tempfile
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from state.group_sync import all_ranks_ok, group_barrier

_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 0x1
_CU_MEM_ALLOCATION_TYPE_PINNED = 0x1
_CU_MEM_LOCATION_TYPE_DEVICE = 0x1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 0x3
_CU_MULTICAST_GRANULARITY_MINIMUM = 0x0

_SOCK_TIMEOUT_S = 30.0


class _CUmulticastObjectProp(ctypes.Structure):
    _fields_ = [
        ("numDevices", ctypes.c_uint),
        ("size", ctypes.c_size_t),
        ("handleTypes", ctypes.c_ulonglong),
        ("flags", ctypes.c_ulonglong),
    ]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_ushort),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("flags", ctypes.c_int),
    ]


@cache
def _get_libcuda() -> Any:
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cuCtxGetDevice.restype = ctypes.c_int
    lib.cuMulticastGetGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CUmulticastObjectProp),
        ctypes.c_int,
    ]
    lib.cuMulticastGetGranularity.restype = ctypes.c_int
    lib.cuMulticastCreate.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(_CUmulticastObjectProp),
    ]
    lib.cuMulticastCreate.restype = ctypes.c_int
    lib.cuMulticastAddDevice.argtypes = [ctypes.c_ulonglong, ctypes.c_int]
    lib.cuMulticastAddDevice.restype = ctypes.c_int
    lib.cuMulticastBindMem.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_ulonglong,
    ]
    lib.cuMulticastBindMem.restype = ctypes.c_int
    lib.cuMulticastUnbind.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.cuMulticastUnbind.restype = ctypes.c_int
    lib.cuMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_ulonglong,
    ]
    lib.cuMemCreate.restype = ctypes.c_int
    lib.cuMemExportToShareableHandle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulonglong,
        ctypes.c_int,
        ctypes.c_ulonglong,
    ]
    lib.cuMemExportToShareableHandle.restype = ctypes.c_int
    lib.cuMemImportFromShareableHandle.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.cuMemImportFromShareableHandle.restype = ctypes.c_int
    lib.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_ulonglong,
        ctypes.c_ulonglong,
    ]
    lib.cuMemAddressReserve.restype = ctypes.c_int
    lib.cuMemMap.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_ulonglong,
        ctypes.c_ulonglong,
    ]
    lib.cuMemMap.restype = ctypes.c_int
    lib.cuMemSetAccess.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAccessDesc),
        ctypes.c_size_t,
    ]
    lib.cuMemSetAccess.restype = ctypes.c_int
    lib.cuMemUnmap.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
    lib.cuMemUnmap.restype = ctypes.c_int
    lib.cuMemAddressFree.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
    lib.cuMemAddressFree.restype = ctypes.c_int
    lib.cuMemRelease.argtypes = [ctypes.c_ulonglong]
    lib.cuMemRelease.restype = ctypes.c_int
    return lib


def _cu_check(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA driver {op} failed with CUresult={rc}")


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` shim to wrap a CUDA VA as a zero-copy uint8 tensor."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class Nv18MulticastMem:
    """Symmetric multicast handle providing ``multicast_ptr``, ``signal_pad_ptrs_dev``, and ``close()``."""

    def __init__(
        self,
        *,
        local_va: int,
        multicast_va: int,
        alloc_size: int,
        cu_dev: int,
        mc_handle: int,
        phys_handle: int,
        sig_tensor: torch.Tensor,
        sig_mem: Any,
        libcuda: Any,
        bound: bool = True,
    ) -> None:
        self.has_multicast_support = True
        self.alloc_path = "driver_fd"
        self.local_ptr = local_va
        self.multicast_ptr = multicast_va
        self.signal_pad_ptrs_dev = int(sig_mem.signal_pad_ptrs_dev)
        self._alloc_size = alloc_size
        self._cu_dev = cu_dev
        self._mc_handle = mc_handle
        self._phys_handle = phys_handle
        self._sig_tensor: torch.Tensor | None = sig_tensor
        self._sig_mem: Any = sig_mem
        self._libcuda = libcuda
        self._bound = bound
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        lib = self._libcuda
        if self.multicast_ptr:
            _cu_check(lib.cuMemUnmap(self.multicast_ptr, self._alloc_size), "cuMemUnmap")
            _cu_check(lib.cuMemAddressFree(self.multicast_ptr, self._alloc_size), "cuMemAddressFree")
        if self.local_ptr:
            _cu_check(lib.cuMemUnmap(self.local_ptr, self._alloc_size), "cuMemUnmap")
            _cu_check(lib.cuMemAddressFree(self.local_ptr, self._alloc_size), "cuMemAddressFree")
        if self._mc_handle:
            if self._bound:
                _cu_check(lib.cuMulticastUnbind(self._mc_handle, self._cu_dev, 0, self._alloc_size), "cuMulticastUnbind")
            _cu_check(lib.cuMemRelease(self._mc_handle), "cuMemRelease")
        if self._phys_handle:
            _cu_check(lib.cuMemRelease(self._phys_handle), "cuMemRelease")
        self._closed = True
        self.local_ptr = 0
        self.multicast_ptr = 0
        self._mc_handle = 0
        self._phys_handle = 0
        self._bound = False
        self._sig_mem = None
        self._sig_tensor = None

    def __del__(self) -> None:
        self.close()


def _cleanup_partial_handles(
    lib: Any,
    *,
    mc_va: int,
    local_va: int,
    mc_handle: int,
    phys_handle: int,
    cu_dev: int,
    alloc_size: int,
    bound: bool,
) -> None:
    try:
        if mc_va:
            lib.cuMemUnmap(mc_va, alloc_size)
            lib.cuMemAddressFree(mc_va, alloc_size)
        if local_va:
            lib.cuMemUnmap(local_va, alloc_size)
            lib.cuMemAddressFree(local_va, alloc_size)
        if mc_handle:
            if bound:
                lib.cuMulticastUnbind(mc_handle, cu_dev, 0, alloc_size)
            lib.cuMemRelease(mc_handle)
        if phys_handle:
            lib.cuMemRelease(phys_handle)
    except Exception:
        pass


def _wrap_zero_copy_staging(
    local_va: int,
    req_bytes: int,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    raw_u8 = torch.as_tensor(_CudaArrayView(local_va, req_bytes), device=device)
    staging_view = raw_u8.view(dtype).view(*shape)
    if staging_view.data_ptr() != local_va:
        raise RuntimeError("Zero-copy CUDA VA tensor view unexpectedly copied")
    return staging_view


def alloc_nv18_multicast_staging(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    pg: dist.ProcessGroup,
    device: torch.device,
) -> tuple[torch.Tensor, Any]:
    """Allocate a TP-group symmetric buffer with a valid hardware NV18 ``multicast_ptr``.

    Tries PyTorch's native ``symm.empty`` + ``symm.rendezvous`` first. If any rank lacks a
    non-zero ``multicast_ptr`` (e.g. ``CUDA_VISIBLE_DEVICES=<single_gpu>`` per worker with
    ``TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES=1``), all ranks fall back together to direct
    CUDA driver ``cuMulticastCreate`` + POSIX FD exchange over Unix ``SCM_RIGHTS``.

    Every phase runs ``all_ranks_ok(pg, ...)`` so if any single rank fails, all ranks release
    partial handles and raise together without hanging.
    """
    # Phase 0a: local PyTorch symm.empty() consensus BEFORE any rank enters symm.rendezvous().
    staging: torch.Tensor | None = None
    mem: Any = None
    try:
        with torch.inference_mode(False):
            staging = symm.empty(*shape, dtype=dtype, device=device)
    except Exception:
        staging = None

    fast_ok = False
    if all_ranks_ok(pg, staging is not None and bool(staging.data_ptr())):
        assert staging is not None
        try:
            with torch.inference_mode(False):
                mem = symm.rendezvous(staging, pg)
            fast_ok = bool(
                mem is not None
                and mem.has_multicast_support
                and mem.multicast_ptr
                and getattr(mem, "signal_pad_ptrs_dev", 0)
                and staging.data_ptr()
            )
        except Exception:
            fast_ok = False

    if all_ranks_ok(pg, fast_ok):
        assert staging is not None and mem is not None
        return staging, mem

    # Release any non-multicast or partial PyTorch staging allocation before direct driver path.
    mem = None
    staging = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    world = int(pg.size())
    rank = int(pg.rank())
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    req_bytes = max(1, math.prod(shape) * elem_bytes)

    # Phase 1a: local 64B signal-pad allocation consensus BEFORE any rank enters symm.rendezvous().
    sig_tensor: torch.Tensor | None = None
    sig_alloc_err: Exception | None = None
    try:
        with torch.inference_mode(False):
            sig_tensor = symm.empty(64, dtype=torch.uint8, device=device)
    except Exception as exc:
        sig_tensor = None
        sig_alloc_err = exc

    if not all_ranks_ok(pg, sig_tensor is not None):
        sig_tensor = None
        if sig_alloc_err is not None:
            raise sig_alloc_err
        raise RuntimeError("NV18 multicast phase 1a (signal pad symm.empty) failed on a peer rank")

    assert sig_tensor is not None

    # Phase 1b: signal pad rendezvous + CUDA device + multicast granularity.
    sig_mem: Any = None
    lib: Any = None
    cu_dev = ctypes.c_int(-1)
    gval = 1
    alloc_size = req_bytes
    prop_mc = _CUmulticastObjectProp(world, req_bytes, _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)
    phase1_err: Exception | None = None
    try:
        with torch.inference_mode(False):
            sig_mem = symm.rendezvous(sig_tensor, pg)
        if sig_mem is None or not getattr(sig_mem, "signal_pad_ptrs_dev", 0):
            raise RuntimeError("Symmetric signal_pad_ptrs_dev unavailable on this ProcessGroup")
        lib = _get_libcuda()
        with torch.cuda.device(device):
            _ = torch.empty(1, dtype=torch.uint8, device=device)
            _cu_check(lib.cuCtxGetDevice(ctypes.byref(cu_dev)), "cuCtxGetDevice")
            gran = ctypes.c_size_t()
            _cu_check(
                lib.cuMulticastGetGranularity(
                    ctypes.byref(gran), ctypes.byref(prop_mc), _CU_MULTICAST_GRANULARITY_MINIMUM
                ),
                "cuMulticastGetGranularity",
            )
            gval = max(int(gran.value), 1)
            alloc_size = ((req_bytes + gval - 1) // gval) * gval
            prop_mc.size = alloc_size
    except Exception as exc:
        phase1_err = exc

    if not all_ranks_ok(pg, phase1_err is None):
        sig_mem = None
        sig_tensor = None
        if phase1_err is not None:
            raise phase1_err
        raise RuntimeError("NV18 multicast phase 1b (signal pad / granularity) failed on a peer rank")

    assert lib is not None and sig_tensor is not None and sig_mem is not None

    with torch.cuda.device(device):
        # Exchange unique local Unix socket path from rank 0 so multiple TP4 engines on the same
        # host (e.g. P0 on GPUs 0-3 and P1 on GPUs 4-7) never collide.
        seq = token_hex(6)
        sock_box: list[str] = [
            os.path.join(tempfile.gettempdir(), f"rsinfer_nv18_mc_{os.getpid()}_{seq}.sock")
            if rank == 0
            else ""
        ]
        dist.broadcast_object_list(sock_box, src=dist.get_global_rank(pg, 0), group=pg)
        sock_path = sock_box[0]

        mc_handle = ctypes.c_ulonglong(0)
        phys_handle = ctypes.c_ulonglong(0)
        local_va = ctypes.c_ulonglong(0)
        mc_va = ctypes.c_ulonglong(0)
        bound = False
        srv: socket.socket | None = None
        export_fd = ctypes.c_int(-1)

        # Phase 2: rank 0 creates multicast object, exports POSIX FD, and binds Unix socket.
        phase2_err: Exception | None = None
        if rank == 0:
            try:
                try:
                    os.unlink(sock_path)
                except FileNotFoundError:
                    pass
                _cu_check(
                    lib.cuMulticastCreate(ctypes.byref(mc_handle), ctypes.byref(prop_mc)),
                    "cuMulticastCreate",
                )
                _cu_check(
                    lib.cuMemExportToShareableHandle(
                        ctypes.byref(export_fd),
                        mc_handle,
                        _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                        0,
                    ),
                    "cuMemExportToShareableHandle",
                )
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.settimeout(_SOCK_TIMEOUT_S)
                srv.bind(sock_path)
                srv.listen(world)
            except Exception as exc:
                phase2_err = exc

        if not all_ranks_ok(pg, phase2_err is None):
            if srv is not None:
                srv.close()
            if export_fd.value >= 0:
                os.close(export_fd.value)
            if rank == 0:
                try:
                    os.unlink(sock_path)
                except FileNotFoundError:
                    pass
            _cleanup_partial_handles(
                lib,
                mc_va=0,
                local_va=0,
                mc_handle=int(mc_handle.value),
                phys_handle=0,
                cu_dev=int(cu_dev.value),
                alloc_size=alloc_size,
                bound=False,
            )
            if phase2_err is not None:
                raise phase2_err
            raise RuntimeError("NV18 multicast phase 2 (rank 0 create/export) failed on a peer rank")

        # Phase 3: exchange POSIX FD over Unix SCM_RIGHTS, import handle, and add each rank's GPU.
        phase3_err: Exception | None = None
        try:
            if rank == 0:
                assert srv is not None
                try:
                    for _ in range(world - 1):
                        conn, _ = srv.accept()
                        try:
                            conn.sendmsg(
                                [b"M"],
                                [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", export_fd.value))],
                            )
                        finally:
                            conn.close()
                finally:
                    srv.close()
                    srv = None
                    if export_fd.value >= 0:
                        os.close(export_fd.value)
                        export_fd.value = -1
                    try:
                        os.unlink(sock_path)
                    except FileNotFoundError:
                        pass
            else:
                cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                cli.settimeout(_SOCK_TIMEOUT_S)
                try:
                    cli.connect(sock_path)
                    _, ancdata, _, _ = cli.recvmsg(1, socket.CMSG_SPACE(4))
                finally:
                    cli.close()
                fd_val = -1
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        fd_val = struct.unpack("i", cmsg_data[:4])[0]
                        break
                if fd_val < 0:
                    raise RuntimeError("Failed to receive NV18 multicast POSIX FD from rank 0")
                try:
                    _cu_check(
                        lib.cuMemImportFromShareableHandle(
                            ctypes.byref(mc_handle),
                            ctypes.c_void_p(fd_val),
                            _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                        ),
                        "cuMemImportFromShareableHandle",
                    )
                finally:
                    os.close(fd_val)

            _cu_check(lib.cuMulticastAddDevice(mc_handle, cu_dev), "cuMulticastAddDevice")
        except Exception as exc:
            phase3_err = exc
            if srv is not None:
                srv.close()
            if export_fd.value >= 0:
                os.close(export_fd.value)

        if not all_ranks_ok(pg, phase3_err is None):
            _cleanup_partial_handles(
                lib,
                mc_va=0,
                local_va=0,
                mc_handle=int(mc_handle.value),
                phys_handle=0,
                cu_dev=int(cu_dev.value),
                alloc_size=alloc_size,
                bound=False,
            )
            if phase3_err is not None:
                raise phase3_err
            raise RuntimeError("NV18 multicast phase 3 (FD import / AddDevice) failed on a peer rank")

        # Phase 4: allocate physical memory, bind to multicast object, map VAs, and wrap zero-copy view.
        phase4_err: Exception | None = None
        staging_view: torch.Tensor | None = None
        try:
            phys_prop = _CUmemAllocationProp()
            phys_prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
            phys_prop.requestedHandleTypes = _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            phys_prop.location_type = _CU_MEM_LOCATION_TYPE_DEVICE
            phys_prop.location_id = cu_dev.value
            _cu_check(
                lib.cuMemCreate(ctypes.byref(phys_handle), alloc_size, ctypes.byref(phys_prop), 0),
                "cuMemCreate",
            )
            _cu_check(
                lib.cuMulticastBindMem(mc_handle, 0, phys_handle, 0, alloc_size, 0),
                "cuMulticastBindMem",
            )
            bound = True

            _cu_check(
                lib.cuMemAddressReserve(ctypes.byref(local_va), alloc_size, gval, 0, 0),
                "cuMemAddressReserve(local)",
            )
            _cu_check(lib.cuMemMap(local_va, alloc_size, 0, phys_handle, 0), "cuMemMap(local)")
            _cu_check(
                lib.cuMemAddressReserve(ctypes.byref(mc_va), alloc_size, gval, 0, 0),
                "cuMemAddressReserve(mc)",
            )
            _cu_check(lib.cuMemMap(mc_va, alloc_size, 0, mc_handle, 0), "cuMemMap(mc)")

            acc = _CUmemAccessDesc(
                _CU_MEM_LOCATION_TYPE_DEVICE,
                cu_dev.value,
                _CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            )
            _cu_check(
                lib.cuMemSetAccess(local_va, alloc_size, ctypes.byref(acc), 1),
                "cuMemSetAccess(local)",
            )
            _cu_check(
                lib.cuMemSetAccess(mc_va, alloc_size, ctypes.byref(acc), 1),
                "cuMemSetAccess(mc)",
            )
            if not mc_va.value or not local_va.value:
                raise RuntimeError("CUDA driver returned zero VA for NV18 multicast mapping")

            staging_view = _wrap_zero_copy_staging(int(local_va.value), req_bytes, dtype, shape, device)
        except Exception as exc:
            phase4_err = exc

        if not all_ranks_ok(pg, phase4_err is None):
            staging_view = None
            _cleanup_partial_handles(
                lib,
                mc_va=int(mc_va.value),
                local_va=int(local_va.value),
                mc_handle=int(mc_handle.value),
                phys_handle=int(phys_handle.value),
                cu_dev=int(cu_dev.value),
                alloc_size=alloc_size,
                bound=bound,
            )
            if phase4_err is not None:
                raise phase4_err
            raise RuntimeError("NV18 multicast phase 4 (BindMem / Map / View) failed on a peer rank")

        assert staging_view is not None
        nv_mem = Nv18MulticastMem(
            local_va=int(local_va.value),
            multicast_va=int(mc_va.value),
            alloc_size=alloc_size,
            cu_dev=int(cu_dev.value),
            mc_handle=int(mc_handle.value),
            phys_handle=int(phys_handle.value),
            sig_tensor=sig_tensor,
            sig_mem=sig_mem,
            libcuda=lib,
            bound=bound,
        )
        return staging_view, nv_mem
