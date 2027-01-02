# type: ignore
"""CUDA Driver API VMM + NVSwitch Multicast allocator for isolated ``CUDA_VISIBLE_DEVICES`` workers.

PyTorch's ``_symmetric_memory`` disables NVSwitch multicast when every rank sees ``device_idx == 0``
(which is the standard RSInfer worker layout where each process sets ``CUDA_VISIBLE_DEVICES=<rank>``).
This module uses CUDA VMM (``cuMemCreate`` / ``cuMulticastCreate`` / ``cuMulticastAddDevice`` /
``cuMulticastBindMem`` / ``cuMemMap``) with POSIX file descriptor exchange over an ``AF_UNIX``
``SCM_RIGHTS`` socket so every worker gets full hardware NV18 ``multimem.ld_reduce`` / ``multimem.st``
plus direct P2P signal pads for lock-free 8-rank system barriers.
"""

from __future__ import annotations

import array
import ctypes
from contextlib import ExitStack
import os
import socket
import time
import uuid
from typing import Any

import torch
import torch.distributed as dist

_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_HANDLE_TYPE_POSIX_FD = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_MULTICAST_GRANULARITY_RECOMMENDED = 1
_CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_uint16),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


class _CUmulticastObjectProp(ctypes.Structure):
    _fields_ = [
        ("numDevices", ctypes.c_uint32),
        ("size", ctypes.c_size_t),
        ("handleTypes", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
    ]


def _cuda_driver() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuMemCreate.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(_CUmemAllocationProp), ctypes.c_uint64]
    lib.cuMemRelease.argtypes = [ctypes.c_uint64]
    lib.cuMemGetAllocationGranularity.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_CUmemAllocationProp), ctypes.c_int]
    lib.cuMemAddressReserve.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64]
    lib.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemMap.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64]
    lib.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemSetAccess.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t]
    lib.cuMemExportToShareableHandle.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64]
    lib.cuMemImportFromShareableHandle.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_int]
    lib.cuMulticastGetGranularity.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_CUmulticastObjectProp), ctypes.c_int]
    lib.cuMulticastCreate.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(_CUmulticastObjectProp)]
    lib.cuMulticastAddDevice.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.cuMulticastBindMem.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
    lib.cuMulticastUnbind.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
    lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
    return lib


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA Driver API {name} failed with error {rc}")


def _send_fds(sock: socket.socket, fds: list[int]) -> None:
    sock.sendmsg([b"FD"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])


def _recv_fds(sock: socket.socket, count: int) -> list[int]:
    fds = array.array("i")
    _, anc, _, _ = sock.recvmsg(16, socket.CMSG_LEN(count * fds.itemsize))
    for lvl, typ, data in anc:
        if lvl == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            fds.frombytes(data[: len(data) - (len(data) % fds.itemsize)])
    if len(fds) != count:
        raise RuntimeError(f"Expected {count} FDs over SCM_RIGHTS, got {len(fds)}")
    return list(fds)


def _exchange_fds_allgather(
    my_fds: list[int], rank: int, world: int, dev_group: Any, sock_dir: str, tag: str
) -> list[list[int]]:
    """All-gather POSIX file descriptors across all local ranks via AF_UNIX SCM_RIGHTS.

    Rank 0 hosts a temporary UNIX socket; ranks 1..world-1 connect and send their ``my_fds``;
    rank 0 collects all ranks' FDs (indexed 0..world-1) and sends all peers' FDs back to each rank.
    """
    sock_path = os.path.join(sock_dir, f"nv18_fd_{tag}.sock")
    n_per_rank = len(my_fds)
    all_fds: list[list[int]] = [[] for _ in range(world)]
    all_fds[rank] = list(my_fds)

    if rank == 0:
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(world)
        dist.barrier(group=dev_group)
        conns: dict[int, socket.socket] = {}
        try:
            for _ in range(world - 1):
                conn, _ = srv.accept()
                # Receive 4-byte rank header + n_per_rank FDs
                fds = array.array("i")
                msg, anc, _, _ = conn.recvmsg(4, socket.CMSG_LEN(n_per_rank * fds.itemsize))
                peer_rank = int.from_bytes(msg[:4], "little")
                for lvl, typ, data in anc:
                    if lvl == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
                        fds.frombytes(data[: len(data) - (len(data) % fds.itemsize)])
                if len(fds) != n_per_rank:
                    raise RuntimeError(f"Rank 0 expected {n_per_rank} FDs from rank {peer_rank}, got {len(fds)}")
                all_fds[peer_rank] = list(fds)
                conns[peer_rank] = conn
            # Flatten all_fds for ranks 0..world-1 and send to each peer
            flat = [fd for r in range(world) for fd in all_fds[r]]
            for peer_rank, conn in conns.items():
                _send_fds(conn, flat)
            for peer_rank, conn in conns.items():
                conn.recv(4)  # wait for ack before closing
                conn.close()
        finally:
            srv.close()
            if os.path.exists(sock_path):
                os.unlink(sock_path)
    else:
        dist.barrier(group=dev_group)
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        for _ in range(100):
            try:
                cli.connect(sock_path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.01)
        try:
            cli.sendmsg(
                [rank.to_bytes(4, "little")],
                [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", my_fds))],
            )
            flat = _recv_fds(cli, world * n_per_rank)
            for r in range(world):
                if r != rank:
                    all_fds[r] = flat[r * n_per_rank : (r + 1) * n_per_rank]
                else:
                    # Close duplicated copy of our own FDs received back from rank 0
                    for dup_fd in flat[r * n_per_rank : (r + 1) * n_per_rank]:
                        os.close(dup_fd)
            cli.sendall(b"DONE")
        finally:
            cli.close()

    dist.barrier(group=dev_group)
    return all_fds


def _broadcast_fds_from_rank0(
    fds_rank0: list[int], count: int, rank: int, world: int, dev_group: Any, sock_dir: str, tag: str
) -> list[int]:
    """Broadcast ``count`` POSIX file descriptors from rank 0 to ranks 1..world-1."""
    sock_path = os.path.join(sock_dir, f"nv18_bcast_{tag}.sock")
    if rank == 0:
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(world)
        dist.barrier(group=dev_group)
        conns = []
        try:
            for _ in range(world - 1):
                conn, _ = srv.accept()
                _send_fds(conn, fds_rank0)
                conns.append(conn)
            for conn in conns:
                conn.recv(4)
                conn.close()
        finally:
            srv.close()
            if os.path.exists(sock_path):
                os.unlink(sock_path)
        dist.barrier(group=dev_group)
        return fds_rank0
    else:
        dist.barrier(group=dev_group)
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        for _ in range(100):
            try:
                cli.connect(sock_path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.01)
        try:
            out = _recv_fds(cli, count)
            cli.sendall(b"DONE")
        finally:
            cli.close()
        dist.barrier(group=dev_group)
        return out


class NV18VMMAllocation:
    """Owns physical VMM buffers, NVSwitch multicast mappings, and P2P signal pads."""

    @classmethod
    def lease(cls, ctx: Any, purpose: str, in_bytes: int, out_bytes: int, rank: int, world: int,
              dev_group: Any, device: torch.device, *, sig_bytes: int = 0) -> NV18VMMAllocation:
        index = device.index if device.index is not None else torch.cuda.current_device()
        layout = ("nv18.v1", index, dev_group, rank, world, in_bytes, out_bytes, sig_bytes)

        def create() -> NV18VMMAllocation:
            owner = cls()
            try:
                with ExitStack() as fds:
                    owner._allocate(in_bytes, out_bytes, rank, world, dev_group, device, sig_bytes, fds)
                return owner
            except BaseException:
                owner.close()
                raise

        # Only the mapping survives. Signals are per generation and reset after quiescence.
        mem = ctx.retain(purpose, layout, create, cls.close)
        _check(mem.lib.cuMemsetD8_v2(mem.local_sig_va, 0, 4096), "cuMemsetD8_v2(sig)")
        torch.cuda.synchronize(device)
        dist.barrier(group=dev_group)
        return mem

    def __init__(self) -> None:
        self.lib = _cuda_driver()
        self._undo: list[tuple[str, tuple[int, ...]]] = []

    def _allocate(self, in_bytes: int, out_bytes: int, rank: int, world: int, dev_group: Any,
                  device: torch.device, sig_bytes: int, fds: ExitStack) -> None:
        self.dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        self.rank, self.world = rank, world

        # Ensure CUDA primary context is active on this device
        torch.cuda.set_device(self.dev_idx)
        _ = torch.empty((1,), device=device)

        # Unique rendezvous tag broadcast from rank 0 via dev_group
        tag_t = torch.zeros((16,), dtype=torch.uint8, device=device)
        if rank == 0:
            raw = uuid.uuid4().hex[:16].encode("ascii")
            tag_t.copy_(torch.tensor(list(raw), dtype=torch.uint8, device=device))
        dist.broadcast(tag_t, src=0, group=dev_group)
        tag = bytes(tag_t.cpu().tolist()).decode("ascii")

        loc = _CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, self.dev_idx)
        alloc_prop = _CUmemAllocationProp()
        alloc_prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        alloc_prop.requestedHandleTypes = _CU_MEM_HANDLE_TYPE_POSIX_FD
        alloc_prop.location = loc

        alloc_gran = ctypes.c_size_t(0)
        _check(
            self.lib.cuMemGetAllocationGranularity(
                ctypes.byref(alloc_gran), ctypes.byref(alloc_prop), _CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
            ),
            "cuMemGetAllocationGranularity",
        )

        def _mc_gran(min_sz: int) -> int:
            mp = _CUmulticastObjectProp(world, max(min_sz, alloc_gran.value), _CU_MEM_HANDLE_TYPE_POSIX_FD, 0)
            g = ctypes.c_size_t(0)
            _check(
                self.lib.cuMulticastGetGranularity(ctypes.byref(g), ctypes.byref(mp), _CU_MULTICAST_GRANULARITY_RECOMMENDED),
                "cuMulticastGetGranularity",
            )
            return max(alloc_gran.value, g.value)

        g_in = _mc_gran(in_bytes)
        g_out = _mc_gran(out_bytes)
        self.in_size = ((in_bytes + g_in - 1) // g_in) * g_in
        self.out_size = ((out_bytes + g_out - 1) // g_out) * g_out
        _min_sig = max(int(sig_bytes), alloc_gran.value)
        self.sig_size = ((_min_sig + alloc_gran.value - 1) // alloc_gran.value) * alloc_gran.value

        access = _CUmemAccessDesc(loc, _CU_MEM_ACCESS_FLAGS_PROT_READWRITE)

        def _alloc_phys(sz: int) -> int:
            h = ctypes.c_uint64(0)
            _check(self.lib.cuMemCreate(ctypes.byref(h), sz, ctypes.byref(alloc_prop), 0), "cuMemCreate")
            self._undo.append(("cuMemRelease", (h.value,)))
            return h.value

        def _map_va(handle: int, sz: int, align: int) -> int:
            va = ctypes.c_uint64(0)
            _check(self.lib.cuMemAddressReserve(ctypes.byref(va), sz, align, 0, 0), "cuMemAddressReserve")
            self._undo.append(("cuMemAddressFree", (va.value, sz)))
            _check(self.lib.cuMemMap(va.value, sz, 0, handle, 0), "cuMemMap")
            self._undo.append(("cuMemUnmap", (va.value, sz)))
            _check(self.lib.cuMemSetAccess(va.value, sz, ctypes.byref(access), 1), "cuMemSetAccess")
            return va.value

        phys_in = _alloc_phys(self.in_size)
        phys_out = _alloc_phys(self.out_size)
        phys_sig = _alloc_phys(self.sig_size)
        self.local_in_va = _map_va(phys_in, self.in_size, g_in)
        self.local_out_va = _map_va(phys_out, self.out_size, g_out)
        self.local_sig_va = _map_va(phys_sig, self.sig_size, alloc_gran.value)

        def multicast(size: int) -> tuple[int, int]:
            handle, fd = ctypes.c_uint64(), ctypes.c_int(-1)
            prop = _CUmulticastObjectProp(world, size, _CU_MEM_HANDLE_TYPE_POSIX_FD, 0)
            _check(self.lib.cuMulticastCreate(ctypes.byref(handle), ctypes.byref(prop)), "cuMulticastCreate")
            self._undo.append(("cuMemRelease", (handle.value,)))
            _check(self.lib.cuMemExportToShareableHandle(ctypes.byref(fd), handle,
                                                       _CU_MEM_HANDLE_TYPE_POSIX_FD, 0), "export multicast")
            fds.callback(os.close, fd.value)
            return handle.value, fd.value

        def import_fd(fd: int) -> int:
            handle = ctypes.c_uint64()
            _check(self.lib.cuMemImportFromShareableHandle(ctypes.byref(handle), ctypes.c_void_p(fd),
                                                         _CU_MEM_HANDLE_TYPE_POSIX_FD), "import memory")
            self._undo.append(("cuMemRelease", (handle.value,)))
            return handle.value

        exported: list[int] = []
        if rank == 0:
            mc_in_val, fd_in = multicast(self.in_size)
            mc_out_val, fd_out = multicast(self.out_size)
            exported = [fd_in, fd_out]
        received = _broadcast_fds_from_rank0(exported, 2, rank, world, dev_group, "/tmp", tag)
        if rank != 0:
            for fd in received:
                fds.callback(os.close, fd)
            mc_in_val, mc_out_val = map(import_fd, received)

        # 3. Every rank adds its device to both multicast objects, barrier, then binds its physical memory!
        _check(self.lib.cuMulticastAddDevice(mc_in_val, self.dev_idx), "cuMulticastAddDevice(in)")
        _check(self.lib.cuMulticastAddDevice(mc_out_val, self.dev_idx), "cuMulticastAddDevice(out)")
        dist.barrier(group=dev_group)

        for mc, physical, size in ((mc_in_val, phys_in, self.in_size), (mc_out_val, phys_out, self.out_size)):
            _check(self.lib.cuMulticastBindMem(mc, 0, physical, 0, size, 0), "cuMulticastBindMem")
            self._undo.append(("cuMulticastUnbind", (mc, self.dev_idx, 0, size)))
        dist.barrier(group=dev_group)

        self.mc_in_va = _map_va(mc_in_val, self.in_size, g_in)
        self.mc_out_va = _map_va(mc_out_val, self.out_size, g_out)

        # 4. All-gather every rank's signal pad FD so every GPU has direct P2P pointers to all 8 signal pads
        my_sig_fd = ctypes.c_int(-1)
        _check(self.lib.cuMemExportToShareableHandle(ctypes.byref(my_sig_fd), phys_sig, _CU_MEM_HANDLE_TYPE_POSIX_FD, 0), "export sig")
        fds.callback(os.close, my_sig_fd.value)
        all_sig_fds = _exchange_fds_allgather([my_sig_fd.value], rank, world, dev_group, "/tmp", tag)
        for peer, (fd,) in enumerate(all_sig_fds):
            if peer != rank:
                fds.callback(os.close, fd)
        sig_vas = [self.local_sig_va if i == rank else _map_va(import_fd(fd), self.sig_size, alloc_gran.value)
                   for i, (fd,) in enumerate(all_sig_fds)]
        self.sig_ptrs_tensor = torch.tensor(sig_vas, dtype=torch.int64, device=device)

    def close(self) -> None:
        while self._undo:
            op, args = self._undo[-1]
            _check(getattr(self.lib, op)(*args), op)
            self._undo.pop()
