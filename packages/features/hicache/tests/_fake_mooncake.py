"""A stand-in for Mooncake Store's client, ``mooncake.store.MooncakeDistributedStore``: the calls the
host cache makes, on one object table every client of this process shares (as clients of one
``mooncake_master`` share its store), reading and writing memory by address as the real client does
with registered buffers. ``install`` puts it where the host cache imports it from.

It records the calls (``FakeCluster.log``), and can be told to fail: ``fail_setups`` connections,
the next ``fail_puts`` puts, the next ``fail_registers`` buffer registrations, or every call on keys
containing ``broken``; and to hold ``setup`` until ``setup_gate`` is set (a master slow or away).
"""

from __future__ import annotations

import ctypes
import sys
import threading
import types
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeCluster:
    objects: dict[str, bytes] = field(default_factory=dict[str, bytes])
    log: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """(call, key) in order; ``setup`` and ``close`` with the client's hostname."""
    registered: dict[int, set[int]] = field(default_factory=dict[int, set[int]])
    """Client -> the addresses it registered and did not unregister."""
    clients: int = 0
    open: int = 0
    fail_setups: int = 0
    fail_puts: int = 0
    fail_registers: int = 0
    broken: str = "\x00"
    setup_gate: threading.Event | None = None
    """``setup`` waits for it: a master that is slow or away."""
    in_setup: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def puts(self, kind: str) -> list[str]:
        """Keys of objects of ``kind`` (``kv``, ``slot``, ``cpmeta``) written, in order."""
        return [k for call, k in self.log if call == "put" and f":{kind}:" in k]


_cluster = [FakeCluster()]
"""The cluster of the test running: ``install`` puts a fresh one here."""


def cluster() -> FakeCluster:
    return _cluster[0]


class FakeStore:
    def __init__(self) -> None:
        with cluster().lock:
            cluster().clients += 1
            self.id = cluster().clients
        self.closed = self.connected = False

    def _note(self, call: str, key: str = "") -> None:
        with cluster().lock:
            cluster().log.append((call, key))

    def setup(self, local_hostname: str, metadata: str, segment: int, buffer: int, protocol: str, device: str,
              master: str) -> int:
        self._note("setup", local_hostname)
        cluster().in_setup.set()
        gate = cluster().setup_gate
        if gate is not None:
            assert gate.wait(30)
        with cluster().lock:
            if cluster().fail_setups:
                cluster().fail_setups -= 1
                return -1
            cluster().open += 1
            cluster().registered[self.id] = set()
            self.connected = True
        return 0

    def register_buffer(self, ptr: int, size: int) -> int:
        with cluster().lock:
            if cluster().fail_registers:
                cluster().fail_registers -= 1
                return -1
            cluster().registered[self.id].add(ptr)
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        with cluster().lock:
            cluster().registered[self.id].discard(ptr)
        return 0

    def close(self) -> int:
        self._note("close")
        with cluster().lock:
            cluster().open -= self.connected
        self.closed, self.connected = True, False
        return 0

    def is_exist(self, key: str) -> int:
        return int(key in cluster().objects)

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [self.is_exist(k) for k in keys]

    def put(self, key: str, value: bytes) -> int:
        with cluster().lock:
            if cluster().fail_puts or cluster().broken in key:
                cluster().fail_puts = max(0, cluster().fail_puts - 1)
                return -800
            if key in cluster().objects:
                return -704  # OBJECT_ALREADY_EXISTS
            cluster().objects[key] = bytes(value)
            cluster().log.append(("put", key))
        return 0

    def remove(self, key: str, force: bool = False) -> int:
        with cluster().lock:
            return 0 if cluster().objects.pop(key, None) is not None else -704

    def get(self, key: str) -> bytes:
        self._note("get", key)
        return b"" if cluster().broken in key else cluster().objects.get(key, b"")

    def batch_put_from_multi_buffers(self, keys: list[str], ptrs: list[list[int]], sizes: list[list[int]]) -> list[int]:
        return [self.put(k, b"".join(ctypes.string_at(p, n) for p, n in zip(ps, ns, strict=True)))
                for k, ps, ns in zip(keys, ptrs, sizes, strict=True)]

    def batch_get_into_multi_buffers(self, keys: list[str], ptrs: list[list[int]], sizes: list[list[int]]) -> list[int]:
        out: list[int] = []
        for k, ps, ns in zip(keys, ptrs, sizes, strict=True):
            data = self.get(k)
            if not data or len(data) != sum(ns):
                out.append(-704 if not data else -1)
                continue
            at = 0
            for p, n in zip(ps, ns, strict=True):
                ctypes.memmove(p, data[at:at + n], n)
                at += n
            out.append(len(data))
        return out


def install(monkeypatch: Any) -> FakeCluster:
    """A fresh cluster, importable as ``mooncake.store`` for this test."""
    _cluster[0] = FakeCluster()
    package = types.ModuleType("mooncake")
    store = types.ModuleType("mooncake.store")
    setattr(store, "MooncakeDistributedStore", FakeStore)
    setattr(package, "store", store)
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.store", store)
    return _cluster[0]
