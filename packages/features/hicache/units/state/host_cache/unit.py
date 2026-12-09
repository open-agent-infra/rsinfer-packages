"""``state.host_cache``: the worker's host tier of the prefix cache (L2), and its client of the shared
store (L3, Mooncake Store), as ``state.host_cache@1`` (doc/specs/2026-11-27-hicache.md).

A state unit that needs only the weights: a reload of anything that computes (models, layers,
kernels, plans, the executor) or schedules keeps what the host memory holds and the store's client
with its registered memory. ``executors.pytorch`` attaches the state stores and detaches them when it
goes; the scheduler host's ledger (``core.state.alloc``) sends the commands, on this process's reader
``hicache``, and gets the answers on its reader ``hicache.<rank>``.

Off (``hicache.capacity_bytes`` 0) or asleep (``holder.sleep``), it provides a cache that does nothing.
"""

from __future__ import annotations

from typing import Any

import msgspec

from core.common.ids import ProcId
from core.contracts.cache import COMMANDS, replies

from .cache_service import DisabledHostCache, HostCacheService, Settings
from .mooncake_store import L3Settings, MooncakeL3Store

STORAGES = ("", "mooncake")


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        capacity = config["hicache.capacity_bytes"]
        if capacity < 0:
            raise ValueError(f"hicache.capacity_bytes = {capacity} must be 0 (off) or positive")
        if not capacity or config["holder.sleep"]:
            ctx.provide("state.host_cache@1", DisabledHostCache())
            return
        storage = config["hicache.storage"]
        if storage not in STORAGES:
            raise ValueError(f"hicache.storage = {storage!r}: one of {list(STORAGES)}")
        ratio = config["hicache.direct_slot_ratio"]
        if not 0 < ratio < 1:
            raise ValueError(f"hicache.direct_slot_ratio = {ratio} must be between 0 and 1")
        l3 = None
        if storage == "mooncake":
            if not config["hicache.mooncake_master"]:
                raise ValueError("hicache.storage = mooncake needs hicache.mooncake_master (host:port)")
            l3 = MooncakeL3Store(L3Settings(
                config["hicache.mooncake_master"], config["hicache.mooncake_metadata_server"],
                config["hicache.mooncake_protocol"], config["hicache.mooncake_device"],
                config["hicache.mooncake_local_hostname"], config["hicache.mooncake_segment_bytes"],
                config["hicache.mooncake_buffer_bytes"], config["hicache.mooncake_retry_s"]))
        scheduler = msgspec.convert(config["worker.scheduler"], ProcId)
        streams = ctx.get("proc.streams@1")
        if streams is None:
            raise RuntimeError("the host cache talks to the scheduler host over proc.streams@1, which this process lacks")
        rank = ctx.instance.proc.index
        service = HostCacheService(Settings(capacity, ratio, config["hicache.namespace"], config["hicache.io_threads"]),
                                   ctx.use("state.weights@1"), streams.reader(COMMANDS, scheduler.host),
                                   streams.writer(scheduler, replies(rank)), l3=l3)
        ctx.effect(lambda: service.close, label="host cache")
        ctx.provide("state.host_cache@1", service)
