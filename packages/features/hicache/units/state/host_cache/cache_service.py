"""The host cache's service in a worker (``state.host_cache@1``): commands from the scheduler host in,
copies and transfers started, answers out (doc/specs/2026-11-27-hicache.md).

Everything below runs on the worker loop's thread, from ``poll``, except the shared store's calls,
which run on a few I/O threads (``hicache.io_threads``; publishes on one of their own, in order):
``poll`` takes the commands that arrived,
starts their copies on the copy stream or their transfers on the I/O threads, finishes those that are
done, and writes the answers, without waiting for any of it. So a step never waits for the cache.

- ``backup``: the checkpoint's pages the index lacks and its slot state go to host slots
  (device -> host); once there it enters the index, the answer goes out, and with a shared store it is
  published from the same host slots on an I/O thread.
- ``restore``: from host slots into the device items the scheduler reserved (host -> device).
- ``fetch_restore``: what the index lacks is read from the shared store into host slots first.
- ``probe_remote``: which checkpoints the shared store has.

The content version (``Reply.identity``) is new whenever what the index held is gone: a new instance,
other weights (``state.weights@1``'s version, also after a refit) or another layout of the stores.
"""

from __future__ import annotations

import concurrent.futures
import sys
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import msgspec
import torch

from core.contracts.cache import Command, Reply
from core.contracts.state import StateDecl

from .copies import Copies, Copy, Job
from .direct_pool import DirectPool
from .host_cache import HostIndex, Reservation
from .layout import Layout, layouts, rows
from .mooncake_store import META_VERSION, CheckpointMeta, MooncakeL3Store, Prefix

ANSWERED = 4096
"""Answers kept for commands sent again."""
STATS_EVERY_S = 60.0


class Reader(Protocol):
    def read(self, timeout: float | None = None) -> bytes | None: ...


class Writer(Protocol):
    def write(self, data: bytes, timeout: float | None = None) -> bool: ...


@dataclass(frozen=True)
class Settings:
    capacity_bytes: int
    """Host memory for both pools."""
    slot_ratio: float
    """The part of it for slot states; the rest holds KV pages."""
    namespace: str
    io_threads: int = 2
    commands_per_poll: int = 64


@dataclass
class Attached:
    stores: Mapping[str, Any]
    pages: Layout
    slots: Layout
    page_views: list[torch.Tensor]
    slot_views: list[torch.Tensor]
    copies: Copies
    synchronize: Callable[[], None]


@dataclass
class Pending:
    """A command being carried out."""

    command: Command
    copy: Copy | None = None
    io: Future[Any] | None = None
    reservation: Reservation | None = None
    pinned: tuple[list[int], list[int]] = ([], [])
    """Page and state slots pinned for it."""
    stage: str = ""
    then: Callable[[Pending], None] | None = None
    extra: dict[str, Any] = field(default_factory=dict[str, Any])
    epoch: str = ""
    """The cache's content version when it started: a result from an earlier one is not used."""
    index: HostIndex | None = None
    """The index ``reservation`` is from."""


def _note(text: str) -> None:
    print(f"state.host_cache: {text}", file=sys.stderr, flush=True)


class HostCacheService:
    def __init__(self, settings: Settings, weights: Any, commands: Reader, replies: Writer, *,
                 l3: MooncakeL3Store | None = None) -> None:
        self.settings, self.weights, self.commands, self.replies, self.l3 = settings, weights, commands, replies, l3
        self.epoch = uuid.uuid4().hex[:12]
        self.weights_version = ""
        self.attached: Attached | None = None
        self.page_pool: DirectPool | None = None
        self.state_pool: DirectPool | None = None
        self.index: HostIndex | None = None
        self.pending: list[Pending] = []
        self.outbox: deque[bytes] = deque()
        self.active: set[int] = set()
        self.answered: OrderedDict[int, bytes] = OrderedDict()
        self.io = ThreadPoolExecutor(max_workers=max(1, settings.io_threads), thread_name_prefix="hicache-io")
        self.publisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hicache-publish")
        """Publishes in the order of the backups: a checkpoint finds the pages it shares with the one before
        it already stored, rather than storing them alongside."""
        self.publishing: list[tuple[Future[bool], list[int], list[int]]] = []
        self.stats = {"backups": 0, "restores": 0, "fetches": 0, "published": 0, "misses": 0}
        self.reported: dict[str, int] = dict(self.stats)
        self.reported_at = 0.0
        self._check_weights()
        if l3 is not None:
            self.io.submit(l3.connect)

    @property
    def identity(self) -> str:
        return self.epoch

    # ------------------------------------------------------------------ stores

    def attach_stores(self, stores: Mapping[str, Any], states: Sequence[StateDecl],
                      synchronize: Callable[[], None]) -> Callable[[], None]:
        pages, slots = layouts(stores, states)
        if self.l3 is not None and self.l3.settings.buffer_bytes < slots.item_bytes:
            raise ValueError(f"hicache.mooncake_buffer_bytes = {self.l3.settings.buffer_bytes} is less than one slot "
                             f"state ({slots.item_bytes} bytes)")
        page_views = [rows(stores[pages.kind], s.layer, s.name) for s in pages.segments]
        slot_views = [rows(stores[slots.kind], s.layer, s.name) for s in slots.segments]
        device = page_views[0].device
        if self.page_pool is None or self.state_pool is None or self.page_pool.layout != pages \
                or self.state_pool.layout != slots:
            self.attached = None
            self._settle_io()  # nothing may read or write the old slots once they go
            self._new_pools(pages, slots, pin=device.type == "cuda")
        mine = self.attached = Attached(stores, pages, slots, page_views, slot_views, Copies(device), synchronize)

        def detach() -> None:
            if self.attached is not mine:
                return  # another executor attached since: its stores stay
            self.quiesce()
            self._finish_copies()
            self.attached = None
        return detach

    def _new_pools(self, pages: Layout, slots: Layout, *, pin: bool) -> None:
        held = (self.index is not None and bool(self.index.entries)) or bool(self.pending)
        self._free_pools()
        total = self.settings.capacity_bytes
        state_bytes = int(total * self.settings.slot_ratio)
        state_count, page_count = state_bytes // slots.item_bytes, (total - state_bytes) // pages.item_bytes
        if state_count < 1 or page_count < 1:
            raise ValueError(f"hicache.capacity_bytes = {total} holds {page_count} pages of {pages.item_bytes} bytes "
                             f"and {state_count} slot states of {slots.item_bytes} bytes (hicache.direct_slot_ratio = "
                             f"{self.settings.slot_ratio}): at least one of each")
        self.page_pool = DirectPool(pages, page_count, pin=pin)
        self.state_pool = DirectPool(slots, state_count, pin=pin)
        if held:
            self.epoch = uuid.uuid4().hex[:12]  # what it held is gone
        self.index = HostIndex(self.page_pool, self.state_pool)
        if self.l3 is not None:
            for pool in (self.page_pool, self.state_pool):
                self.l3.register(pool.slab.data_ptr(), pool.nbytes)
        _note(f"{page_count} KV pages ({pages.item_bytes} bytes each) and {state_count} slot states "
              f"({slots.item_bytes} bytes each) in host memory{', pinned' if pin else ''}")

    def _free_pools(self) -> None:
        for pool in (self.page_pool, self.state_pool):
            if pool is not None and self.l3 is not None:
                self.l3.unregister(pool.slab.data_ptr())
        self.page_pool = self.state_pool = None
        self.index = None

    # ------------------------------------------------------------------ the loop

    def poll(self) -> None:
        self._check_weights()
        for _ in range(self.settings.commands_per_poll):
            raw = self.commands.read(timeout=0)
            if raw is None:
                break
            self._take(raw)
        self._advance()
        self._flush()
        self._report()

    def _report(self) -> None:
        """A line of counts at most every ``STATS_EVERY_S``, when they changed."""
        now = time.monotonic()
        if now < self.reported_at + STATS_EVERY_S or self.stats == self.reported:
            return
        self.reported_at, self.reported = now, dict(self.stats)
        held = len(self.index.entries) if self.index is not None else 0
        _note(", ".join(f"{k} {v}" for k, v in self.stats.items()) + f"; {held} checkpoints in host memory")

    def quiesce(self) -> None:
        if self.attached is not None:
            self.attached.copies.synchronize()

    def close(self) -> None:
        if self.attached is not None:
            self.quiesce()
        self.attached = None  # what finishes from here on starts no copy into the slots about to be freed
        if self.l3 is not None:
            # Before waiting for the I/O threads: it waits for the store calls in flight, and from then on a
            # connection still warming up gives up and calls not started yet are misses.
            self.l3.close()
        self.io.shutdown(wait=True)
        self.publisher.shutdown(wait=True)
        self._settle_io()
        self._free_pools()

    def _settle_io(self) -> None:
        """Wait for every transfer on the I/O threads, and finish what they were for."""
        futures = [p.io for p in self.pending if p.io is not None] + [f for f, _, _ in self.publishing]
        concurrent.futures.wait(futures)
        self._advance()
        self._flush()

    def _check_weights(self) -> None:
        """Other weights: what the host cache holds and what is on its way into it are of the old ones. The
        content version changes, so the old results are not used (``_stale``), and the index starts over:
        pages still referenced by those reservations stay out of it (page hashes name tokens, not weights)."""
        version = str(self.weights.version)
        if version == self.weights_version:
            return
        if self.weights_version or self.pending or (self.index is not None and self.index.entries):
            _note(f"weights {version or 'unloaded'} (were {self.weights_version}): the host cache starts over")
            self.epoch = uuid.uuid4().hex[:12]
            if self.index is not None and self.page_pool is not None and self.state_pool is not None:
                self.index.clear()
                self.index = HostIndex(self.page_pool, self.state_pool)
        self.weights_version = version

    def _start(self, command: Command, **fields: Any) -> None:
        self.pending.append(Pending(command, epoch=self.epoch, index=self.index, **fields))

    def _stale(self, p: Pending) -> bool:
        """Started before the content version changed: give back what it held and answer it as not done."""
        if p.epoch == self.epoch:
            return False
        self._give_back(p)
        self._answer(p.command, False, error="the weights or the layout changed meanwhile")
        return True

    def _give_back(self, p: Pending) -> None:
        if p.index is not None:  # the pools it started on: after a re-layout, not the current ones
            p.index.pages.unpin(p.pinned[0])
            p.index.states.unpin(p.pinned[1])
        else:
            self._unpin(*p.pinned)
        p.pinned = ([], [])
        if p.reservation is not None and p.index is not None:
            p.index.cancel(p.reservation)
        p.reservation = None

    # ------------------------------------------------------------------ commands

    def _take(self, raw: bytes) -> None:
        try:
            command = msgspec.msgpack.decode(raw, type=Command)
        except Exception as e:  # noqa: BLE001 - a bad record is dropped
            _note(f"command dropped: {type(e).__name__}: {e}")
            return
        if command.request_id in self.active:
            return
        if command.request_id in self.answered:
            self.outbox.append(self.answered[command.request_id])
            return
        self.active.add(command.request_id)
        try:
            handler = getattr(self, f"_on_{command.operation}")
            handler(command)
        except Exception as e:  # noqa: BLE001 - this command fails, the cache goes on
            _note(f"{command.operation} {command.key[:16]} failed: {type(e).__name__}: {e}")
            self._answer(command, False, error=f"{type(e).__name__}: {e}")

    def _answer(self, command: Command, ok: bool, *, error: str = "", available: Sequence[bool] = ()) -> None:
        changes, snapshot = self.index.changes(command.after_sequence) if self.index is not None else ([], True)
        first = self.index.first_sequence if self.index is not None else 1
        nxt = self.index.next_sequence if self.index is not None else 1
        reply = Reply(self.identity, ok, command.request_id, changes, snapshot, first, nxt, error, list(available))
        data = msgspec.msgpack.encode(reply)
        self.active.discard(command.request_id)
        self.answered[command.request_id] = data
        while len(self.answered) > ANSWERED:
            self.answered.popitem(last=False)
        self.outbox.append(data)
        if not ok and command.operation in ("restore", "fetch_restore"):
            self.stats["misses"] += 1

    def _flush(self) -> None:
        while self.outbox:
            try:
                if not self.replies.write(self.outbox[0], timeout=0):
                    break
            except TimeoutError:
                break
            self.outbox.popleft()

    def _ready(self, command: Command) -> Attached | None:
        """The stores to copy with, or the command answered as not done."""
        if self.attached is None or self.index is None:
            self._answer(command, False, error="no stores attached")
            return None
        return self.attached

    def _on_status(self, command: Command) -> None:
        self._answer(command, True)

    def _on_contains(self, command: Command) -> None:
        index = self.index
        self._answer(command, True, available=[index is not None and k in index.entries for k in command.keys])

    def _on_remove(self, command: Command) -> None:
        if self.index is not None:
            for key in command.keys:
                self.index.drop(key)
        self._answer(command, True)

    def _on_clear(self, command: Command) -> None:
        if self.index is not None:
            self.index.clear()
        self._answer(command, True)

    def _items(self, command: Command, at: Attached, pages: int) -> tuple[list[int], int]:
        page_items = command.items.get(at.pages.kind, [])
        slot_items = command.items.get(at.slots.kind, [])
        if len(page_items) != pages or len(slot_items) != 1:
            raise ValueError(f"{len(page_items)} {at.pages.kind} items for {pages} pages and {len(slot_items)} "
                             f"{at.slots.kind} items for one slot state")
        return page_items, slot_items[0]

    def _on_backup(self, command: Command) -> None:
        at = self._ready(command)
        if at is None:
            return
        index = self.index
        assert index is not None and self.page_pool is not None and self.state_pool is not None
        hashes = command.block_hashes
        if not hashes or hashes[-1].hex() != command.key:
            raise ValueError("a checkpoint's key is its last page's hash")
        page_items, slot_item = self._items(command, at, len(hashes))
        if command.identity != self.identity:  # sent to an earlier cache: its items may hold anything now
            self._answer(command, False, error=f"planned against {command.identity}, this cache is {self.identity}")
            return
        if index.get(command.key) is not None:
            self._answer(command, True)
            return
        r = index.reserve(hashes)
        if r is None:
            self._answer(command, False, error="no room in the host cache: every slot is in use")
            return
        copy = at.copies.to_host([Job(at.page_views, [page_items[i] for i in r.missing], self.page_pool, r.page_slots),
                                  Job(at.slot_views, [slot_item], self.state_pool, [r.state_slot])])
        self._start(command, copy=copy, reservation=r, stage="copy", then=self._backed_up)

    def _backed_up(self, p: Pending) -> None:
        if self._stale(p):
            return
        index, r = self.index, p.reservation
        assert index is not None and r is not None
        index.add(p.command.key, r)
        p.reservation = None
        self.stats["backups"] += 1
        self._answer(p.command, True)
        if self.l3 is not None:
            self._publish(p.command.key)

    def _on_restore(self, command: Command) -> None:
        at = self._ready(command)
        if at is None:
            return
        if command.identity != self.identity:
            self._answer(command, False, error=f"planned against {command.identity}, this cache is {self.identity}")
            return
        self._restore_from_index(command, at)

    def _restore_from_index(self, command: Command, at: Attached) -> bool:
        index, pages, states = self.index, self.page_pool, self.state_pool
        assert index is not None and pages is not None and states is not None
        entry = index.get(command.key)
        off, want = command.kv_offset, command.block_hashes
        page_slots = index.slots_of(want[off:]) if entry is not None and list(entry.hashes) == want else None
        if entry is None or page_slots is None:
            if command.operation == "restore":
                self._answer(command, False, error="not in the host cache (evicted?)")
            return False
        page_items, slot_item = self._items(command, at, len(want) - off)
        self._pin(page_slots, [entry.slot])
        copy = at.copies.to_device([Job(at.page_views, page_items, pages, page_slots),
                                    Job(at.slot_views, [slot_item], states, [entry.slot])])
        self._start(command, copy=copy, pinned=(page_slots, [entry.slot]), stage="copy", then=self._restored)
        return True

    def _restored(self, p: Pending) -> None:
        if self._stale(p):  # the device items hold the old weights' checkpoint: not to be grafted
            return
        self._give_back(p)  # a reservation left is one read for this restore only
        self.stats["restores"] += 1
        self._answer(p.command, True)

    def _on_probe_remote(self, command: Command) -> None:
        if self.l3 is None or self.attached is None:
            self._answer(command, True, available=[False] * len(command.keys))
            return
        future = self.io.submit(self.l3.probe, self._prefix(self.attached), list(command.keys))
        self._start(command, io=future, stage="io", then=self._probed)

    def _probed(self, p: Pending) -> None:
        assert p.io is not None
        if self._stale(p):  # asked under the old weights' keys
            return
        self._answer(p.command, True, available=p.io.result())

    def _on_fetch_restore(self, command: Command) -> None:
        at = self._ready(command)
        if at is None:
            return
        if command.identity != self.identity:
            self._answer(command, False, error=f"planned against {command.identity}, this cache is {self.identity}")
            return
        if self._restore_from_index(command, at):
            return
        if self.l3 is None:
            self._answer(command, False, error="no shared store (hicache.storage)")
            return
        index, pages, states = self.index, self.page_pool, self.state_pool
        assert index is not None and pages is not None and states is not None
        off, want = command.kv_offset, command.block_hashes
        page_items, slot_item = self._items(command, at, len(want) - off)
        # With the device's pages in the index too, the checkpoint read enters it whole.
        have = 0 if index.slots_of(want[:off]) is not None else off
        r = index.reserve(want, have=have)
        if r is None:
            self._answer(command, False, error="no room in the host cache: every slot is in use")
            return
        given = dict(zip(r.missing, r.page_slots, strict=True))
        present = index.slots_of([want[i] for i in range(off, len(want)) if i not in given]) or []
        it = iter(present)
        slots = [given[i] if i in given else next(it) for i in range(off, len(want))]
        self._pin(slots, [r.state_slot])
        targets = [(i, pages.buffers(slot)) for i, slot in given.items()]
        future = self.io.submit(self.l3.get_checkpoint, self._prefix(at), self._meta(at, command.key, want), targets,
                                states.buffers(r.state_slot))
        self._start(command, io=future, reservation=r, pinned=(slots, [r.state_slot]), stage="io",
                    then=self._fetched, extra={"items": (page_items, slot_item)})

    def _fetched(self, p: Pending) -> None:
        at, r = self.attached, p.reservation
        assert p.io is not None and r is not None
        if self._stale(p):
            return
        ok = bool(p.io.result())
        if not ok or at is None or self.index is None or self.page_pool is None or self.state_pool is None:
            self._give_back(p)
            self._answer(p.command, False, error="not in the shared store, or not readable" if not ok
                         else "the stores were detached")
            return
        page_items, slot_item = p.extra["items"]
        if not r.have:  # the slots stay pinned for the copy below, whoever holds them after this
            self.index.add(p.command.key, r)
            p.reservation = None
        self.stats["fetches"] += 1
        p.copy = at.copies.to_device([Job(at.page_views, page_items, self.page_pool, p.pinned[0]),
                                      Job(at.slot_views, [slot_item], self.state_pool, [r.state_slot])])
        p.stage, p.then = "copy", self._restored

    # ------------------------------------------------------------------ the shared store

    def _prefix(self, at: Attached) -> Prefix:
        root = f"rsinfer:v1:{self.settings.namespace}:{_digest(self.weights_version)}"
        return Prefix(root, at.pages.fingerprint, at.slots.fingerprint)

    def _meta(self, at: Attached, key: str, hashes: Sequence[bytes]) -> CheckpointMeta:
        return CheckpointMeta(META_VERSION, self.settings.namespace, key, at.slots.kind, 1, list(hashes),
                              at.pages.fingerprint, at.pages.item_bytes, at.slots.fingerprint, at.slots.item_bytes)

    def _publish(self, key: str) -> None:
        at, index, pages, states, l3 = self.attached, self.index, self.page_pool, self.state_pool, self.l3
        assert index is not None and pages is not None and states is not None and l3 is not None
        entry = index.entries.get(key)
        page_slots = index.slots_of(entry.hashes) if entry is not None else None
        if at is None or entry is None or page_slots is None:
            return
        self._pin(page_slots, [entry.slot])
        future = self.publisher.submit(l3.put_checkpoint, self._prefix(at), self._meta(at, key, entry.hashes),
                                       [pages.buffers(s) for s in page_slots], states.buffers(entry.slot))
        self.publishing.append((future, page_slots, [entry.slot]))

    # ------------------------------------------------------------------ progress

    def _advance(self) -> None:
        still: list[Pending] = []
        for p in self.pending:
            try:
                if p.stage == "copy" and (p.copy is None or p.copy.ready()):
                    self._step(p)
                elif p.stage == "io" and p.io is not None and p.io.done():
                    self._step(p)
            except Exception as e:  # noqa: BLE001 - this command fails, the cache goes on
                _note(f"{p.command.operation} {p.command.key[:16]} failed: {type(e).__name__}: {e}")
                self._give_back(p)
                p.stage = "done"
                self._answer(p.command, False, error=f"{type(e).__name__}: {e}")
            if p.stage not in ("done", ""):
                still.append(p)
        self.pending = still
        done = [x for x in self.publishing if x[0].done()]
        for future, page_slots, state_slots in done:
            self._unpin(page_slots, state_slots)
            if not future.cancelled() and future.exception() is None and future.result():
                self.stats["published"] += 1
        self.publishing = [x for x in self.publishing if not x[0].done()]

    def _step(self, p: Pending) -> None:
        then, p.then, p.stage = p.then, None, "done"
        if then is not None:
            then(p)

    def _finish_copies(self) -> None:
        """After ``quiesce``: every copy is ready, so its command is finished now."""
        self._advance()
        self._flush()

    def _pin(self, page_slots: Sequence[int], state_slots: Sequence[int]) -> None:
        if self.page_pool is not None and self.state_pool is not None:
            self.page_pool.pin(page_slots)
            self.state_pool.pin(state_slots)

    def _unpin(self, page_slots: Sequence[int], state_slots: Sequence[int]) -> None:
        if self.page_pool is not None and self.state_pool is not None:
            self.page_pool.unpin(page_slots)
            self.state_pool.unpin(state_slots)


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:16]


class DisabledHostCache:
    """``hicache.capacity_bytes`` 0, or asleep: nothing to attach, poll or wait for."""

    def attach_stores(self, stores: Mapping[str, Any], states: Sequence[StateDecl],
                      synchronize: Callable[[], None]) -> Callable[[], None]:
        return lambda: None

    def poll(self) -> None:
        pass

    def quiesce(self) -> None:
        pass
