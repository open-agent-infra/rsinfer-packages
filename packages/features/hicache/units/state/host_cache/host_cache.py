"""The host cache's index (L2): checkpoints, and the KV pages they share.

A KV page is kept once per block hash, however many checkpoints reference it (SGLang's HiRadixTree
shares host pages along a path the same way). A checkpoint references its pages by hash and keeps
its slot state in a slot of its own. Room is made by evicting the least recently used checkpoints;
a page goes when no checkpoint references it. What left keeps its host slots while a copy or a
transfer still uses them (``DirectPool``).

Every checkpoint that enters or leaves is logged with a sequence number, so the scheduler host keeps
a view of what is here by the changes since the last it saw (``Reply.changes``); the log keeps the
latest ``log_size`` changes, and a view older than that gets a snapshot.

Used on the worker loop's thread only.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass

from core.contracts.cache import Change

from .direct_pool import DirectPool


@dataclass(frozen=True)
class Entry:
    hashes: tuple[bytes, ...]
    slot: int
    """The state pool slot of its slot state."""


@dataclass
class Block:
    slot: int
    refs: int = 0
    """Checkpoints (and reservations for one) that reference it."""


@dataclass(frozen=True)
class Reservation:
    """Room for a checkpoint about to be copied in: slots for its pages from ``have`` on that the index
    does not have (``missing``: their positions) and for its slot state. Pages before ``have`` the
    caller holds elsewhere (on the device): such a reservation is used once and never enters."""

    hashes: tuple[bytes, ...]
    have: int
    missing: tuple[int, ...]
    page_slots: tuple[int, ...]
    state_slot: int

    @property
    def present(self) -> list[bytes]:
        """Its pages the index had when it was made, and references for it."""
        gone = set(self.missing)
        return [h for i, h in enumerate(self.hashes) if i >= self.have and i not in gone]


class HostIndex:
    def __init__(self, pages: DirectPool, states: DirectPool, log_size: int = 1 << 16) -> None:
        self.pages, self.states = pages, states
        self.blocks: dict[bytes, Block] = {}
        self.entries: OrderedDict[str, Entry] = OrderedDict()
        self.log: deque[Change] = deque(maxlen=log_size)
        self.next_sequence = 1
        self.first_sequence = 1
        """The oldest change the log still has, or would have."""

    def get(self, key: str) -> Entry | None:
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        return entry

    def slots_of(self, hashes: Sequence[bytes]) -> list[int] | None:
        """The page slots of ``hashes``, or ``None`` if any is not here."""
        out: list[int] = []
        for h in hashes:
            block = self.blocks.get(h)
            if block is None:
                return None
            out.append(block.slot)
        return out

    def reserve(self, hashes: Sequence[bytes], *, have: int = 0) -> Reservation | None:
        """Slots for checkpoint ``hashes`` beyond what the index has, evicting as needed; ``None`` if
        there is no room even then. The pages it has are referenced at once, so making room cannot
        evict them."""
        present = [h for h in hashes[have:] if h in self.blocks]
        for h in present:
            self.blocks[h].refs += 1
        missing = tuple(i for i in range(have, len(hashes)) if hashes[i] not in self.blocks)
        page_slots: list[int] | None = None
        state: list[int] | None = None
        while True:
            if page_slots is None:
                page_slots = self.pages.take(len(missing))
            if state is None:
                state = self.states.take(1)
            if page_slots is not None and state is not None:
                return Reservation(tuple(hashes), have, missing, tuple(page_slots), state[0])
            if not self._evict_one():
                break
        if page_slots is not None:
            self.pages.give(page_slots)
        if state is not None:
            self.states.give(state)
        self._unref(present)
        return None

    def cancel(self, r: Reservation) -> None:
        """A reservation not entered: its slots back, its references dropped."""
        self.pages.give(r.page_slots)
        self.states.give([r.state_slot])
        self._unref(r.present)

    def add(self, key: str, r: Reservation) -> None:
        """The reserved checkpoint's pages and slot state are copied in: it enters."""
        if r.have:
            raise ValueError("a reservation for part of a checkpoint does not enter the host cache")
        for i, slot in zip(r.missing, r.page_slots, strict=True):
            block = self.blocks.get(r.hashes[i])
            if block is None:
                self.blocks[r.hashes[i]] = Block(slot, 1)
            else:  # another checkpoint copied the same page in meanwhile
                block.refs += 1
                self.pages.give([slot])
        old = self.entries.pop(key, None)
        if old is not None:
            self._release(old)
            self._log(False, key)
        self.entries[key] = Entry(r.hashes, r.state_slot)
        self._log(True, key)

    def drop(self, key: str) -> bool:
        entry = self.entries.pop(key, None)
        if entry is None:
            return False
        self._release(entry)
        self._log(False, key)
        return True

    def clear(self) -> None:
        for key in list(self.entries):
            self.drop(key)

    def changes(self, after: int) -> tuple[list[Change], bool]:
        """What changed from sequence ``after`` on, or a snapshot of every checkpoint (``True``) when
        the log no longer reaches back there (``after`` 0: nothing seen yet)."""
        if after < max(1, self.first_sequence):
            return [Change(0, True, key) for key in self.entries], True
        return [c for c in self.log if c.sequence >= after], False

    def _evict_one(self) -> bool:
        if not self.entries:
            return False
        self.drop(next(iter(self.entries)))
        return True

    def _release(self, entry: Entry) -> None:
        self.states.give([entry.slot])
        self._unref(entry.hashes)

    def _unref(self, hashes: Sequence[bytes]) -> None:
        for h in hashes:
            block = self.blocks.get(h)
            if block is None:
                continue
            block.refs -= 1
            if block.refs <= 0:
                del self.blocks[h]
                self.pages.give([block.slot])

    def _log(self, added: bool, key: str) -> None:
        if self.log.maxlen is not None and len(self.log) == self.log.maxlen:
            self.first_sequence = self.log[0].sequence + 1
        self.log.append(Change(self.next_sequence, added, key))
        self.next_sequence += 1
