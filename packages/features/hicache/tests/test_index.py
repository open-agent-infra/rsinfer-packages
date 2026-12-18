"""The host cache's index and host slots (``state.host_cache``): pages kept once, least recently used
checkpoints evicted, a slot a copy or transfer still uses never handed out, the change log."""

from __future__ import annotations

import pytest
import torch

from core.contracts.cache import block_chain_hashes
from state.host_cache.direct_pool import DirectPool, runs
from state.host_cache.host_cache import HostIndex, Reservation
from state.host_cache.layout import Layout, Segment

PAGES = Layout("kv.paged", (Segment(1, "k", torch.float32, 6), Segment(1, "v", torch.float32, 6)))
SLOTS = Layout("gdn.slots", (Segment(0, "conv", torch.float32, 5),))


def index(pages: int = 4, slots: int = 4, log_size: int = 1 << 16) -> HostIndex:
    return HostIndex(DirectPool(PAGES, pages, pin=False), DirectPool(SLOTS, slots, pin=False), log_size)


def add(ix: HostIndex, key: str, hashes: tuple[bytes, ...]) -> Reservation:
    r = ix.reserve(hashes)
    assert r is not None
    ix.add(key, r)
    return r


def chain(name: str, pages: int) -> tuple[bytes, ...]:
    return block_chain_hashes(name, list(range(pages * 4)), 4)


def take(pool: DirectPool, n: int) -> list[int]:
    got = pool.take(n)
    assert got is not None
    return got


def test_segments_have_regions_of_their_own_and_runs_group_adjacent_slots() -> None:
    pool = DirectPool(PAGES, 3, pin=False)
    assert [r.shape for r in pool.regions] == [(3, 6), (3, 6)]
    assert all(off % 64 == 0 for off in pool.offsets)
    ptrs, sizes = pool.buffers(2)
    assert sizes == [24, 24] and ptrs[1] - ptrs[0] == pool.offsets[1] - pool.offsets[0]
    assert runs([4, 5, 6, 9, 3, 4]) == [(4, 3, 0), (9, 1, 3), (3, 2, 4)]


def test_returned_slots_come_back_in_ascending_contiguous_runs() -> None:
    pool = DirectPool(PAGES, 8, pin=False)
    first = take(pool, 4)
    assert first == [0, 1, 2, 3]
    pool.give(first)  # batch return
    got = take(pool, 4)
    assert got == [0, 1, 2, 3] and len(runs(got)) == 1

    for s in got:  # per-slot return, as HostIndex._unref does
        pool.give([s])
    again = take(pool, 4)
    assert again == [0, 1, 2, 3] and len(runs(again)) == 1

    # Adjacent ranges returned across separate evictions coalesce into one ascending run.
    pool.give(again)
    a, b, c = take(pool, 2), take(pool, 3), take(pool, 3)
    assert (a, b, c) == ([0, 1], [2, 3, 4], [5, 6, 7])
    pool.give(c)
    for s in b:
        pool.give([s])
    merged = take(pool, 6)
    assert merged == [2, 3, 4, 5, 6, 7] and len(runs(merged)) == 1


def test_unpinned_slots_rejoin_in_ascending_order() -> None:
    pool = DirectPool(PAGES, 6, pin=False)
    held = take(pool, 4)
    assert held == [0, 1, 2, 3]
    pool.pin(held)
    pool.give(held)
    assert pool.free == 2 and pool.pinned() == 4
    pool.unpin(held[2:])
    assert pool.free == 4 and pool.pinned() == 2
    pool.unpin(held[:2])
    assert pool.free == 6 and pool.pinned() == 0
    got = take(pool, 6)
    assert got == [0, 1, 2, 3, 4, 5] and len(runs(got)) == 1


def test_take_handles_zero_shortage_and_negative_counts() -> None:
    pool = DirectPool(PAGES, 3, pin=False)
    assert pool.take(0) == [] and pool.free == 3
    assert pool.take(4) is None and pool.free == 3
    with pytest.raises(ValueError, match="negative"):
        pool.take(-1)
    assert pool.take(3) == [0, 1, 2] and pool.free == 0
    assert pool.take(0) == [] and pool.take(1) is None


def test_checkpoints_sharing_pages_reference_them_once_and_a_page_goes_with_its_last_checkpoint() -> None:
    ix = index()
    a = chain("x", 3)
    add(ix, "a2", a[:2])
    add(ix, "a3", a)
    assert len(ix.blocks) == 3 and ix.pages.free == 1
    ix.drop("a3")
    assert len(ix.blocks) == 2 and ix.pages.free == 2  # a[2] went, a[:2] stays with a2
    ix.drop("a2")
    assert not ix.blocks and ix.pages.free == 4 and ix.states.free == 4


def test_room_is_made_from_the_least_recently_used_and_a_pinned_slot_is_never_handed_out() -> None:
    ix = index()
    x, y, z = chain("x", 2), chain("y", 2), chain("z", 2)
    add(ix, "x", x)
    add(ix, "y", y)
    ix.get("x")  # x used last: y goes first
    held = ix.slots_of(x) or []
    ix.pages.pin(held)  # a transfer still reads x's pages
    add(ix, "z", z)
    assert set(ix.entries) == {"x", "z"}
    w = ix.reserve(chain("w", 2))  # evicts x, whose slots are pinned, then z
    assert w is not None and not set(w.page_slots) & set(held) and set(ix.entries) == set()
    assert ix.pages.free == 0
    ix.pages.unpin(held)
    assert ix.pages.free == 2  # back once nothing uses them


def test_no_room_even_after_evicting_everything_gives_back_what_was_taken() -> None:
    ix = index(pages=2)
    add(ix, "x", chain("x", 2))
    ix.pages.pin(ix.slots_of(chain("x", 2)) or [])
    assert ix.reserve(chain("y", 2)) is None
    assert ix.states.free == 4 and ix.pages.free == 0 and not ix.entries


def test_the_log_gives_the_changes_since_a_sequence_or_a_snapshot_when_it_no_longer_reaches_back() -> None:
    ix = index(log_size=2)
    add(ix, "a", chain("a", 1))
    changes, snapshot = ix.changes(0)
    assert snapshot and [c.key for c in changes] == ["a"]
    after = ix.next_sequence
    add(ix, "b", chain("b", 1))
    changes, snapshot = ix.changes(after)
    assert not snapshot and [(c.added, c.key) for c in changes] == [(True, "b")]
    ix.drop("a")
    add(ix, "c", chain("c", 1))  # the log keeps two: the change at ``after`` is gone
    changes, snapshot = ix.changes(after)
    assert snapshot and sorted(c.key for c in changes) == ["b", "c"]


def test_a_reservation_for_part_of_a_checkpoint_is_used_once_and_never_enters() -> None:
    ix = index()
    x = chain("x", 3)
    add(ix, "x2", x[:2])
    r = ix.reserve(x, have=2)
    assert r is not None and r.missing == (2,) and r.present == []
    ix.cancel(r)
    assert set(ix.entries) == {"x2"} and len(ix.blocks) == 2 and ix.pages.free == 2
