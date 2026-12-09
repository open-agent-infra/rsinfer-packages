"""The worker's host cache (``state.host_cache``) on its own: commands in, copies between small stores
and host memory, answers out; and its shared store (Mooncake Store's client stood in for)."""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import time
from typing import Any

import pytest
import torch

from core.contracts.cache import Reply, block_chain_hashes
from state.host_cache.cache_service import HostCacheService, Settings
from state.host_cache.mooncake_store import L3Settings, MooncakeL3Store
import _fake_mooncake as fake_mooncake
from _support import DECLS, PAGE, Pipe, Store, Weights, command, replies, stores

TOKENS = list(range(40))
HASHES = block_chain_hashes("ns", TOKENS, PAGE)


def service(stores_: dict[str, Store] | None = None, *, l3: MooncakeL3Store | None = None,
            weights: Weights | None = None, capacity: int = 1 << 20) -> tuple[HostCacheService, Pipe, Pipe, dict[str, Store]]:
    commands, answers = Pipe(), Pipe()
    s = stores_ or stores()
    svc = HostCacheService(Settings(capacity, 0.5, "ns"), weights or Weights(), commands, answers, l3=l3)
    svc.attach_stores(s, DECLS, lambda: None)
    return svc, commands, answers, s


def run(svc: HostCacheService, answers: Pipe, timeout: float = 10.0) -> list[Reply]:
    """Poll until nothing is in flight; the answers."""
    deadline = time.monotonic() + timeout
    svc.poll()
    while svc.pending or svc.publishing:
        assert time.monotonic() < deadline, svc.pending
        time.sleep(0.002)
        svc.poll()
    return replies(answers)


def backup(svc: HostCacheService, commands: Pipe, answers: Pipe, rid: int, pages: list[int], slot: int,
           hashes: tuple[bytes, ...]) -> Reply:
    commands.write(command("backup", rid, identity=svc.identity, key=hashes[-1].hex(),
                           items={"kv.paged": pages, "gdn.slots": [slot]}, block_hashes=list(hashes)))
    (reply,) = run(svc, answers)
    return reply


def restore(svc: HostCacheService, commands: Pipe, answers: Pipe, rid: int, pages: list[int], slot: int,
            hashes: tuple[bytes, ...], *, offset: int = 0, operation: Any = "restore", identity: str | None = None) -> Reply:
    commands.write(command(operation, rid, identity=svc.identity if identity is None else identity, key=hashes[-1].hex(),
                           items={"kv.paged": pages, "gdn.slots": [slot]}, block_hashes=list(hashes), kv_offset=offset))
    (reply,) = run(svc, answers)
    return reply


def items(s: dict[str, Store], pages: list[int], slot: int) -> list[torch.Tensor]:
    return [t for p in pages for t in s["kv.paged"].item(p)] + s["gdn.slots"].item(slot)


def same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def fill(s: dict[str, Store], pages: list[int], slot: int, base: float) -> None:
    for i, p in enumerate(pages):
        s["kv.paged"].fill(p, base + 100 * i)
    s["gdn.slots"].fill(slot, base + 7)


def test_a_checkpoint_backed_up_comes_back_into_other_items_byte_for_byte() -> None:
    svc, commands, answers, s = service()
    fill(s, [3, 4, 5], 2, 1.0)
    reply = backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3])
    assert reply.ok and [c.key for c in reply.changes if c.added] == [HASHES[2].hex()]
    fill(s, [10, 11, 12], 5, -9.0)
    assert restore(svc, commands, answers, 2, [10, 11, 12], 5, HASHES[:3]).ok
    assert same(items(s, [10, 11, 12], 5), items(s, [3, 4, 5], 2))


def test_checkpoints_that_share_a_prefix_keep_its_pages_once() -> None:
    svc, commands, answers, s = service()
    fill(s, [0, 1, 2, 3, 4], 0, 1.0)
    assert backup(svc, commands, answers, 1, [0, 1, 2], 0, HASHES[:3]).ok
    free = svc.page_pool.free if svc.page_pool is not None else 0
    assert backup(svc, commands, answers, 2, [0, 1, 2, 3, 4], 1, HASHES[:5]).ok
    assert svc.index is not None and len(svc.index.blocks) == 5 and len(svc.index.entries) == 2
    assert svc.page_pool is not None and svc.page_pool.free == free - 2  # only the two new pages took slots


def test_a_restore_of_what_is_not_there_writes_nothing_and_the_next_one_works() -> None:
    svc, commands, answers, s = service()
    fill(s, [3, 4, 5], 2, 1.0)
    assert backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3]).ok
    fill(s, [10, 11, 12, 13], 5, -9.0)
    before = items(s, [10, 11, 12, 13], 5)
    missing = restore(svc, commands, answers, 2, [10, 11, 12, 13], 5, HASHES[:4])
    assert not missing.ok and "not in the host cache" in missing.error
    stale = restore(svc, commands, answers, 3, [10, 11, 12], 5, HASHES[:3], identity="someone-else")
    assert not stale.ok and same(items(s, [10, 11, 12, 13], 5), before)
    assert restore(svc, commands, answers, 4, [10, 11, 12], 5, HASHES[:3]).ok


def test_a_restore_after_the_gpu_prefix_writes_only_the_pages_after_it() -> None:
    svc, commands, answers, s = service()
    fill(s, [3, 4, 5, 6], 2, 1.0)
    assert backup(svc, commands, answers, 1, [3, 4, 5, 6], 2, HASHES[:4]).ok
    fill(s, [20, 21], 5, -9.0)
    assert restore(svc, commands, answers, 2, [20, 21], 5, HASHES[:4], offset=2).ok
    assert same(items(s, [20, 21], 5), items(s, [5, 6], 2))


def test_other_weights_start_the_host_cache_over() -> None:
    weights = Weights()
    svc, commands, answers, _ = service(weights=weights)
    assert backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3]).ok
    old = svc.identity
    weights.version = "2:/ckpt"  # a refit
    svc.poll()
    assert svc.identity != old and svc.index is not None and not svc.index.entries
    assert not restore(svc, commands, answers, 2, [10, 11, 12], 5, HASHES[:3], identity=old).ok
    commands.write(command("backup", 3, identity=old, key=HASHES[2].hex(), items={"kv.paged": [3, 4, 5], "gdn.slots": [2]},
                           block_hashes=list(HASHES[:3])))
    (late,) = run(svc, answers)  # a backup sent to the cache before: its items may hold anything now
    assert not late.ok and not svc.index.entries


class HeldCopy:
    """A copy that is done only once let go: as a GPU copy still on its stream."""

    def __init__(self) -> None:
        self.done = False

    def ready(self) -> bool:
        return self.done

    def wait(self) -> None:
        pass


def hold_copies(monkeypatch: pytest.MonkeyPatch, svc: HostCacheService, direction: str) -> list[HeldCopy]:
    """The copies ``direction`` (``to_host``, ``to_device``) still copy, but report done only when let go."""
    assert svc.attached is not None
    copies = svc.attached.copies
    real = getattr(copies, direction)
    held: list[HeldCopy] = []

    def run_and_hold(jobs: Any) -> HeldCopy:
        real(jobs)
        held.append(HeldCopy())
        return held[-1]
    monkeypatch.setattr(copies, direction, run_and_hold)
    return held


def free_slots(svc: HostCacheService) -> tuple[int, int]:
    assert svc.page_pool is not None and svc.state_pool is not None
    return svc.page_pool.free, svc.state_pool.free


def test_a_backup_in_flight_when_the_weights_change_is_not_kept_nor_published(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its bytes are the old weights': they must not enter the new weights' host cache, nor the shared
    store under the new weights' keys (other engines would read them)."""
    cluster = fake_mooncake.install(monkeypatch)
    weights = Weights()
    svc, commands, answers, _ = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="w", retry_s=0.0)),
                                        weights=weights)
    free = free_slots(svc)
    held = hold_copies(monkeypatch, svc, "to_host")
    old = svc.identity
    commands.write(command("backup", 1, identity=old, key=HASHES[2].hex(), items={"kv.paged": [3, 4, 5], "gdn.slots": [2]},
                           block_hashes=list(HASHES[:3])))
    svc.poll()
    assert svc.pending and svc.index is not None and not svc.index.entries  # on its way; the index is empty
    weights.version = "2:/ckpt"  # a refit
    svc.poll()
    assert svc.identity != old
    held[0].done = True
    (reply,) = run(svc, answers)
    assert not reply.ok and "changed" in reply.error
    assert svc.index is not None and not svc.index.entries and not svc.index.blocks
    assert free_slots(svc) == free and svc.stats["published"] == 0 and not cluster.puts("kv")
    svc.close()


def test_a_fetch_in_flight_when_the_weights_change_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    fake_mooncake.install(monkeypatch)
    a, ca, aa, sa = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="a", retry_s=0.0)))
    fill(sa, [0, 1, 2], 0, 1.0)
    assert backup(a, ca, aa, 1, [0, 1, 2], 0, HASHES[:3]).ok
    weights = Weights()
    l3 = MooncakeL3Store(L3Settings("fake:0", local_hostname="b", retry_s=0.0))
    b, cb, ab, sb = service(l3=l3, weights=weights)
    free = free_slots(b)
    fill(sb, [7, 8, 9], 3, -5.0)
    before = items(sb, [7, 8, 9], 3)
    gate = threading.Event()
    real = l3.get_checkpoint

    def held_get(*args: Any) -> bool:
        assert gate.wait(10)
        return real(*args)
    monkeypatch.setattr(l3, "get_checkpoint", held_get)
    cb.write(command("fetch_restore", 2, identity=b.identity, key=HASHES[2].hex(),
                     items={"kv.paged": [7, 8, 9], "gdn.slots": [3]}, block_hashes=list(HASHES[:3])))
    b.poll()
    assert b.pending
    weights.version = "2:/ckpt"
    b.poll()
    gate.set()
    (reply,) = run(b, ab)
    assert not reply.ok and same(items(sb, [7, 8, 9], 3), before)
    assert b.index is not None and not b.index.entries and free_slots(b) == free
    a.close()
    b.close()


def test_a_restore_whose_copy_ends_after_the_weights_changed_is_answered_as_not_done(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The device items do hold the checkpoint, but the old weights': the scheduler must not graft it."""
    weights = Weights()
    svc, commands, answers, s = service(weights=weights)
    fill(s, [3, 4, 5], 2, 1.0)
    assert backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3]).ok
    held = hold_copies(monkeypatch, svc, "to_device")
    commands.write(command("restore", 2, identity=svc.identity, key=HASHES[2].hex(),
                           items={"kv.paged": [10, 11, 12], "gdn.slots": [5]}, block_hashes=list(HASHES[:3])))
    svc.poll()
    weights.version = "2:/ckpt"
    svc.poll()
    held[0].done = True
    (reply,) = run(svc, answers)
    assert not reply.ok and "changed" in reply.error
    assert svc.page_pool is not None and not any(svc.page_pool._pins)  # pyright: ignore[reportPrivateUsage]


def test_a_completion_that_fails_gives_its_slots_back(monkeypatch: pytest.MonkeyPatch) -> None:
    svc, commands, answers, _ = service()
    free = free_slots(svc)
    assert svc.index is not None

    def broken(key: str, r: Any) -> None:
        raise RuntimeError("index broke")
    monkeypatch.setattr(svc.index, "add", broken)
    reply = backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3])
    assert not reply.ok and "index broke" in reply.error and free_slots(svc) == free


def test_close_starts_no_copy_for_a_fetch_that_just_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    fake_mooncake.install(monkeypatch)
    a, ca, aa, sa = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="a", retry_s=0.0)))
    fill(sa, [0, 1, 2], 0, 1.0)
    assert backup(a, ca, aa, 1, [0, 1, 2], 0, HASHES[:3]).ok
    l3 = MooncakeL3Store(L3Settings("fake:0", local_hostname="b", retry_s=0.0))
    b, cb, ab, _ = service(l3=l3)
    fetched = threading.Event()
    real = l3.get_checkpoint

    def get(*args: Any) -> bool:
        try:
            return real(*args)
        finally:
            fetched.set()
    monkeypatch.setattr(l3, "get_checkpoint", get)
    assert b.attached is not None
    copied: list[Any] = []
    monkeypatch.setattr(b.attached.copies, "to_device", lambda jobs: copied.append(jobs))
    cb.write(command("fetch_restore", 2, identity=b.identity, key=HASHES[2].hex(),
                     items={"kv.paged": [7, 8, 9], "gdn.slots": [3]}, block_hashes=list(HASHES[:3])))
    b.poll()
    assert fetched.wait(10)  # read, not yet looked at by the worker loop
    b.close()
    assert not copied
    (reply,) = replies(ab)
    assert not reply.ok
    a.close()


def test_stores_of_another_layout_start_the_host_cache_over_and_a_late_detach_leaves_the_new_ones() -> None:
    svc, commands, answers, s = service()
    detach_old = svc.attach_stores(s, DECLS, lambda: None)  # the executor attached again (a reload)
    assert backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3]).ok
    old = svc.identity
    wider = stores(torch.float64)  # the stores were rebuilt in another dtype
    detach_new = svc.attach_stores(wider, DECLS, lambda: None)
    assert svc.identity != old and svc.index is not None and not svc.index.entries
    detach_old()  # the old executor's detach, run after the new one attached
    assert svc.attached is not None and svc.attached.stores is wider
    detach_new()
    assert svc.attached is None


def test_status_answers_with_a_snapshot_and_later_answers_with_the_changes_since() -> None:
    svc, commands, answers, _ = service()
    assert backup(svc, commands, answers, 1, [3, 4, 5], 2, HASHES[:3]).ok
    commands.write(command("status", 2))
    (snap,) = run(svc, answers)
    assert snap.snapshot and [c.key for c in snap.changes] == [HASHES[2].hex()]
    commands.write(command("backup", 3, identity=svc.identity, key=HASHES[3].hex(),
                           items={"kv.paged": [3, 4, 5, 6], "gdn.slots": [1]}, block_hashes=list(HASHES[:4]),
                           after_sequence=snap.next_sequence))
    (inc,) = run(svc, answers)
    assert not inc.snapshot and [(c.added, c.key) for c in inc.changes] == [(True, HASHES[3].hex())]


def test_a_checkpoint_is_published_pages_first_metadata_last_and_shared_pages_once(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = fake_mooncake.install(monkeypatch)
    l3 = MooncakeL3Store(L3Settings("fake:0", local_hostname="w0", retry_s=0.0))
    svc, commands, answers, s = service(l3=l3)
    fill(s, [0, 1, 2, 3, 4], 0, 1.0)
    assert backup(svc, commands, answers, 1, [0, 1, 2], 0, HASHES[:3]).ok
    assert backup(svc, commands, answers, 2, [0, 1, 2, 3, 4], 1, HASHES[:5]).ok
    assert svc.stats["published"] == 2
    kv = cluster.puts("kv")
    assert len(kv) == 5 == len(set(kv))  # the second checkpoint stored only its two new pages
    order = [k for call, k in cluster.log if call == "put"]
    for key in (HASHES[2].hex(), HASHES[4].hex()):
        meta = next(k for k in order if k.endswith(f":cpmeta:{key}"))
        assert all(order.index(k) < order.index(meta) for k in order if k.endswith(f":slot:{key}"))
    svc.close()
    assert cluster.open == 0 and all(not r for r in cluster.registered.values())


def test_another_engine_reads_a_published_checkpoint_into_its_own_items(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mooncake.install(monkeypatch)
    a, ca, aa, sa = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="a", retry_s=0.0)))
    fill(sa, [0, 1, 2], 0, 1.0)
    assert backup(a, ca, aa, 1, [0, 1, 2], 0, HASHES[:3]).ok
    b, cb, ab, sb = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="b", retry_s=0.0)))
    cb.write(command("probe_remote", 1, keys=[HASHES[2].hex(), HASHES[3].hex()]))
    (probe,) = run(b, ab)
    assert probe.available == [True, False]
    assert restore(b, cb, ab, 2, [7, 8, 9], 3, HASHES[:3], operation="fetch_restore").ok
    assert same(items(sb, [7, 8, 9], 3), items(sa, [0, 1, 2], 0))
    assert b.index is not None and HASHES[2].hex() in b.index.entries  # read whole: it entered host memory too
    a.close()
    b.close()


def test_a_checkpoint_of_another_layout_is_refused_untouched_and_the_client_keeps_working(
        monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = fake_mooncake.install(monkeypatch)
    a, ca, aa, sa = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="a", retry_s=0.0)))
    fill(sa, [0, 1, 2], 0, 1.0)
    assert backup(a, ca, aa, 1, [0, 1, 2], 0, HASHES[:3]).ok
    # Engine b keeps its states in another dtype: its keys never meet a's, and a forged metadata
    # object under its own key with a's layout is refused before anything is written.
    b, cb, ab, sb = service(stores(torch.float64), l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="b",
                                                                                  retry_s=0.0)))
    fill(sb, [7, 8, 9], 3, -5.0)
    before = items(sb, [7, 8, 9], 3)
    assert not restore(b, cb, ab, 2, [7, 8, 9], 3, HASHES[:3], operation="fetch_restore").ok
    a_meta = next(k for k in cluster.objects if ":cpmeta:" in k)
    assert b.attached is not None
    forged = b._prefix(b.attached).meta(HASHES[2].hex())  # pyright: ignore[reportPrivateUsage]
    cluster.objects[forged] = cluster.objects[a_meta]
    assert not restore(b, cb, ab, 3, [7, 8, 9], 3, HASHES[:3], operation="fetch_restore").ok
    assert same(items(sb, [7, 8, 9], 3), before)
    # the same client goes on: it publishes a checkpoint of its own and reads it back
    other = block_chain_hashes("ns", list(range(100, 140)), PAGE)
    fill(sb, [0, 1, 2], 0, 2.0)
    assert backup(b, cb, ab, 4, [0, 1, 2], 0, other[:3]).ok and b.stats["published"] == 1
    assert b.index is not None and b.index.drop(other[2].hex())  # out of host memory: only the store has it
    assert restore(b, cb, ab, 5, [7, 8, 9], 3, other[:3], operation="fetch_restore").ok
    assert same(items(sb, [7, 8, 9], 3), items(sb, [0, 1, 2], 0))
    a.close()
    b.close()


def test_pages_the_store_lost_make_a_miss_until_the_checkpoint_is_published_again(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = fake_mooncake.install(monkeypatch)
    a, ca, aa, sa = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="a", retry_s=0.0)))
    fill(sa, [0, 1, 2], 0, 1.0)
    assert backup(a, ca, aa, 1, [0, 1, 2], 0, HASHES[:3]).ok
    for key in [k for k in cluster.objects if ":kv:" in k]:
        del cluster.objects[key]  # evicted; the metadata stays
    b, cb, ab, sb = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="b", retry_s=0.0)))
    fill(sb, [7, 8, 9], 3, -5.0)
    before = items(sb, [7, 8, 9], 3)
    assert not restore(b, cb, ab, 2, [7, 8, 9], 3, HASHES[:3], operation="fetch_restore").ok
    assert same(items(sb, [7, 8, 9], 3), before) and b.index is not None and not b.index.entries
    metas = len(cluster.puts("cpmeta"))
    fill(sb, [0, 1, 2], 0, 1.0)  # b computes the same prompt, and publishes it
    assert backup(b, cb, ab, 3, [0, 1, 2], 0, HASHES[:3]).ok and b.stats["published"] == 1
    assert len(cluster.puts("cpmeta")) == metas and len([k for k in cluster.objects if ":kv:" in k]) == 3
    c, cc, ac, sc = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="c", retry_s=0.0)))
    assert restore(c, cc, ac, 4, [7, 8, 9], 3, HASHES[:3], operation="fetch_restore").ok
    assert same(items(sc, [7, 8, 9], 3), items(sa, [0, 1, 2], 0))
    for svc in (a, b, c):
        svc.close()


def test_the_worker_loop_does_not_wait_for_a_connection_being_made(monkeypatch: pytest.MonkeyPatch) -> None:
    """``setup`` takes seconds when the master is slow or away: registering, unregistering (the executor
    attaching stores) and closing go on meanwhile, and a close during the connection ends it cleanly."""
    import threading

    cluster = fake_mooncake.install(monkeypatch)
    cluster.setup_gate = threading.Event()
    l3 = MooncakeL3Store(L3Settings("fake:0", local_hostname="w", retry_s=0.0))
    connecting = threading.Thread(target=l3.connect)
    connecting.start()
    assert cluster.in_setup.wait(10)
    t = time.monotonic()
    l3.register(0x1000, 4096)
    l3.register(0x2000, 4096)
    l3.unregister(0x2000)
    assert time.monotonic() - t < 0.5
    cluster.setup_gate.set()
    connecting.join(10)
    assert cluster.registered and all(r == {0x1000} for r in cluster.registered.values())  # given once connected
    l3.close()
    assert cluster.open == 0

    cluster.setup_gate = threading.Event()
    cluster.in_setup.clear()
    late = MooncakeL3Store(L3Settings("fake:0", local_hostname="w2", retry_s=0.0))
    connecting = threading.Thread(target=late.connect)
    connecting.start()
    assert cluster.in_setup.wait(10)
    t = time.monotonic()
    late.close()
    assert time.monotonic() - t < 0.5
    cluster.setup_gate.set()
    connecting.join(10)
    assert cluster.open == 0  # the connection made after the close was closed by the thread making it


def test_closing_while_the_first_connection_warms_up_does_not_wait_for_its_retries(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The master answers ``setup`` but stores nothing yet, so the warmup retries (10 times, 1 s apart):
    closing the host cache then gives up at once rather than waiting for them."""
    cluster = fake_mooncake.install(monkeypatch)
    cluster.fail_puts = 1000
    svc, _, _, _ = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="w", retry_s=0.0)))
    deadline = time.monotonic() + 10
    while cluster.fail_puts == 1000:  # the warmup's first put failed: it waits to try again
        assert time.monotonic() < deadline
        time.sleep(0.01)
    t = time.monotonic()
    svc.close()
    assert time.monotonic() - t < 1.0
    assert cluster.open == 0


def test_zero_copy_comes_back_when_the_pools_are_registered_again(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = fake_mooncake.install(monkeypatch)
    l3 = MooncakeL3Store(L3Settings("fake:0", local_hostname="w", retry_s=0.0))
    assert l3.connect()
    cluster.fail_registers = 1
    l3.register(0x1000, 4096)
    assert not l3._zero_copy  # pyright: ignore[reportPrivateUsage]
    l3.unregister(0x1000)  # the pools are rebuilt (another layout)
    l3.register(0x3000, 4096)
    assert l3._zero_copy  # pyright: ignore[reportPrivateUsage]
    l3.close()


def test_a_batch_put_that_partly_failed_asks_the_store_once_what_is_there() -> None:
    class Store:
        def __init__(self) -> None:
            self.asked: list[list[str]] = []

        def batch_put_from_multi_buffers(self, keys: list[str], ptrs: Any, sizes: Any) -> list[int]:
            return [0, -704, -800]  # stored; already there (another engine); store full

        def batch_is_exist(self, keys: list[str]) -> list[int]:
            self.asked.append(keys)
            return [1 if k == "b" else 0 for k in keys]

        def is_exist(self, key: str) -> int:
            raise AssertionError("one call per key")

    store = Store()
    buffers = [([0], [1])] * 3
    got = MooncakeL3Store._put(store, True, ["a", "b", "c"], buffers)  # pyright: ignore[reportPrivateUsage]
    assert got == [True, True, False] and store.asked == [["b", "c"]]


def test_failed_calls_are_misses_and_never_poison_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = fake_mooncake.install(monkeypatch)
    cluster.fail_setups = 1
    svc, commands, answers, s = service(l3=MooncakeL3Store(L3Settings("fake:0", local_hostname="w", retry_s=0.0)))
    commands.write(command("probe_remote", 1, keys=[HASHES[2].hex()]))
    (probe,) = run(svc, answers)
    assert probe.ok and probe.available == [False]  # no connection yet: a miss, tried again next time
    cluster.fail_puts = 1
    fill(s, [0, 1, 2], 0, 1.0)
    assert backup(svc, commands, answers, 2, [0, 1, 2], 0, HASHES[:3]).ok  # the host copy is there either way
    assert svc.stats["published"] == 0
    assert backup(svc, commands, answers, 3, [0, 1, 2, 3], 1, HASHES[:4]).ok
    assert svc.stats["published"] == 1 and [c for c, _ in cluster.log].count("setup") == 2
    svc.close()
    assert cluster.open == 0
