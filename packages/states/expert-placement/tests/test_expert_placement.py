"""``state.expert_placement`` and ``policies.eplb`` (expert parallel load balancing,
doc/specs/v1-ds1017.md stage 3): several ranks in one process, each on a thread, their collectives a
barrier (``Ranks``). A slot's rows hold the number of the expert whose weights they are, so a slot
that was given the wrong rows shows."""

from __future__ import annotations

import itertools
import random
import threading
from collections.abc import Callable, Sequence
from typing import Any

import pytest
import torch

from policies.eplb.unit import Greedy, place
from state.expert_placement.unit import Placement, align, initial, moves


class Ranks:
    """``comm.group@1`` for ``size`` ranks on threads of one process: a collective returns once every
    rank has called it."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size)
        self.given: dict[int, Any] = {}

    def of(self, rank: int) -> Any:
        ranks = self

        class Group:
            size = ranks.size

            def __init__(self) -> None:
                self.rank = rank

            def _meet(self, value: Any) -> list[Any]:
                ranks.given[rank] = value
                ranks.barrier.wait(10)
                every = [ranks.given[r] for r in range(ranks.size)]
                ranks.barrier.wait(10)  # all have read before anyone gives again
                return every

            def gather(self, tensors: Sequence[torch.Tensor]) -> tuple[list[torch.Tensor], list[int]]:
                every = self._meet([t.clone() for t in tensors])
                return [torch.cat([e[i] for e in every]) for i in range(len(tensors))], [e[0].shape[0] for e in every]

            def reduce(self, tensor: torch.Tensor) -> torch.Tensor:
                return torch.stack(self._meet(tensor.clone())).sum(0).to(tensor.dtype)

        return Group()

    def run(self, fn: Callable[[int], Any]) -> list[Any]:
        out: dict[int, Any] = {}
        errors: list[BaseException] = []

        def body(rank: int) -> None:
            try:
                out[rank] = fn(rank)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        assert not errors, errors
        return [out[r] for r in range(self.size)]


def stacks(placement: Placement, rank: int, layers: int, logical: int) -> list[list[torch.Tensor]]:
    """Per layer two tensors with one row a slot of ``rank``, each row filled with its expert's number
    (plus the layer's, so a row of another layer shows)."""
    physical = placement.slots(logical)
    local = physical // placement.group.size
    held = initial(logical, physical)[rank * local:(rank + 1) * local]
    return [[torch.tensor(held, dtype=torch.int32).view(-1, 1, 1).expand(-1, 2, 3).contiguous() + 1000 * layer,
             torch.tensor(held, dtype=torch.uint8).view(-1, 1).expand(-1, 5).contiguous()] for layer in range(layers)]


def test_the_moves_take_each_changed_slot_from_a_slot_that_held_its_expert_the_same_rank_first() -> None:
    old = [0, 1, 2, 3, 4, 5]  # rank 0 holds slots 0..2
    assert moves(old, old, 3) == []
    assert moves(old, [1, 0, 2, 3, 4, 5], 3) == [(0, 1), (1, 0)]  # a swap within a rank
    assert moves(old, [3, 1, 2, 0, 4, 5], 3) == [(0, 3), (3, 0)]  # and between ranks
    assert moves([0, 1, 0, 2, 3, 0], [0, 1, 2, 0, 3, 0], 3) == [(3, 2), (5, 3)]  # a copy on the same rank is preferred


@pytest.mark.parametrize(("ranks", "logical", "extra"), [(2, 4, 2), (4, 8, 4), (2, 6, 0), (4, 64, 8)])
def test_placing_again_moves_the_weights_to_where_the_maps_say(ranks: int, logical: int, extra: int) -> None:
    layers, interval = 3, 4
    bus = Ranks(ranks)
    placements = [Placement(bus.of(r), Greedy(), interval, interval, extra) for r in range(ranks)]
    weights = [stacks(p, r, layers, logical) for r, p in enumerate(placements)]
    for r, p in enumerate(placements):
        p.start(layers, logical, lambda layer, r=r: weights[r][layer], torch.device("cpu"))
    physical = placements[0].slots(logical)
    assert physical == -(-(logical + extra) // ranks) * ranks and all(p.active for p in placements)
    torch.manual_seed(0)
    load = torch.randint(1, 5, (layers, logical))
    load[:, 0] = 60  # one expert takes most of the tokens

    def steps(rank: int) -> int:
        p = placements[rank]
        for _ in range(interval + 1):
            for layer in range(layers):
                # What ds.ep_experts@1 does: this rank's slots take the tokens of the experts they hold.
                held = p.held[layer, rank * p.local:(rank + 1) * p.local]  # type: ignore[index]
                p.count(layer).add_((load[layer][held] // p.copies[layer][held]).to(torch.int32))  # type: ignore[index]
            p.step()
        return p.placed

    assert bus.run(steps) == [2] * ranks  # after a quarter of the interval, then an interval later
    held = placements[0].held
    assert held is not None
    for p in placements[1:]:  # every rank decided the same
        assert torch.equal(p.held, held) and torch.equal(p.to_physical, placements[0].to_physical)  # type: ignore[arg-type]
    for layer in range(layers):
        row = held[layer].tolist()
        assert sorted(set(row)) == list(range(logical))  # every expert has a slot
        if extra:
            assert row.count(0) > 1  # the busy one has copies
        for rank in range(ranks):
            local = placements[rank].local
            want = torch.tensor(row[rank * local:(rank + 1) * local])
            a, b = weights[rank][layer]
            assert torch.equal(a[:, 0, 0], (want + 1000 * layer).to(torch.int32)) and (a == a[:, :1, :1]).all()
            assert torch.equal(b[:, 0], want.to(torch.uint8))
        # The maps the kernels read agree with where the weights are.
        maps, copies = placements[0].to_physical[layer], placements[0].copies[layer]  # type: ignore[index]
        for expert in range(logical):
            slots = [s for s in maps[expert].tolist() if s >= 0]
            assert len(slots) == int(copies[expert]) and all(row[s] == expert for s in slots)


def test_a_chosen_expert_runs_in_one_of_its_slots_and_its_copies_share_the_tokens() -> None:
    bus = Ranks(2)
    p = Placement(bus.of(0), Greedy(), 0, 1, 2)  # spare slots, never placed again
    p.start(1, 4, lambda layer: [], torch.device("cpu"))
    assert p.slots(4) == 6 and initial(4, 6) == [0, 1, 2, 3, 0, 1]
    assert p.maps(0)[2] is None  # static replicas route normally without unused receive counters
    indices = torch.tensor([[0, 2], [0, 3], [1, 0], [0, 1]])
    slots = p.physical(0, indices)
    assert torch.equal(torch.tensor(initial(4, 6))[slots], indices)  # each slot holds the expert chosen
    assert set(slots[indices == 0].tolist()) == {0, 4}  # expert 0's two copies both take tokens


def test_alone_or_switched_off_there_is_nothing_to_place() -> None:
    alone = Placement(Ranks(1).of(0), Greedy(), 8, 4, 4)
    off = Placement(Ranks(2).of(0), Greedy(), 0, 100, 0)
    for p in (alone, off):
        assert not p.active and p.slots(384) == 384
        p.start(2, 384, lambda layer: [], torch.device("cpu"))
        p.step()
        assert p.placed == 0
    with pytest.raises(ValueError, match="window"):
        Placement(Ranks(2).of(0), Greedy(), 4, 8, 0)


def test_the_policy_gives_spare_slots_to_the_busiest_and_evens_out_the_ranks() -> None:
    tokens = torch.tensor([[[90, 10, 10, 10, 10, 10, 10, 10]], [[80, 20, 10, 10, 10, 10, 10, 10]]], dtype=torch.int32)
    held, to_physical, copies = place(tokens, physical=12, local=6)
    assert copies[0].tolist()[0] == 5 and sum(copies[0].tolist()) == 12  # the four spare slots go to expert 0
    each = tokens.sum(0)[0].float() / copies[0]
    loads = each[held[0].long()].view(2, 6).sum(-1)
    assert float(loads.max() / loads.mean()) < 1.1  # the two ranks carry about the same
    for expert in range(8):
        slots = sorted(s for s in to_physical[0, expert].tolist() if s >= 0)
        assert slots == [i for i, e in enumerate(held[0].tolist()) if e == expert]


def test_placement_started_inside_inference_mode_steps_and_rebalances_outside_it() -> None:
    """With ``cuda_graph``, ``Placement.start`` runs for the first time inside ``torch.inference_mode``
    while ``Placement.step`` runs from ``model.stepped`` outside it."""
    bus = Ranks(2)
    placements = [Placement(bus.of(r), Greedy(), 4, 4, 2) for r in range(2)]
    weights = [stacks(p, r, 2, 4) for r, p in enumerate(placements)]
    with torch.inference_mode():
        for r, p in enumerate(placements):
            p.start(2, 4, lambda layer, r=r: weights[r][layer], torch.device("cpu"))

    def run_steps(rank: int) -> int:
        p = placements[rank]
        with torch.inference_mode():
            p.count(0).add_(10 * (rank + 1))
        p.step()  # outside torch.inference_mode(), as PyTorchExecutor calls model.stepped()
        return p.placed

    assert bus.run(run_steps) == [1, 1]


@pytest.mark.parametrize("interval", [4, 0])
def test_a_placement_started_again_reads_where_the_experts_were_moved_from_the_record(interval: int) -> None:
    """The record of where the experts are is kept with the weights (the model's ``experts.placed``)
    and written with every move. A placement started again over the same weights (a reloaded model,
    a reloaded placement, also one that places nothing again any more) maps each expert to the slots
    that hold its rows."""
    ranks, layers, logical = 2, 2, 8
    bus = Ranks(ranks)
    placements = [Placement(bus.of(r), Greedy(), 4, 4, 0) for r in range(ranks)]
    weights = [stacks(p, r, layers, logical) for r, p in enumerate(placements)]
    records = [torch.tensor(initial(logical, logical), dtype=torch.int32).expand(layers, -1).contiguous()
               for _ in range(ranks)]
    for r, p in enumerate(placements):
        p.start(layers, logical, lambda layer, r=r: weights[r][layer], torch.device("cpu"), records[r])
    load = torch.arange(1, logical + 1).flip(0).expand(layers, -1) * 10  # the first experts are the busy ones

    def steps(rank: int) -> int:
        p = placements[rank]
        for _ in range(2):
            for layer in range(layers):
                held = p.held[layer, rank * p.local:(rank + 1) * p.local]  # type: ignore[index]
                p.count(layer).add_(load[layer][held].to(torch.int32))
            p.step()
        return p.placed

    assert bus.run(steps) == [1, 1]
    moved = placements[0].held
    assert moved is not None and not torch.equal(moved[0], torch.arange(logical))  # rows really moved
    for record in records:
        assert torch.equal(record, moved.to(torch.int32))
    again = [Placement(bus.of(r), Greedy(), interval, 4, 0) for r in range(ranks)]
    for r, p in enumerate(again):
        p.start(layers, logical, lambda layer, r=r: weights[r][layer], torch.device("cpu"), records[r])
        assert p.held is not None and torch.equal(p.held, moved)
        for layer in range(layers):
            maps, copies, _ = p.maps(layer)
            assert maps is not None and copies is not None  # moved weights: the kernels read the maps
            rows = torch.cat([weights[q][layer][0][:, 0, 0] for q in range(ranks)]) - 1000 * layer
            for expert in range(logical):
                assert [int(rows[s]) for s in maps[expert].tolist() if s >= 0] == [expert] * int(copies[expert])
    fresh = Placement(bus.of(0), Greedy(), 0, 4, 0)
    fresh.start(layers, logical, lambda layer: [], torch.device("cpu"),
                torch.tensor(initial(logical, logical), dtype=torch.int32).expand(layers, -1))
    assert fresh.maps(0) == (None, None, None)  # loaded again: the initial layout, nothing to map


def test_align_minimizes_cross_rank_moves_globally_across_all_ranks() -> None:
    """Global lexicographic weighting ``(physical + 1)`` prevents a sum of intra-rank ``kept``
    bonuses across ranks from outweighing a single cross-rank transfer."""
    old_row = [0, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2]
    new_row = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 0]
    local, logical = 6, 3
    aligned, l2p = align(old_row, new_row, local, logical)
    plan = moves(old_row, aligned, local)
    between = [(s, d) for s, d in plan if s // local != d // local]
    assert between == []
    # Confirm against exhaustive search over all 4! rank permutations.
    best_between = min(
        sum(
            1 for s, d in moves(old_row, [e for q in p for e in new_row[q * local:(q + 1) * local]], local)
            if s // local != d // local
        )
        for p in itertools.permutations(range(4))
    )
    assert len(between) == best_between == 0
    for e in range(logical):
        slots = [s for s in l2p[e] if s >= 0]
        assert len(slots) == new_row.count(e) and all(aligned[s] == e for s in slots)


def test_align_multiset_beats_set_collapse_for_replicas() -> None:
    """With ``extra_experts > 0``, multiset counts minimize cross-rank transfers across hot-expert
    replicas where naive set intersection picks the suboptimal rank bijection (7 moves vs 5)."""
    old_row = [0, 0, 0, 0, 4, 5, 1, 2, 3, 1, 2, 3]
    new_row = [0, 4, 5, 1, 2, 3, 0, 0, 0, 0, 1, 2]
    aligned, l2p = align(old_row, new_row, local=6, logical=6)
    plan = moves(old_row, aligned, local=6)
    between = [(s, d) for s, d in plan if s // 6 != d // 6]
    assert aligned == [0, 0, 0, 0, 1, 2, 1, 2, 3, 0, 4, 5]
    assert len(plan) == 5 and len(between) == 5
    for e in range(6):
        slots = [s for s in l2p[e] if s >= 0]
        assert len(slots) == new_row.count(e) and all(aligned[s] == e for s in slots)


def test_align_scales_to_16_ranks_and_preserves_rank_loads() -> None:
    """O(W^3) alignment at W=16 preserves sorted rank loads and produces zero moves on permutations."""
    ranks, logical, extra = 16, 64, 16
    physical = ranks * ((logical + extra) // ranks)
    local = physical // ranks
    gen = torch.Generator().manual_seed(77)
    tokens = torch.randint(1, 20, (4, 1, logical), dtype=torch.int32, generator=gen)
    tokens[:, :, 0] += 100
    tokens[:, :, 1] += 60

    raw_held, _, raw_copies = place(tokens, physical=physical, local=local)
    aligned, l2p = align(initial(logical, physical), raw_held[0].tolist(), local, logical)
    for e in range(logical):
        slots = [s for s in l2p[e] if s >= 0]
        assert len(slots) == int(raw_copies[0, e]) and all(aligned[s] == e for s in slots)

    each = tokens.float() / raw_copies.float().unsqueeze(0)
    raw_idx = raw_held.long().unsqueeze(0).expand(4, 1, physical)
    raw_loads = each.gather(-1, raw_idx).unflatten(-1, (ranks, local)).sum(-1).sort(dim=-1).values
    aln_idx = torch.tensor([aligned], dtype=torch.int64).unsqueeze(0).expand(4, 1, physical)
    aln_loads = each.gather(-1, aln_idx).unflatten(-1, (ranks, local)).sum(-1).sort(dim=-1).values
    assert torch.equal(aln_loads, raw_loads)

    rng = random.Random(99)
    rank_perm = list(range(ranks))
    rng.shuffle(rank_perm)
    scrambled: list[int] = []
    for q in rank_perm:
        grp = list(aligned[q * local:(q + 1) * local])
        rng.shuffle(grp)
        scrambled.extend(grp)
    re_aligned, _ = align(aligned, scrambled, local, logical)
    assert re_aligned == aligned and moves(aligned, re_aligned, local) == []


def test_zero_traffic_window_preserves_existing_placement() -> None:
    """An idle window (all-zero counts) leaves previously migrated placements intact."""
    ranks, layers, logical, interval = 2, 2, 8, 4
    bus = Ranks(ranks)
    placements = [Placement(bus.of(r), Greedy(), interval, interval, 0) for r in range(ranks)]
    weights = [stacks(p, r, layers, logical) for r, p in enumerate(placements)]
    records = [torch.tensor(initial(logical, logical), dtype=torch.int32).expand(layers, -1).contiguous()
               for _ in range(ranks)]
    for r, p in enumerate(placements):
        p.start(layers, logical, lambda layer, r=r: weights[r][layer], torch.device("cpu"), records[r])

    load = torch.arange(1, logical + 1).flip(0).expand(layers, -1) * 10

    def first_rebalance(rank: int) -> torch.Tensor:
        p = placements[rank]
        for layer in range(layers):
            held = p.held[layer, rank * p.local:(rank + 1) * p.local]  # type: ignore[index]
            p.count(layer).add_(load[layer][held].to(torch.int32))
        p.step()
        assert p.held is not None
        return p.held.clone()

    after_first = bus.run(first_rebalance)[0]
    assert not torch.equal(after_first[0], torch.arange(logical))

    def idle_interval(rank: int) -> tuple[int, torch.Tensor]:
        p = placements[rank]
        for _ in range(interval):
            p.step()
        assert p.held is not None
        return p.placed, p.held.clone()

    res = bus.run(idle_interval)
    assert [placed for placed, _ in res] == [2] * ranks
    assert all(torch.equal(h, after_first) for _, h in res)
