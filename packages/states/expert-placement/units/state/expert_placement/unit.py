"""``state.expert_placement`` (``expert.placement@1``): which slot of which rank holds each expert of
each layer, among ranks that share a model's experts (``comm.group@1``), and placing them again from
the tokens they take: expert parallel load balancing (EPLB).

- A layer has ``logical`` experts, the ones the gate chooses, in ``physical`` slots, ``local`` of them a
  rank: rank ``r`` holds the slots ``r * local`` onwards. ``eplb.extra_experts`` adds spare slots, which
  hold copies of the experts that take most tokens. At start the slots hold the experts in the
  checkpoint's order, then the first experts again (round-robin initial layout).
- The kernels read the maps here: ``physical`` gives each chosen expert one of its slots, and the
  routed-experts kernel adds the tokens each of this rank's slots took to ``count``.
- ``step``, once per forward on every rank: the step's counts go into a window of the last
  ``eplb.window`` steps. Every ``eplb.interval`` steps (starting at ``max(1, interval // 4)``), the
  ranks sum their windows per expert, ``policy.rebalance@1`` decides the new placement, and each layer's
  weights are moved: within a rank by copies, between ranks by gathering the rows that change rank in
  chunks. Every rank computes the same moves from the same maps.
- Where the experts are is kept with the weights (``record``, the model's ``experts.placed``), and
  written with every move: a reload of the model or of this unit finds the experts where the last
  moves put them, and only weights loaded again are back in the initial layout.

Moving an expert does not change what the model computes: its weights are the same in every slot,
and a token's term is the same on whichever rank computes it.

With ``eplb.interval = 0`` no rebalancing runs. On multiple ranks the kernels still use maps for
static replicas or weights left in a non-initial layout by earlier rebalances.

For an interval ablation, reload the checkpoint weights before each arm and hold ``eplb.window`` and
``eplb.extra_experts`` fixed. For a direct-routing control use zero extra experts in both arms and
verify ``initial_layout=True`` and ``mapped=False`` in the off arm's startup log. Verify that the
model's layout record was used (``record_used=True`` for models that keep one) and that the slot
counts match across arms. Save ``placed`` and the final ``held`` layout for each arm outside timing.
Use the step numbers in the rebalance log to time those full steps separately from steady-state
steps: rebalancing includes a collective reduction, a device-to-host copy, and any weight moves.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch


class Policy(Protocol):
    """``policy.rebalance@1``."""

    def place(self, tokens: torch.Tensor, physical: int, local: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def initial(logical: int, physical: int) -> list[int]:
    """The expert each slot holds at start."""
    return [*range(logical), *(i % logical for i in range(physical - logical))]


def matching(weights: Sequence[Sequence[int]]) -> list[int]:
    """Maximum-weight bipartite matching via O(W^3) integer Kuhn-Munkres (Hungarian).

    Returns ``perm`` where row ``r`` matches column ``perm[r]``, maximizing
    ``sum(weights[r][perm[r]])`` deterministically across ranks.
    """
    n = len(weights)
    if n == 0:
        return []
    max_w = max(w for row in weights for w in row)
    min_w = min(w for row in weights for w in row)
    inf = (max_w - min_w + 1) * (n * n + 1)
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = weights[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = (max_w - row_i0[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    perm = [0] * n
    for j in range(1, n + 1):
        perm[p[j] - 1] = j - 1
    return perm


def align(old_row: Sequence[int], new_row: Sequence[int], local: int, logical: int
          ) -> tuple[list[int], list[list[int]]]:
    """Permute ``new_row``'s rank-groups and intra-rank slots to minimize movement from ``old_row``.

    Ranks are matched with lexicographic integer weights ``((physical + 1) * (kept + local_clone) +
    kept) * (ranks + 1) + (r == q)``: minimize total cross-rank transfers across all ranks first,
    then total intra-rank copies, then rank re-indexings. Retained experts stay in their slots.
    """
    physical = len(new_row)
    spare = physical - logical
    ranks = physical // local
    old_counts = [Counter(old_row[r * local:(r + 1) * local]) for r in range(ranks)]
    new_counts = [Counter(new_row[q * local:(q + 1) * local]) for q in range(ranks)]
    weights: list[list[int]] = []
    for r in range(ranks):
        o_cnt = old_counts[r]
        row_w: list[int] = []
        for q in range(ranks):
            n_cnt = new_counts[q]
            kept = sum(min(o_cnt.get(e, 0), c) for e, c in n_cnt.items())
            local_clone = sum(c - min(o_cnt.get(e, 0), c) for e, c in n_cnt.items() if o_cnt.get(e, 0) > 0)
            base_w = (physical + 1) * (kept + local_clone) + kept
            row_w.append(base_w * (ranks + 1) + (1 if r == q else 0))
        weights.append(row_w)
    perm = matching(weights)
    aligned = [-1] * physical
    for r in range(ranks):
        counts = dict(new_counts[perm[r]])
        base = r * local
        free_slots: list[int] = []
        for s in range(local):
            e_old = old_row[base + s]
            if counts.get(e_old, 0) > 0:
                aligned[base + s] = e_old
                counts[e_old] -= 1
            else:
                free_slots.append(base + s)
        rem: list[int] = []
        for e in sorted(counts):
            rem.extend([e] * counts[e])
        for slot, e in zip(free_slots, rem, strict=True):
            aligned[slot] = e
    where: list[list[int]] = [[] for _ in range(logical)]
    for slot, e in enumerate(aligned):
        where[e].append(slot)
    l2p = [slots + [-1] * (spare + 1 - len(slots)) for slots in where]
    return aligned, l2p


def moves(old: Sequence[int], new: Sequence[int], local: int) -> list[tuple[int, int]]:
    """``(from slot, to slot)`` for every slot whose expert changes from ``old`` to ``new`` (the expert
    each slot holds): from a slot of the same rank that held the expert where there is one, else from
    the first slot that did. Sorted, so every rank lists the same moves in the same order."""
    where: dict[int, list[int]] = {}
    for slot, expert in enumerate(old):
        where.setdefault(expert, []).append(slot)
    out: list[tuple[int, int]] = []
    for slot, expert in enumerate(new):
        if old[slot] == expert:
            continue
        held = where[expert]
        near = [s for s in held if s // local == slot // local]
        out.append(((near or held)[0], slot))
    return sorted(out)


class Placement:
    """``expert.placement@1``."""

    def __init__(self, group: Any, policy: Policy, interval: int, window: int, extra: int) -> None:
        if interval < 0 or extra < 0 or (interval and not 1 <= window <= interval):
            raise ValueError(f"eplb.interval = {interval}, eplb.window = {window}, eplb.extra_experts = {extra}: the "
                             "window is 1 to the interval's steps, and none is negative")
        self.group, self.policy = group, policy
        self.interval, self.window_steps, self.extra = interval, window, extra
        self.layers = self.logical = self.slots_all = self.local = 0
        self.held: torch.Tensor | None = None
        """``[layers, physical]`` on the host: the expert each slot holds."""
        self.to_physical: torch.Tensor | None = None
        """``[layers, logical, spare + 1]``: each expert's slots, ``-1`` after them."""
        self.copies: torch.Tensor | None = None
        """``[layers, logical]``: how many slots each expert has."""
        self.counts: torch.Tensor | None = None
        """``[layers, local]``: tokens each of this rank's slots took in the step so far."""
        self.window: torch.Tensor | None = None
        self.stacks: Callable[[int], Sequence[torch.Tensor]] | None = None
        self.record: torch.Tensor | None = None
        """``[layers, physical]`` int32 kept with the weights (the model's ``experts.placed``): the expert
        each slot's rows hold. Moving the rows writes it too, so whatever reads the weights later (a
        reloaded model, a reloaded placement) finds the experts where they are."""
        self.mapped = False
        """The kernels read the maps: placing is on, or the weights are not in the initial layout."""
        self.steps = 0
        self.placed = 0
        """How many times the experts were placed again."""

    @property
    def active(self) -> bool:
        return self.group.size > 1 and (self.interval > 0 or self.extra > 0)

    def slots(self, logical: int) -> int:
        """Slots of a layer of ``logical`` experts, over all ranks."""
        if not self.active:
            return logical
        ranks = self.group.size
        return -(-(logical + self.extra) // ranks) * ranks

    def start(self, layers: int, logical: int, stacks: Callable[[int], Sequence[torch.Tensor]], device: torch.device,
              record: torch.Tensor | None = None) -> None:
        """Where the experts are: as ``record`` says (``[layers, physical]``, kept with the weights and
        written where they were loaded, ``initial`` then), else in the ``initial`` layout.
        ``stacks(layer)`` are the layer's tensors with one row per slot of this rank. Called again
        whenever the weights' tensors or contents change, and by every new instance of the model."""
        self.layers, self.logical, self.stacks = layers, logical, stacks
        self.slots_all = self.slots(logical)
        self.local = self.slots_all // self.group.size
        self.steps = 0
        # ``start`` may run inside CUDA graph warmup (``torch.inference_mode``), while ``step`` and
        # ``rebalance`` change these in place from ``model.stepped`` outside it. Buffers of the same
        # shape are written in place: a graph recorded over them keeps reading them.
        with torch.inference_mode(False):
            first = torch.tensor(initial(logical, self.slots_all), dtype=torch.int64, device="cpu").expand(layers, -1)
            self.record = record if record is not None and tuple(record.shape) == (layers, self.slots_all) else None
            held = self.record.cpu().to(torch.int64) if self.record is not None else first.contiguous()
            self.held = held
            initial_layout = self.record is None or torch.equal(held, first)
            active = self.active
            self.mapped = self.group.size > 1 and (active or not initial_layout)
            if self.group.size > 1 and self.group.rank == 0:
                print(f"state.expert_placement: start: interval={self.interval} window={self.window_steps} "
                      f"extra_experts={self.extra} slots={self.slots_all} active={active} mapped={self.mapped} "
                      f"initial_layout={initial_layout} record_used={self.record is not None} placed={self.placed}",
                      file=sys.stderr, flush=True)
            if not self.mapped:
                return
            spare = self.slots_all - logical
            where: list[list[list[int]]] = []
            for row in held.tolist():
                each: list[list[int]] = [[] for _ in range(logical)]
                for slot, expert in enumerate(row):
                    each[expert].append(slot)
                where.append([slots + [-1] * (spare + 1 - len(slots)) for slots in each])
            to_physical = torch.tensor(where, dtype=torch.int32)
            copies = (to_physical >= 0).sum(-1, dtype=torch.int32)
            self.to_physical = self._put(self.to_physical, to_physical, device)
            self.copies = self._put(self.copies, copies, device)
            self.counts = self._put(self.counts, torch.zeros(layers, self.local, dtype=torch.int32), device)
            self.window = self._put(self.window, torch.zeros(max(1, self.window_steps), layers, self.local,
                                                             dtype=torch.int32), device)

    @staticmethod
    def _put(old: torch.Tensor | None, value: torch.Tensor, device: torch.device) -> torch.Tensor:
        if old is not None and old.shape == value.shape and old.device == torch.device(device):
            return old.copy_(value)
        return value.to(device)

    # ------------------------------------------------------------------ what the kernels read

    def physical(self, layer: int, indices: torch.Tensor) -> torch.Tensor:
        """The slot of each chosen expert ``[tokens, k]``: of an expert's copies, by the token's place
        in the step, so that they share its tokens."""
        assert self.to_physical is not None and self.copies is not None
        copies = self.copies[layer][indices]
        which = torch.arange(indices.shape[0], device=indices.device).unsqueeze(-1) % copies
        return self.to_physical[layer][indices, which].long()

    def maps(self, layer: int) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """What a layer's MoE kernel takes: each expert's slots ``[logical, spare + 1]`` (``-1`` after
        them), how many each has ``[logical]``, and where it adds the tokens each of this rank's slots
        took ``[local]`` (``None`` while not placing again: nothing would read the counts); three
        ``None`` where every slot holds its initial expert and nothing is placed again."""
        if not self.mapped:
            return None, None, None
        assert self.to_physical is not None and self.copies is not None and self.counts is not None
        return self.to_physical[layer], self.copies[layer], self.counts[layer] if self.interval > 0 else None

    def count(self, layer: int) -> torch.Tensor:
        """``[local]`` int32: the routed-experts kernel adds the tokens each slot of this rank took."""
        assert self.counts is not None
        return self.counts[layer]

    # ------------------------------------------------------------------ placing again

    def step(self) -> None:
        """A forward ended (on every rank: one with no rows of its own took part too)."""
        if not self.active or self.interval <= 0:
            return
        assert self.counts is not None and self.window is not None
        self.window[self.steps % self.window.shape[0]].copy_(self.counts)
        self.counts.zero_()
        self.steps += 1
        first = max(1, self.interval // 4)  # early the first time: the start's order knows nothing
        if self.steps == first or (self.steps > first and (self.steps - first) % self.interval == 0):
            self.rebalance()

    def rebalance(self) -> None:
        assert self.held is not None and self.window is not None and self.to_physical is not None \
            and self.copies is not None and self.stacks is not None
        local, rank = self.local, self.group.rank
        device = self.window.device
        steps = min(self.steps, self.window.shape[0])
        mine = self.held[:, rank * local:(rank + 1) * local].to(device)
        tokens = torch.zeros(steps, self.layers, self.logical, dtype=torch.int32, device=device)
        tokens.scatter_add_(-1, mine.expand(steps, -1, -1), self.window[:steps])
        tokens = self.group.reduce(tokens).cpu()
        raw_held, _, raw_copies = self.policy.place(tokens, self.slots_all, local)
        raw_held = raw_held.to(torch.int64)
        held = self.held.clone()
        to_physical = self.to_physical.cpu().clone()
        copies = self.copies.cpu().clone()
        moved = 0
        for layer in range(self.layers):
            if not tokens[:, layer].any():
                continue
            old_row = self.held[layer].tolist()
            aligned_row, aligned_l2p = align(old_row, raw_held[layer].tolist(), local, self.logical)
            moved += self._move(self.stacks(layer), old_row, aligned_row)
            held[layer] = torch.tensor(aligned_row, dtype=torch.int64)
            to_physical[layer] = torch.tensor(aligned_l2p, dtype=torch.int32)
            copies[layer] = raw_copies[layer]
        if rank == 0:
            before, after = self._balance(tokens, self.held, self.copies.cpu()), self._balance(tokens, held, copies)
            print(f"state.expert_placement: experts placed again at step {self.steps}: {moved} slots changed, the "
                  f"busiest rank takes {before:.3f} of an even share's tokens before, {after:.3f} after "
                  f"({self.slots_all - self.logical} spare slots a layer)", file=sys.stderr, flush=True)
        self.held = held
        self.to_physical.copy_(to_physical.to(device))
        self.copies.copy_(copies.to(device))
        if self.record is not None:  # with the weights, which now hold the experts as ``held`` says
            self.record.copy_(held.to(self.record.device, self.record.dtype))
        self.placed += 1

    def _move(self, stacks: Sequence[torch.Tensor], old: Sequence[int], new: Sequence[int]) -> int:
        """One layer's weights from the slots of ``old`` to those of ``new``."""
        plan = moves(old, new, self.local)
        if not plan:
            return 0
        local, first = self.local, self.group.rank * self.local
        between = [(src, dst) for src, dst in plan if src // local != dst // local]
        within = [(src - first, dst - first) for src, dst in plan
                  if src // local == dst // local == self.group.rank]
        for stack in stacks:
            # Read everything before anything is written: a slot may be both a source and a target.
            # Gather cross-rank rows in bounded chunks so a 96-expert rebalance never spikes multi-GiB
            # temporary collective buffers on tight GPU memory budgets.
            kept = stack[[src for src, _ in within]].clone() if within else None
            chunks: list[tuple[list[int], torch.Tensor]] = []
            for off in range(0, len(between), 16):
                batch = between[off:off + 16]
                leaving = [src - first for src, _ in batch if src // local == self.group.rank]
                arriving = [(i, dst - first) for i, (_, dst) in enumerate(batch) if dst // local == self.group.rank]
                (got,), _ = self.group.gather([stack[leaving]])
                if arriving:
                    chunks.append(([dst for _, dst in arriving], got[[i for i, _ in arriving]]))
            if kept is not None and within:
                stack[[dst for _, dst in within]] = kept
            for dsts, rows in chunks:
                stack[dsts] = rows
        return len(plan)

    def _balance(self, tokens: torch.Tensor, held: torch.Tensor, copies: torch.Tensor) -> float:
        """The busiest rank's tokens over an even share, averaged over the window's steps and the layers."""
        each = tokens.float() / copies.float().clamp_min(1).unsqueeze(0)
        ranks = each.gather(-1, held.unsqueeze(0).expand(each.shape[0], -1, -1)).unflatten(-1, (-1, self.local)).sum(-1)
        return float((ranks.max(-1).values / ranks.mean(-1).clamp_min(1e-6)).mean())


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("expert.placement@1", Placement(ctx.use("comm.group@1"), ctx.use("policy.rebalance@1"),
                                                    config["eplb.interval"], config["eplb.window"],
                                                    config["eplb.extra_experts"]))
