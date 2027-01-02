"""Compose a prefill-first step with page-aligned reservations for short requests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from core.contracts.policy import COMPOSE, PACING, StepView, Take

DEFAULT_SHORT_RESERVE_TOKENS = 4096


@dataclass
class PrefillFirst:
    min_chunk_tokens: int = 0
    short_reserve_tokens: int = DEFAULT_SHORT_RESERVE_TOKENS
    page_size: int = 1
    short_delta_reserve_budget: int = 0
    short_delta_max_tokens: int = 0
    short_solo_max_tokens: int = 0
    short_step_budget: int = 0
    max_head_bypass: int = 4
    prefill_interval: int = 0
    prefill_occupancy_target: int = 0
    _bypass: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)

    def defer(self, streak: int, active: int, queued: Sequence[int], budget: int) -> bool:
        interval = self.prefill_interval
        target = self.prefill_occupancy_target * len(queued)
        if interval <= 0 or not active:
            return False
        if target > 0:
            interval = max(1, (interval * min(target, active) + target - 1) // target)
        low = min(queued)
        if not streak:
            return low == 0
        early = max(12, interval // 4)
        return streak < interval and not ((low and streak >= early) or
                                         (low >= max(1, budget * 3 // 4) and streak >= max(8, early // 2)))


    def _effective_short_reserve(self, budget: int, align: int) -> int:
        explicit = self.short_delta_reserve_budget > 0
        configured = self.short_delta_reserve_budget if explicit else self.short_reserve_tokens
        if configured == -1:
            configured = min(4096, max(align, budget // 8))
        min_budget = max(2 * align, 2 if explicit else 256)
        return min(configured, budget // 2) if configured > 0 and budget >= min_budget else 0

    def _effective_short_max(self, reserve_budget: int) -> tuple[int, bool]:
        if self.short_delta_max_tokens > 0:
            return min(reserve_budget, self.short_delta_max_tokens), False
        return reserve_budget, True

    @staticmethod
    def _pick_waiting_reserve(
        waiting: Sequence[Any],
        reserve_budget: int,
        rows: int,
        min_chunk: int,
        align: int,
        *,
        max_fit_tokens: int | None = None,
        allow_chunk: bool = True,
    ) -> tuple[list[Take], set[int], int, int]:
        taken: list[Take] = []
        taken_ids: set[int] = set()
        if reserve_budget <= 0 or rows <= 0:
            return taken, taken_ids, reserve_budget, rows

        fit_cap = reserve_budget if max_fit_tokens is None else min(reserve_budget, max_fit_tokens)
        for c in waiting:
            if reserve_budget <= 0 or rows <= 0:
                break
            need = c.prompt - c.planned
            if 0 < need <= min(reserve_budget, fit_cap):
                taken.append(Take(c.request, need))
                taken_ids.add(c.request)
                reserve_budget -= need
                rows -= 1

        if allow_chunk and reserve_budget > 0 and rows > 0:
            for c in waiting:
                if c.request in taken_ids:
                    continue
                need = c.prompt - c.planned
                if need <= 0:
                    continue
                if need > reserve_budget:
                    if reserve_budget < min_chunk:
                        break
                    if align > 1:
                        n = (c.planned + reserve_budget) // align * align - c.planned
                        if n <= 0 or n < min_chunk:
                            break
                    else:
                        n = reserve_budget
                else:
                    n = need
                taken.append(Take(c.request, n))
                taken_ids.add(c.request)
                reserve_budget -= n
                rows -= 1
                break

        return taken, taken_ids, reserve_budget, rows

    def compose(self, view: StepView) -> list[Take]:
        takes: list[Take] = []
        budget, rows = view.token_budget, view.free_rows
        min_chunk = self.min_chunk_tokens
        align = max(1, self.page_size)
        short_reserve = self._effective_short_reserve(budget, align)
        fit_cap, allow_chunk = self._effective_short_max(short_reserve)

        prefilling_seq = view.prefilling
        if view.waiting and rows > 0:
            head = prefilling_seq[0] if prefilling_seq else view.waiting[0]
            old = self._bypass.get(view.domain)
            waves = old[2] if old and old[:2] == (head.request, head.planned) else 0
            if waves >= self.max_head_bypass:
                self._bypass.pop(view.domain, None)
                return [Take(head.request, min(head.prompt - head.planned, budget))]
            solo = self.short_solo_max_tokens
            if solo and (prefilling_seq or head.prompt - head.planned > solo):
                cap = min(budget, self.short_step_budget or solo)
                short, _, _, _ = self._pick_waiting_reserve(view.waiting, cap, rows, min_chunk, align,
                                                             max_fit_tokens=solo, allow_chunk=False)
                if short:
                    if old is None or old[3] != view.wave or not view.wave:
                        self._bypass[view.domain] = head.request, head.planned, waves + 1, view.wave
                    return short
            if not prefilling_seq and rows == 1 and short_reserve:
                if old is None or old[3] != view.wave or not view.wave:
                    self._bypass[view.domain] = head.request, head.planned, waves + 1, view.wave
        else:
            self._bypass.pop(view.domain, None)

        # Let admitted short tails finish inside the reserve. The FIFO head always keeps the rest.
        if short_reserve and len(prefilling_seq) > 1 and not view.waiting:
            short, selected, _, _ = self._pick_waiting_reserve(
                prefilling_seq[1:], short_reserve, len(prefilling_seq) - 1, 0, align, allow_chunk=False)
            budget -= sum(t.tokens for t in short)
            if short:
                for c in prefilling_seq:
                    if c.request in selected or not budget:
                        continue
                    take = min(c.prompt - c.planned, budget)
                    takes.append(Take(c.request, take))
                    budget -= take
                return [*takes, *short]

        if short_reserve > 0 and prefilling_seq and view.waiting and rows > 0:
            prefill_need = sum(c.prompt - c.planned for c in prefilling_seq)
            if prefill_need > budget - short_reserve:
                waiting_takes, _, reserve_budget, rows = self._pick_waiting_reserve(
                    view.waiting,
                    short_reserve,
                    rows,
                    min_chunk,
                    align,
                    max_fit_tokens=fit_cap,
                    allow_chunk=allow_chunk,
                )
                waiting_used = short_reserve - reserve_budget
                prefill_budget = budget - waiting_used
                prefill_takes: list[Take] = []
                for c in prefilling_seq:
                    if prefill_budget <= 0:
                        break
                    n = min(prefill_budget, c.prompt - c.planned)
                    prefill_takes.append(Take(c.request, n))
                    prefill_budget -= n

                takes = prefill_takes + waiting_takes
                if takes:
                    return takes

        for c in prefilling_seq:
            if budget <= 0:
                break
            n = min(budget, c.prompt - c.planned)
            takes.append(Take(c.request, n))
            budget -= n

        taken_waiting_ids: set[int] = set()
        if short_reserve > 0 and view.waiting and rows > 0 and budget > 0:
            waiting_need = sum(max(0, c.prompt - c.planned) for c in view.waiting)
            if waiting_need > budget:
                reserve_cap = min(short_reserve, budget // 2) if not takes else min(short_reserve, budget)
                reserve_rows = 1 if rows == 1 else rows - 1
                if reserve_cap > 0:
                    short_takes, taken_waiting_ids, _, _ = self._pick_waiting_reserve(
                        view.waiting,
                        reserve_cap,
                        reserve_rows,
                        min_chunk,
                        align,
                        max_fit_tokens=min(reserve_cap, fit_cap),
                        allow_chunk=False,
                    )
                    for t in short_takes:
                        takes.append(t)
                        budget -= t.tokens
                    rows -= len(short_takes)

        for c in view.waiting:
            if c.request in taken_waiting_ids:
                continue
            if budget <= 0 or rows <= 0:
                break
            need = c.prompt - c.planned
            if takes and need > budget and budget < min_chunk:
                break
            n = min(budget, need)
            takes.append(Take(c.request, n))
            budget -= n
            rows -= 1
        if takes:
            return takes
        return [Take(c.request, 1) for c in view.decoding]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        policy = PrefillFirst(page_size=config["state.kv.page_size"])
        for field in ("min_chunk_tokens", "short_reserve_tokens", "short_delta_reserve_budget", "short_delta_max_tokens",
                      "short_solo_max_tokens", "short_step_budget", "max_head_bypass"):
            key = "policy." + field
            setattr(policy, field, config[key])
            ctx.on_config(key, partial(setattr, policy, field))
        policy.prefill_interval = config["sched.prefill_interval"]
        ctx.on_config("sched.prefill_interval", partial(setattr, policy, "prefill_interval"))
        policy.prefill_occupancy_target = config["sched.prefill_occupancy_target"]
        ctx.on_config("sched.prefill_occupancy_target", partial(setattr, policy, "prefill_occupancy_target"))
        ctx.provide(COMPOSE, policy)
        ctx.provide(PACING, policy)
