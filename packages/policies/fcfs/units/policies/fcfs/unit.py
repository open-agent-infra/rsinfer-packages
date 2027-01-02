"""Arrival order, bucketed longest-prefix matching and shortest prefill with aging."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
import time
from typing import Any

from core.contracts.policy import ORDER, Candidate

DEFAULT_LPM_MAX_WAIT_SEC = 2.0
DEFAULT_LPM_BUCKET_TOKENS = 4096


class Fcfs:
    def __init__(self, mode: str = "fcfs", *, max_wait_s: float = DEFAULT_LPM_MAX_WAIT_SEC,
                 bucket_tokens: int = DEFAULT_LPM_BUCKET_TOKENS, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._seen: dict[int, tuple[float, float]] = {}
        self.mode = mode
        self.max_wait_s = max_wait_s
        self.bucket_tokens = bucket_tokens

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in {"fcfs", "lpm", "spf"}:
            raise ValueError(f"invalid policy.order_mode={value!r}")
        self._seen.clear()
        self._mode = value

    def _prune_stale(self, now: float, max_wait: float) -> None:
        ttl = max(60.0, max_wait * 10.0)
        stale = [rid for rid, (_, last) in self._seen.items() if now - last > ttl]
        for rid in stale:
            del self._seen[rid]

    def order(self, waiting: Sequence[Candidate]) -> list[int]:
        if not waiting:
            return []
        pol = self.mode
        if pol == "fcfs":
            return [c.request for c in sorted(waiting, key=lambda c: c.arrival)]
        max_wait = self.max_wait_s
        bucket = self.bucket_tokens
        spf = pol == "spf"
        if max_wait <= 0.0:
            if spf:
                return [
                    c.request
                    for c in sorted(
                        waiting,
                        key=lambda c: (
                            c.prompt - c.planned,
                            -(c.planned // bucket) if bucket > 1 else -c.planned,
                            c.arrival,
                        ),
                    )
                ]
            if bucket > 1:
                return [
                    c.request
                    for c in sorted(waiting, key=lambda c: (-(c.planned // bucket), c.arrival))
                ]
            return [
                c.request
                for c in sorted(waiting, key=lambda c: (-c.planned, c.prompt - c.planned, c.arrival))
            ]

        now = self._clock()
        seen = self._seen
        for c in waiting:
            prev = seen.get(c.request)
            if prev is None:
                seen[c.request] = (now, now)
            else:
                seen[c.request] = (prev[0], now)

        if len(seen) > max(4096, len(waiting) * 4):
            self._prune_stale(now, max_wait)

        def _sort_key(c: Candidate) -> tuple[int, float, int, int, int]:
            first_seen = seen[c.request][0]
            lpm_rank = -(c.planned // bucket) if bucket > 1 else -c.planned
            need = c.prompt - c.planned
            if now - first_seen >= max_wait:
                return (0, first_seen, c.arrival, need if spf else lpm_rank, lpm_rank if spf else need)
            if spf:
                return (1, 0.0, need, lpm_rank, c.arrival)
            if bucket > 1:
                return (1, 0.0, lpm_rank, c.arrival, 0)
            return (1, 0.0, -c.planned, need, c.arrival)

        return [c.request for c in sorted(waiting, key=_sort_key)]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        policy = Fcfs(config["policy.order_mode"], max_wait_s=config["policy.lpm_max_wait_s"],
                      bucket_tokens=config["policy.lpm_bucket_tokens"])
        ctx.on_config("policy.order_mode", partial(setattr, policy, "mode"))
        ctx.on_config("policy.lpm_max_wait_s", partial(setattr, policy, "max_wait_s"))
        ctx.on_config("policy.lpm_bucket_tokens", partial(setattr, policy, "bucket_tokens"))
        ctx.provide(ORDER, policy)
