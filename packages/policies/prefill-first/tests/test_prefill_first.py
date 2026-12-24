"""Standalone verification tests for ``policy-prefill-first`` (``policies.prefill_first``)."""

from __future__ import annotations

from typing import Any

from core.contracts.policy import COMPOSE, PACING, Candidate, StepView, Take
from policies.prefill_first.unit import PrefillFirst, Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.provided: dict[str, Any] = {}
        self.hooks: dict[str, Any] = {}

    def provide(self, service: str, obj: Any) -> None:
        self.provided[service] = obj

    def on_config(self, key: str, fn: Any) -> None:
        self.hooks[key] = fn


def test_prefill_first_prefers_prefill_then_decode_and_pacing() -> None:
    policy = PrefillFirst()
    prefill_view = StepView(
        prefilling=[Candidate(request=1, arrival=10, prompt=10, planned=4, output=0, max_tokens=16)],
        waiting=[Candidate(request=2, arrival=20, prompt=8, planned=0, output=0, max_tokens=16)],
        decoding=[Candidate(request=3, arrival=5, prompt=4, planned=4, output=1, max_tokens=16)],
        token_budget=10,
        free_rows=2,
    )
    assert policy.compose(prefill_view) == [Take(1, 6), Take(2, 4)]

    decode_view = StepView(
        prefilling=[],
        waiting=[],
        decoding=[Candidate(request=3, arrival=5, prompt=4, planned=4, output=1, max_tokens=16)],
        token_budget=10,
        free_rows=2,
    )
    assert policy.compose(decode_view) == [Take(3, 1)]

    paced = PrefillFirst(prefill_interval=3)
    assert paced.defer(streak=1, active=4, queued=[16], budget=256) is True
    assert paced.defer(streak=3, active=4, queued=[16], budget=256) is False


def test_prefill_first_unit_provides_compose_and_pacing_services() -> None:
    ctx = _FakeCtx()
    Unit(ctx, {
        "state.kv.page_size": 16,
        "policy.min_chunk_tokens": 0,
        "policy.short_delta_reserve_budget": 0,
        "policy.short_delta_max_tokens": 0,
        "policy.short_reserve_tokens": 4096,
        "policy.short_solo_max_tokens": 0,
        "policy.short_step_budget": 0,
        "policy.max_head_bypass": 4,
        "sched.prefill_interval": 0,
        "sched.prefill_occupancy_target": 0,
    })
    assert COMPOSE in ctx.provided and PACING in ctx.provided
    assert "policy.min_chunk_tokens" in ctx.hooks
    assert "sched.prefill_interval" in ctx.hooks
