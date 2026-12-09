"""Standalone verification tests for ``policy-prefill-first`` (``policies.prefill_first``)."""

from __future__ import annotations

from typing import Any

from core.contracts.policy import COMPOSE, Candidate, StepView, Take
from policies.prefill_first.unit import PrefillFirst, Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.provided: dict[str, Any] = {}
        self.hooks: dict[str, Any] = {}

    def provide(self, service: str, obj: Any) -> None:
        self.provided[service] = obj

    def on_config(self, key: str, fn: Any) -> None:
        self.hooks[key] = fn


def test_prefill_first_prefers_prefill_then_decode() -> None:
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


def test_prefill_first_unit_provides_compose_service() -> None:
    ctx = _FakeCtx()
    Unit(ctx, {"policy.min_chunk_tokens": 0})
    assert COMPOSE in ctx.provided
    assert "policy.min_chunk_tokens" in ctx.hooks
