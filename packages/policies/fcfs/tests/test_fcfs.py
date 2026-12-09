"""Standalone verification tests for ``policy-fcfs`` (``policies.fcfs``)."""

from __future__ import annotations

from typing import Any

from core.contracts.policy import ORDER, Candidate
from policies.fcfs.unit import Fcfs, Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.provided: dict[str, Any] = {}

    def provide(self, service: str, obj: Any) -> None:
        self.provided[service] = obj


def test_fcfs_orders_candidates_by_arrival_time() -> None:
    policy = Fcfs()
    candidates = [
        Candidate(request=30, arrival=300, prompt=12, planned=0, output=0, max_tokens=16),
        Candidate(request=10, arrival=100, prompt=64, planned=0, output=0, max_tokens=16),
        Candidate(request=20, arrival=200, prompt=8, planned=0, output=0, max_tokens=16),
    ]
    assert policy.order(candidates) == [10, 20, 30]
    assert policy.order([]) == []


def test_fcfs_unit_provides_order_service() -> None:
    ctx = _FakeCtx()
    Unit(ctx, {})
    assert ORDER in ctx.provided
    svc = ctx.provided[ORDER]
    cands = [
        Candidate(request=2, arrival=20, prompt=4, planned=0, output=0, max_tokens=16),
        Candidate(request=1, arrival=5, prompt=4, planned=0, output=0, max_tokens=16),
    ]
    assert svc.order(cands) == [1, 2]
