"""Standalone verification tests for ``policy-fcfs`` (``policies.fcfs``)."""

from __future__ import annotations

from typing import Any

from core.contracts.policy import ORDER, Candidate
from policies.fcfs.unit import Fcfs, Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.provided: dict[str, Any] = {}
        self.hooks: dict[str, Any] = {}

    def provide(self, service: str, obj: Any) -> None:
        self.provided[service] = obj

    def on_config(self, key: str, fn: Any) -> None:
        self.hooks[key] = fn


def test_fcfs_and_lpm_order_candidates() -> None:
    candidates = [
        Candidate(request=30, arrival=300, prompt=12, planned=8, output=0, max_tokens=16),
        Candidate(request=10, arrival=100, prompt=64, planned=0, output=0, max_tokens=16),
        Candidate(request=20, arrival=200, prompt=8, planned=4, output=0, max_tokens=16),
    ]
    assert Fcfs("fcfs").order(candidates) == [10, 20, 30]
    assert Fcfs("fcfs").order([]) == []
    assert Fcfs("lpm", bucket_tokens=1).order(candidates) == [30, 20, 10]
    assert Fcfs("spf").order(candidates) == [20, 30, 10]


def test_fcfs_unit_provides_order_service() -> None:
    ctx = _FakeCtx()
    Unit(ctx, {
        "policy.order_mode": "fcfs",
        "policy.lpm_max_wait_s": 0.0,
        "policy.lpm_bucket_tokens": 0,
    })
    assert ORDER in ctx.provided
    assert "policy.order_mode" in ctx.hooks
    svc = ctx.provided[ORDER]
    cands = [
        Candidate(request=2, arrival=20, prompt=4, planned=0, output=0, max_tokens=16),
        Candidate(request=1, arrival=5, prompt=4, planned=0, output=0, max_tokens=16),
    ]
    assert svc.order(cands) == [1, 2]
