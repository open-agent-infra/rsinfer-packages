"""Unit tests for ``state-collectives`` (``state.collectives``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from state.collectives.unit import Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.provided: dict[str, Any] = {}
        self.group = SimpleNamespace(size=1, rank=0, device_group=None)

    def use(self, svc: str) -> Any:
        assert svc == "comm.group@1"
        return self.group

    def provide(self, svc: str, obj: Any) -> None:
        self.provided[svc] = obj


def test_collectives_unit_provides_service_with_empty_pcie_ipc() -> None:
    ctx = _FakeCtx()
    unit = Unit(ctx, {"comm.pcie_ipc": {}})
    assert ctx.provided["state.collectives@1"] is unit
    assert unit.group is ctx.group
