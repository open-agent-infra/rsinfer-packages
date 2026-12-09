"""Standalone verification test for ``state-swa-slots``."""

from __future__ import annotations

def test_swa_slots_import() -> None:
    from state.swa_slots.unit import SlotPool, Unit
    assert SlotPool is not None and Unit is not None
