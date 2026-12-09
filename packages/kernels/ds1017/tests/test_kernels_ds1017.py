"""Standalone verification test for ``kernels-ds1017``."""

from __future__ import annotations

def test_kernels_ds1017_definitions() -> None:
    from kernels.ds1017.unit import DEFINITIONS, Unit
    assert len(DEFINITIONS) > 0 and Unit is not None
