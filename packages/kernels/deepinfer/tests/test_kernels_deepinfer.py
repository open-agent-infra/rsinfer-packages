"""Standalone verification test for ``kernels-deepinfer``."""

from __future__ import annotations

def test_kernels_deepinfer_unit() -> None:
    from kernels.deepinfer.unit import Unit
    assert Unit is not None
