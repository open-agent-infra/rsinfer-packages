"""Standalone verification test for ``kernels-tilelang``."""

from __future__ import annotations

def test_kernels_tilelang_unit() -> None:
    from kernels.tilelang.unit import Unit
    assert Unit is not None
