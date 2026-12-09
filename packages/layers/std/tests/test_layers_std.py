"""Standalone verification test for ``layers-std``."""

from __future__ import annotations

def test_layers_std_imports() -> None:
    import layers.attn.unit as attn_u
    import layers.gdn.unit as gdn_u
    assert hasattr(attn_u, 'Unit')
    assert hasattr(gdn_u, 'Unit')
