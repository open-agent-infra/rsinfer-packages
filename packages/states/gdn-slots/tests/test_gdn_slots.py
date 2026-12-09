"""Standalone verification tests for ``state-gdn-slots`` (``state.gdn_slots``), independent of any model package."""

from __future__ import annotations

import torch

from core.contracts.state import StateDecl
from platforms.torch_eager import TorchEagerPlatform
from state.gdn_slots.unit import MambaPool


def test_gdn_slots_standalone_lifecycle() -> None:
    pool = MambaPool(TorchEagerPlatform(), 4)
    decl = StateDecl(
        kind="gdn.slots",
        layer=0,
        tensors={"conv": ((8, 3), "f32"), "temporal": ((2, 4, 4), "f32")},
        lifetime="slot",
    )
    pool.declare([decl])
    assert pool.capacity() == 4
    assert pool.conv is not None and pool.temporal is not None
    assert pool.conv.shape == (1, 5, 8, 3)
    assert pool.temporal.shape == (1, 5, 2, 4, 4)

    pool.conv[0, 1] = 2.5
    pool.temporal[0, 1] = 7.0
    pool.copy([0], [2])
    assert torch.equal(pool.conv[0, 3], pool.conv[0, 1])
    assert torch.equal(pool.temporal[0, 3], pool.temporal[0, 1])

    pool.clear([2])
    assert bool((pool.conv[0, 3] == 0).all())
    assert bool((pool.temporal[0, 3] == 0).all())
    pool.free()
