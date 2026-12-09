"""Standalone verification tests for ``state-kv-paged`` (``state.kv_paged``), independent of any model package."""

from __future__ import annotations

import pytest
import torch

from core.contracts.state import StateDecl
from platforms.torch_eager import TorchEagerPlatform
from state.kv_paged.unit import KVPool


def test_kv_paged_standalone_lifecycle() -> None:
    pool = KVPool(TorchEagerPlatform(), page_size=4, pages=6)
    decl = StateDecl(
        kind="kv.paged",
        layer=0,
        tensors={"k": ((4, 2, 8), "f32"), "v": ((4, 2, 8), "f32")},
        lifetime="request",
        tokens_per_item=4,
    )
    pool.declare([decl])
    assert pool.capacity() == 6
    k = pool.bind(0).k
    assert k.shape == (7 * 4, 2, 8)
    assert list(pool.scratch()) == [-1]

    k[pool.slots([1])] = 3.25
    pool.copy([1], [4])
    assert torch.equal(k[pool.slots([4])], k[pool.slots([1])])

    with pytest.raises(ValueError, match="pages of 8 tokens, not kv.paged 4"):
        KVPool(TorchEagerPlatform(), page_size=8, pages=4).declare([decl])
    pool.free()
