"""Standalone verification tests for ``state-kv-paged`` (``state.kv_paged``), independent of any model package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch

from core.contracts.state import StateDecl
from platforms.torch_eager import TorchEagerPlatform
from state.kv_paged.unit import KVPool


def _decl(layer: int, entries: int = 4) -> StateDecl:
    return StateDecl(
        kind="kv.paged",
        layer=layer,
        tensors={"k": ((entries, 2, 8), "f32"), "v": ((entries, 2, 8), "f32")},
        lifetime="request",
        tokens_per_item=4,
    )


def _empty_cache_calls(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    calls: list[None] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(None))
    return calls


@dataclass
class _Holder:
    pages: int
    asleep: bool = False

    def items(self, kind: str) -> int:
        assert kind == "kv.paged"
        return self.pages


def test_kv_paged_standalone_lifecycle() -> None:
    pool = KVPool(TorchEagerPlatform(), page_size=4, pages=6)
    decl = _decl(0)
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


def test_kv_paged_reconcile_layers_at_constant_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _empty_cache_calls(monkeypatch)
    pool = KVPool(TorchEagerPlatform(), page_size=4, pages=6)
    d0, d1, d2 = _decl(0), _decl(1), _decl(2)
    pool.declare([d0, d1])
    k0, v0 = pool.bind(0).k, pool.bind(0).v
    removed_bufs = list(pool.allocated[1])
    gen0 = pool.generation
    calls.clear()

    pool.declare([d0])
    assert all(buf.data is None for buf in removed_bufs)
    assert pool.decls.keys() == pool.tensors.keys() == pool.allocated.keys() == {0}
    assert pool.generation == gen0 + 1
    assert len(calls) == 1
    assert pool.bind(0).k is k0 and pool.bind(0).v is v0

    pool.declare([d0])
    assert pool.generation == gen0 + 1
    assert len(calls) == 1

    pool.declare([d0, d2])
    assert pool.generation == gen0 + 2
    assert pool.decls.keys() == pool.tensors.keys() == pool.allocated.keys() == {0, 2}
    assert pool.bind(0).k is k0 and pool.bind(0).v is v0
    assert pool.bind(2).k.shape == (7 * 4, 2, 8)

    empty_layer = StateDecl(kind="kv.paged", layer=3, tensors={}, lifetime="request", tokens_per_item=4)
    pool.declare([d0, d2, empty_layer])
    gen_with_empty = pool.generation
    pool.declare([d0, d2])
    assert pool.decls.keys() == pool.tensors.keys() == pool.allocated.keys() == {0, 2}
    assert pool.generation == gen_with_empty + 1
    pool.free()


def test_kv_paged_generation_advances_before_alloc(monkeypatch: pytest.MonkeyPatch) -> None:
    platform = TorchEagerPlatform()
    pool = KVPool(platform, page_size=4, pages=6)
    d0, d1, d2 = _decl(0), _decl(1), _decl(2)
    pool.declare([d0])
    k0, gen0 = pool.bind(0).k, pool.generation

    orig_alloc = platform.alloc
    remaining = 2  # allow layer 1's k and v, then OOM on layer 2

    def _flaky_alloc(*args: Any, **kwargs: Any) -> Any:
        nonlocal remaining
        if remaining == 0:
            raise torch.OutOfMemoryError("simulated OOM")
        remaining -= 1
        return orig_alloc(*args, **kwargs)

    monkeypatch.setattr(platform, "alloc", _flaky_alloc)
    with pytest.raises(torch.OutOfMemoryError, match="simulated OOM"):
        pool.declare([d0, d1, d2])
    assert 1 in pool.decls and 2 not in pool.decls
    assert pool.generation == gen0 + 1
    assert pool.bind(0).k is k0
    pool.free()


def test_kv_paged_declare_empty_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _empty_cache_calls(monkeypatch)
    pool = KVPool(TorchEagerPlatform(), page_size=4, pages=6)
    d0 = _decl(0)
    pool.declare([d0])
    bufs0 = list(pool.allocated[0])
    gen0 = pool.generation
    calls.clear()

    pool.declare([])
    assert all(buf.data is None for buf in bufs0)
    assert not pool.decls and not pool.tensors and not pool.allocated
    assert pool.capacity() == 0
    assert pool.generation == gen0 + 1
    assert len(calls) == 1

    pool.declare([])
    assert pool.capacity() == 0
    assert pool.generation == gen0 + 1
    assert len(calls) == 1

    pool.declare([d0])
    assert pool.capacity() == 6
    assert pool.bind(0).k.shape == (7 * 4, 2, 8)
    pool.free()


def test_kv_paged_validation_failures_preserve_existing_state() -> None:
    holder = _Holder(pages=6)
    pool = KVPool(TorchEagerPlatform(), page_size=4, pages=0, holder=holder)
    d0 = _decl(0)
    pool.declare([d0])
    k0, v0, gen0 = pool.bind(0).k, pool.bind(0).v, pool.generation

    holder.pages = 8  # pending resize must not drop live buffers before validation
    with pytest.raises(ValueError, match="duplicate layer declaration 0"):
        pool.declare([d0, d0])

    for bad_shape in ((0, 2, 8), (-4, 2, 8), ()):
        bad = StateDecl(
            kind="kv.paged",
            layer=1,
            tensors={"k": (bad_shape, "f32")},
            lifetime="request",
            tokens_per_item=4,
        )
        with pytest.raises(ValueError, match="entries a page"):
            pool.declare([d0, bad])

    for bad_pages in (0, -2):
        holder.pages = bad_pages
        with pytest.raises(RuntimeError, match="invalid page count"):
            pool.declare([d0, _decl(1)])

    assert pool.capacity() == 6
    assert pool.generation == gen0
    assert pool.decls.keys() == pool.tensors.keys() == pool.allocated.keys() == {0}
    assert pool.bind(0).k is k0 and pool.bind(0).v is v0

    for bad_pages in (0, -1):
        bad_pool = KVPool(TorchEagerPlatform(), page_size=4, pages=bad_pages)
        with pytest.raises(RuntimeError, match="invalid page count"):
            bad_pool.declare([d0])
        assert not bad_pool.decls and not bad_pool.allocated and bad_pool.generation == 0

    pool.free()
