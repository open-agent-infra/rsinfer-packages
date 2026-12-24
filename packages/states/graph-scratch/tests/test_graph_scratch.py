"""Unit tests for ``state-graph-scratch`` (``state.graph_scratch``)."""

from __future__ import annotations

import torch

from state.graph_scratch import Descriptors, GraphPinnedScratch, ScratchPlan


def test_graph_pinned_scratch_reserve_and_reuse() -> None:
    dev = torch.device("cpu")
    arena = GraphPinnedScratch(torch.float32, floor=16, fill=0.0)
    buf = arena.reserve(dev, [8, 32, 128])
    assert buf.numel() == 128
    same = arena.get(dev, 64)
    assert same.data_ptr() == buf.data_ptr()
    grown = arena.get(dev, 256)
    assert grown.numel() == 256
    arena.close()
    assert arena.data is None


def test_scratch_plan_isolates_stream_and_layout() -> None:
    plan = ScratchPlan()
    a = plan.bind("attn", 0, "qkv", torch.bfloat16)
    b = plan.bind("attn", 0, "qkv", torch.bfloat16)
    c = plan.bind("attn", 1, "qkv", torch.bfloat16)
    assert a is b and a is not c
    plan.close()
    assert plan.arenas == {}


def test_descriptors_cache_by_layout() -> None:
    desc = Descriptors()
    t = torch.zeros(4, 4)
    calls = 0

    def make(tensor: torch.Tensor, tile: list[int]) -> tuple[int, list[int]]:
        nonlocal calls
        calls += 1
        return tensor.data_ptr(), tile

    first = desc.get(t, (2, 2), make)
    second = desc.get(t, (2, 2), make)
    assert first == second and calls == 1
    desc.clear()
    assert desc.entries == {}
