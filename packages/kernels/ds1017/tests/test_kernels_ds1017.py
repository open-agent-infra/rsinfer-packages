"""Standalone verification test for ``kernels-ds1017``."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _AllocTracker(TorchDispatchMode):
    """Records the largest tensor allocated outside ``ignored_storage`` during dispatch."""

    def __init__(self, ignored_storage: int) -> None:
        super().__init__()
        self.ignored_storage = ignored_storage
        self.max_bytes = 0

    def _record(self, obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            if obj.untyped_storage().data_ptr() != self.ignored_storage:
                self.max_bytes = max(self.max_bytes, obj.numel() * obj.element_size())
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                self._record(item)

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        self._record(out)
        return out


def test_kernels_ds1017_definitions() -> None:
    from kernels.ds1017.unit import DEFINITIONS, Unit
    assert len(DEFINITIONS) > 0 and Unit is not None


def test_load_keys_avoids_pool_copy() -> None:
    from kernels import ds1017_compose as compose
    from kernels import ds1017_formats as formats

    gen = torch.Generator().manual_seed(0)
    pages, entries, dim = 256, 64, 128
    rec_bytes = dim // 2 + dim // formats.BLOCK
    cache = torch.randint(0, 256, (pages * entries, rec_bytes), dtype=torch.uint8, generator=gen)
    segments = torch.tensor(
        [
            [3, 2, 7, 4],      # 5 entries -> dst [4..8]
            [199, 60, 64, 0],  # 4 entries -> dst [0..3]
            [0, 0, 2, 9],      # 2 entries -> dst [9..10]
        ],
        dtype=torch.int32,
    )
    total = 11

    src, dst = compose.expand(segments, entries, total)
    held, held_scales = formats.key_sections(cache, entries, dim)
    ref_data = torch.zeros(total, dim // 2, dtype=torch.uint8)
    ref_scales = torch.zeros(total, dim // formats.BLOCK, dtype=torch.uint8)
    ref_data[dst] = held.flatten(0, 1)[src]
    ref_scales[dst] = held_scales.flatten(0, 1)[src]

    tracker = _AllocTracker(cache.untyped_storage().data_ptr())
    with tracker:
        data, scales = compose.load_keys(cache, entries, segments, total, dim)

    assert torch.equal(data, ref_data) and torch.equal(scales, ref_scales)
    assert tracker.max_bytes < cache.numel() // 10, (
        f"load_keys materialized {tracker.max_bytes} bytes (pool={cache.numel()} bytes)"
    )


def test_index_topk_paged_avoids_pool_copy_and_handles_empty_width() -> None:
    from kernels import ds1017_compose as compose
    from kernels import ds1017_formats as formats
    from kernels.ds1017 import ops

    gen = torch.Generator().manual_seed(42)
    pages, entries, dim = 256, 64, 128
    heads = 2
    rec_bytes = dim // 2 + dim // formats.BLOCK
    cache = torch.zeros((pages * entries, rec_bytes), dtype=torch.uint8)

    rows_list: list[int] = []
    for p in (0, 5, 42, 137, 255):
        rows_list.extend(range(p * entries, p * entries + 24))
    rows = torch.tensor(rows_list, dtype=torch.int64)
    key_vals = torch.randn((rows.shape[0], dim), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    compose.write(cache, rows, key_vals, "key", entries)

    q_vals = torch.randn((3, heads, dim), generator=gen, dtype=torch.float32)
    q_data, q_scales = formats.quantize_fp4(q_vals)
    weights = torch.rand((3, heads), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    block_table = torch.tensor([[10000, 10000], [5, 10000], [137, 42]], dtype=torch.int32)
    lens = torch.tensor([0, 5, 19], dtype=torch.int32)
    width, topk, topk_blocks, block = 20, 8, 2, 4

    def ref_index_topk_paged(mode: str, candidates: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        j = torch.arange(width)
        phys = torch.where(j < lens[:, None], block_table.long()[:, j // entries] * entries + j % entries, 0)
        held, held_scales = formats.key_sections(cache, entries, dim)
        keys = compose._values(held.flatten(0, 1)[phys], held_scales.flatten(0, 1)[phys])
        score = ops.PIECES.index_score(compose._values(q_data, q_scales)[:, None], keys, weights[:, None])[:, 0]
        best, chosen = compose._choose(
            ops.PIECES, score, lens[:, None].long(), topk, mode, candidates, topk_blocks, block
        )
        return torch.where(best >= 0, phys.gather(1, best.clamp_min(0)), compose.NONE), chosen

    cand_ref: torch.Tensor | None = None
    for mode in ("dense", "source", "user"):
        ref_idx, ref_cand = ref_index_topk_paged(mode, cand_ref if mode == "user" else None)
        tracker = _AllocTracker(cache.untyped_storage().data_ptr())
        with tracker:
            got_idx, got_cand = compose.index_topk_paged(
                ops.PIECES, q_data, q_scales, weights, cache, entries, block_table, lens,
                width, topk, mode, cand_ref if mode == "user" else None, topk_blocks, block,
            )
        assert torch.equal(got_idx, ref_idx), f"mismatch in mode={mode}"
        if ref_cand is None:
            assert got_cand is None
        else:
            assert got_cand is not None and torch.equal(got_cand, ref_cand)
            cand_ref = got_cand
        assert tracker.max_bytes < cache.numel() // 10, (
            f"index_topk_paged(mode={mode}) materialized {tracker.max_bytes} bytes (pool={cache.numel()} bytes)"
        )

    for empty_topk in (0, 8):
        out_dense, cand_dense = compose.index_topk_paged(
            ops.PIECES, q_data, q_scales, weights, cache, entries, block_table,
            torch.zeros_like(lens), 0, empty_topk, "dense", None, topk_blocks, block,
        )
        assert out_dense.shape == (3, empty_topk) and bool((out_dense == compose.NONE).all()) and cand_dense is None
        out_src, cand_src = compose.index_topk_paged(
            ops.PIECES, q_data, q_scales, weights, cache, entries, block_table,
            torch.zeros_like(lens), 0, empty_topk, "source", None, topk_blocks, block,
        )
        assert out_src.shape == (3, empty_topk) and bool((out_src == compose.NONE).all())
        assert cand_src is not None and cand_src.shape == (3, topk_blocks) and bool((cand_src == compose.NONE).all())


def test_nvlink_engram_overflow_preserves_pinned_buffers(monkeypatch: Any) -> None:
    try:
        import kernels.ds1017_triton as ds_triton
        from kernels.ds1017_triton import NvlinkEngram
    except ImportError:
        return

    buf = object.__new__(NvlinkEngram)
    buf.device = torch.device("cpu")
    buf.num_ranks = 2
    buf.num_layers = 2
    buf.cols = 4
    buf.hidden = 32
    buf.words_w = 4
    buf.words_s = 1
    buf.max_tokens = 4
    buf.w_ptrs = torch.zeros(4, dtype=torch.int64)
    buf.s_ptrs = torch.zeros(4, dtype=torch.int64)
    buf.part_rows = torch.ones(2, dtype=torch.int64)
    buf.out_w = torch.empty((2, 4, 4 * 32), dtype=torch.uint8)
    buf.out_s_flat = torch.empty((2 * 4 * 1 * 4,), dtype=torch.int32)
    ptrs = (buf.out_w.data_ptr(), buf.out_s_flat.data_ptr())

    buf.ensure_capacity(16)
    assert (buf.out_w.data_ptr(), buf.out_s_flat.data_ptr()) == ptrs and buf.max_tokens == 4

    calls: list[tuple[torch.Tensor, torch.Tensor, int, int, int]] = []

    class _FakeKernel:
        def __getitem__(self, _grid: Any) -> Any:
            def _launch(*args: Any, **_kwargs: Any) -> None:
                # args: ids, s0, s1, s2, w_ptrs, s_ptrs, part_rows, out_w, out_s_view, n, out_w_cap, m_pad
                calls.append((args[7], args[8], int(args[9]), int(args[10]), int(args[11])))
            return _launch

    monkeypatch.setattr(ds_triton, "_nvlink_engram_fetch_kernel", _FakeKernel())
    monkeypatch.setattr(ds_triton.deep_gemm, "get_tma_aligned_size", lambda n, _a: ((n + 3) // 4) * 4)

    # In-bounds fetch reuses pinned buffers with out_w_cap == max_tokens.
    hooks_in = buf.fetch(torch.zeros((3, 2, 4), dtype=torch.int64))
    assert len(hooks_in) == 2 and calls[-1][0].data_ptr() == ptrs[0] and calls[-1][3] == 4
    w0, s0 = hooks_in[0]()
    assert w0.shape == (3, 128) and w0.dtype == torch.float8_e4m3fn and s0.shape == (3, 4)

    # Overflow fetch allocates transient buffers with out_w_cap == n and leaves pinned buffers untouched.
    hooks_ov = buf.fetch(torch.zeros((8, 2, 4), dtype=torch.int64))
    assert len(hooks_ov) == 2 and calls[-1][0].data_ptr() != ptrs[0] and calls[-1][1].data_ptr() != ptrs[1]
    assert calls[-1][2] == 8 and calls[-1][3] == 8 and calls[-1][4] == 8
    w_ov, s_ov = hooks_ov[1]()
    assert w_ov.shape == (8, 128) and w_ov.dtype == torch.float8_e4m3fn and s_ov.shape == (8, 4)
    assert (buf.out_w.data_ptr(), buf.out_s_flat.data_ptr()) == ptrs and buf.max_tokens == 4
