"""Self-contained catalog & manifest verification for ``packages/kernels/ergo-gpu``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from core.common.framework import FrameworkModules
from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.kernels.unit import KernelCatalog
from core.manifest.checks import check_tree
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec

ENGINE = assembled_engine()
CATALOG = UnitId("core.kernels")
REFERENCE = UnitId("kernels.reference")
ERGO_REF = UnitId("kernels.ergo")
ERGO_GPU = UnitId("kernels.ergo_gpu")


def _spec(uid: UnitId) -> UnitSpec:
    return UnitSpec(load_manifest(ENGINE / Path(*uid.split(".")) / "unit.toml").unwrap())


def test_ergo_gpu_passes_manifest_rules() -> None:
    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert [e for e in errors if e.subject in (CATALOG, REFERENCE, ERGO_REF, ERGO_GPU)] == []


def test_ergo_gpu_unit_loads_and_registers_cleanly() -> None:
    rt = UnitRuntime(PROC, platform=TorchEagerPlatform())
    rt.load_process_plan(
        ProcessPlan(PROC, Identity("k"), [_spec(CATALOG), _spec(REFERENCE), _spec(ERGO_REF), _spec(ERGO_GPU)])
    ).unwrap()
    try:
        cat_unit = rt.instance(CATALOG)
        assert cat_unit is not None
        cat: KernelCatalog = getattr(cat_unit, "catalog")
        assert "kernels.ergo" in cat.sources()
        assert rt.instance(ERGO_GPU) is not None
        if any("cuda" in getattr(d, "capabilities", ()) for d in TorchEagerPlatform().devices()):
            assert "kernels.ergo_gpu" in cat.sources()
    finally:
        rt.unload_all().unwrap()


def test_dspark_swiglu_overflow_preserves_persistent_act_storage(monkeypatch: Any) -> None:
    from kernels.ergo_gpu.sm103_dspark_swiglu import DSparkSwigluRuntime, _DeviceState, _SplitActivation

    st = object.__new__(_DeviceState)
    st.device = torch.device("cpu")
    st.max_m = 16
    st.reducer = object.__new__(_SplitActivation)
    storage = torch.empty(16 * 2112, dtype=torch.bfloat16)
    st.act_storage = storage
    st.act = storage[: 16 * 2048].view(16, 2048)
    st.large_act = storage.view(16, 2112)[:, :2048]
    ptr = storage.data_ptr()

    in_bounds = st.act_buffer(8)
    assert in_bounds.shape == (8, 2048) and in_bounds.data_ptr() == st.act.data_ptr()
    in_bounds_large = st.act_buffer(8, large=True)
    assert in_bounds_large.shape == (8, 2048) and in_bounds_large.stride() == (2112, 1)
    assert in_bounds_large.data_ptr() == st.large_act.data_ptr()

    ov_small = st.act_buffer(24, large=False)
    ov_large = st.act_buffer(24, large=True)
    assert ov_small.shape == (24, 2048) and ov_small.stride() == (2048, 1)
    assert ov_large.shape == (24, 2048) and ov_large.stride() == (2112, 1)
    assert ov_small.data_ptr() != ptr and ov_large.data_ptr() != ptr
    assert st.act_storage.data_ptr() == ptr and st.max_m == 16

    # Capture guard: m > max_m during stream capture reaches line 612 and returns None without mutating act_storage.
    class _FakeCudaTensor:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2
        device = torch.device("cuda", 0)

        def __init__(self, shape: tuple[int, int]) -> None:
            self.shape = shape

        def is_contiguous(self) -> bool:
            return True

    seen: list[str] = []

    def _fake_state(_dev: torch.device) -> _DeviceState:
        seen.append("state")
        return st

    def _fake_capturing() -> bool:
        seen.append("capturing")
        return True

    rt = DSparkSwigluRuntime()
    monkeypatch.setattr(rt, "_get_state", _fake_state)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _fake_capturing)
    x: Any = _FakeCudaTensor((24, 8192))
    w_gu: Any = _FakeCudaTensor((4096, 8192))
    w_dn: Any = _FakeCudaTensor((8192, 2048))
    assert rt.run(x, w_gu, w_dn) is None
    assert seen == ["state", "capturing"]
    assert st.act_storage.data_ptr() == ptr and st.max_m == 16


def test_dspark_attn_overflow_preserves_graph_captured_arena() -> None:
    try:
        from kernels.ergo_gpu.sm103_dspark_attn import (
            DSparkPagedAttnScratch,
            _DeviceArena,
            can_use_sm103_dspark_attn,
            run_dspark_paged_block_attn_sm103,
        )
    except ImportError:
        return

    # CPU/device-independent arena overflow contract: persistent attributes must never be replaced.
    arena = object.__new__(_DeviceArena)
    arena.device = torch.device("cpu")
    arena.layer = 0
    arena.outputs = torch.empty((5, 4, 8, 8, 128), dtype=torch.bfloat16)
    arena.part = torch.empty((12, 64, 128), dtype=torch.bfloat16)
    arena.stats = torch.empty((12, 64), dtype=torch.float32)
    arena.den = torch.empty_like(arena.stats)
    arena.pages = torch.empty(4 * 8 + 512, dtype=torch.int32)
    arena.length = torch.empty(4, dtype=torch.int32)
    arena.query = torch.empty((4, 64, 128), dtype=torch.bfloat16)
    arena.ctx = torch.empty_like(arena.query)
    arena.counter = torch.zeros(4 * 64, dtype=torch.int32)

    pinned_ptrs = (
        arena.outputs.data_ptr(),
        arena.part.data_ptr(),
        arena.stats.data_ptr(),
        arena.den.data_ptr(),
        arena.pages.data_ptr(),
        arena.length.data_ptr(),
        arena.query.data_ptr(),
        arena.ctx.data_ptr(),
        arena.counter.data_ptr(),
    )

    out_ok = arena.next_out(4)
    assert out_ok.shape == (4, 8, 8, 128) and arena.layer == 1
    out_ov = arena.next_out(5)
    assert out_ov.shape == (5, 8, 8, 128) and arena.layer == 1 and out_ov.data_ptr() != pinned_ptrs[0]

    part_ov, stats_ov, den_ov = arena.split_buffers(15, need_den=True)
    assert part_ov.shape == (15, 64, 128) and stats_ov.shape == (15, 64) and den_ov.shape == (15, 64)
    assert part_ov.data_ptr() != pinned_ptrs[1]

    pages_ov, len_ov, q_ov, ctx_ov, cnt_ov, transient = arena.decode_buffers(6, 16, pack_q=True, need_ctx=True)
    assert transient and pages_ov.shape == (6, 16) and len_ov.shape == (6,)
    assert q_ov is not None and q_ov.shape == (6, 64, 128)
    assert ctx_ov is not None and ctx_ov.shape == (6, 64, 128)
    assert cnt_ov.shape == (256 * 64,)

    assert (
        arena.outputs.data_ptr(),
        arena.part.data_ptr(),
        arena.stats.data_ptr(),
        arena.den.data_ptr(),
        arena.pages.data_ptr(),
        arena.length.data_ptr(),
        arena.query.data_ptr(),
        arena.ctx.data_ptr(),
        arena.counter.data_ptr(),
    ) == pinned_ptrs

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 10:
        return

    # Full SM100+ CUDA Graph replay verification across both _run_raw and _run_decode after b=257 eager overflows.
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    scratch = DSparkPagedAttnScratch()
    st: Any = scratch.get_arena(device)
    ptrs_before = (
        st.arena.data_ptr(),
        st.outputs.data_ptr(),
        st.part.data_ptr(),
        st.stats.data_ptr(),
        st.den.data_ptr(),
        st.pages.data_ptr(),
        st.length.data_ptr(),
        st.query.data_ptr(),
        st.ctx.data_ptr(),
        st.counter.data_ptr(),
    )

    def _make(b: int, cap: int = 64, *, ends_val: int = 64) -> tuple[torch.Tensor, ...]:
        q = torch.randn((b, 8, 8, 128), device=device, dtype=torch.bfloat16) * 0.1
        kb = torch.randn((b, 8, 1, 128), device=device, dtype=torch.bfloat16) * 0.1
        vb = torch.randn((b, 8, 1, 128), device=device, dtype=torch.bfloat16) * 0.1
        kp = torch.randn((64, 16, 1, 128), device=device, dtype=torch.bfloat16) * 0.1
        vp = torch.randn((64, 16, 1, 128), device=device, dtype=torch.bfloat16) * 0.1
        tab = (torch.arange(cap, device=device, dtype=torch.int32) % 64).unsqueeze(0).repeat(b + 1, 1).contiguous()
        rows1 = torch.arange(1, b + 1, device=device, dtype=torch.int32)
        ends = torch.full((b,), ends_val, device=device, dtype=torch.int32)
        return q, kb, vb, kp, vp, tab, rows1, ends

    try:
        scale = 128.0**-0.5

        # 1. Capture _run_raw graph (b=1, cap=64 -> exercises st.part/stats/den/outputs).
        q1, kb1, vb1, kp1, vp1, tab1, rows1, ends1 = _make(1)
        assert can_use_sm103_dspark_attn(q1, kb1, kp1, page_size=16)
        ref_raw = run_dspark_paged_block_attn_sm103(
            q1, kb1, vb1, kp1, vp1, tab1, rows1, ends1, 64, scale, True, scratch=scratch
        ).clone()
        out_raw = torch.empty_like(q1)
        g_raw = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_raw):
            out_raw.copy_(run_dspark_paged_block_attn_sm103(
                q1, kb1, vb1, kp1, vp1, tab1, rows1, ends1, 64, scale, True, scratch=scratch
            ))

        # 2. Capture _run_decode graph (b=32, cap=64, 2 layers with pack_pages=True/False -> exercises
        #    st.pages/length/query/ctx/counter/outputs).
        q32, kb32, vb32, kp32, vp32, tab32, rows32, ends32 = _make(32)
        ref_dec0 = run_dspark_paged_block_attn_sm103(
            q32, kb32, vb32, kp32, vp32, tab32, rows32, ends32, 64, scale, True, scratch=scratch, pack_pages=True
        ).clone()
        ref_dec1 = run_dspark_paged_block_attn_sm103(
            q32, kb32, vb32, kp32, vp32, tab32, rows32, ends32, 64, scale, True, scratch=scratch, pack_pages=False
        ).clone()
        out_dec0, out_dec1 = torch.empty_like(q32), torch.empty_like(q32)
        g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec):
            out_dec0.copy_(run_dspark_paged_block_attn_sm103(
                q32, kb32, vb32, kp32, vp32, tab32, rows32, ends32, 64, scale, True, scratch=scratch, pack_pages=True
            ))
            out_dec1.copy_(run_dspark_paged_block_attn_sm103(
                q32, kb32, vb32, kp32, vp32, tab32, rows32, ends32, 64, scale, True, scratch=scratch, pack_pages=False
            ))

        # 3. Eager overflows:
        #    (a) reqs_overflow=True on _run_decode with pack_pages=True and pack_pages=False
        #    (b) split-K fallback (kp.shape[0] % 16 != 0) with total_parts = 3 * 257 = 771 > 768
        #    (c) pages_overflow=True + reqs_overflow=True (cap=32768 -> npages=2048, need_pages=526,848 > 525,312)
        q_big, kb_big, vb_big, kp_big, vp_big, tab_big, rows_big, ends_big = _make(257)
        out_big_0 = run_dspark_paged_block_attn_sm103(
            q_big, kb_big, vb_big, kp_big, vp_big, tab_big, rows_big, ends_big,
            64, scale, True, scratch=scratch, pack_pages=True,
        )
        out_big_1 = run_dspark_paged_block_attn_sm103(
            q_big, kb_big, vb_big, kp_big, vp_big, tab_big, rows_big, ends_big,
            64, scale, True, scratch=scratch, pack_pages=False,
        )
        assert torch.equal(out_big_0, out_big_1)

        kp_split = kp_big.reshape(-1, 1, 128)[:65]
        vp_split = vp_big.reshape(-1, 1, 128)[:65]
        out_big_split = run_dspark_paged_block_attn_sm103(
            q_big, kb_big, vb_big, kp_split, vp_split, tab_big, rows_big, ends_big,
            64, scale, True, scratch=scratch,
        )
        torch.testing.assert_close(out_big_0, out_big_split, atol=2e-2, rtol=2e-2)

        tab_pages_ov = (
            (torch.arange(32768, device=device, dtype=torch.int32) % 64)
            .unsqueeze(0)
            .repeat(258, 1)
            .contiguous()
        )
        out_pages_ov = run_dspark_paged_block_attn_sm103(
            q_big, kb_big, vb_big, kp_big, vp_big, tab_pages_ov, rows_big, ends_big,
            32768, scale, True, scratch=scratch, pack_pages=False,
        )
        torch.testing.assert_close(out_pages_ov, out_big_split, atol=2e-2, rtol=2e-2)

        # Verify trtllm_workspace keeps self.arena pinned and grows transiently past 256 requests.
        assert st.trtllm_workspace(256).data_ptr() == st.arena.data_ptr()
        ws_big = st.trtllm_workspace(257)
        assert ws_big.data_ptr() != st.arena.data_ptr() and ws_big.numel() > st.arena.numel()
        del ws_big
        torch.cuda.synchronize()

        assert (
            st.arena.data_ptr(),
            st.outputs.data_ptr(),
            st.part.data_ptr(),
            st.stats.data_ptr(),
            st.den.data_ptr(),
            st.pages.data_ptr(),
            st.length.data_ptr(),
            st.query.data_ptr(),
            st.ctx.data_ptr(),
            st.counter.data_ptr(),
        ) == ptrs_before

        out_raw.zero_()
        out_dec0.zero_()
        out_dec1.zero_()
        g_raw.replay()
        g_dec.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_raw, ref_raw)
        assert torch.equal(out_dec0, ref_dec0)
        assert torch.equal(out_dec1, ref_dec1)
    finally:
        scratch.close()
