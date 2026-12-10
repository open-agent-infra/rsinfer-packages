"""Self-contained CPU unit tests for ``packages/kernels/ergo`` (``kernels.ergo`` + ``kernels.ergo_formats``)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from core.common.framework import FrameworkModules
from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.kernels.unit import KernelCatalog
from core.manifest.checks import check_tree
from kernels import ergo_formats as formats
from kernels.ergo import ops as ergo_ops
from kernels.ergo.unit import DEFINITIONS as ERGO_DEFINITIONS
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec

ENGINE = assembled_engine()
CATALOG = UnitId("core.kernels")
REFERENCE = UnitId("kernels.reference")
ERGO_KERNELS = UnitId("kernels.ergo")


def _spec(uid: UnitId) -> UnitSpec:
    return UnitSpec(load_manifest(ENGINE / Path(*uid.split(".")) / "unit.toml").unwrap())


def test_ergo_kernels_unit_loads_and_passes_manifest_rules() -> None:
    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert [e for e in errors if e.subject in (CATALOG, REFERENCE, ERGO_KERNELS)] == []

    rt = UnitRuntime(PROC, platform=TorchEagerPlatform())
    rt.load_process_plan(ProcessPlan(PROC, Identity("k"), [_spec(CATALOG), _spec(REFERENCE), _spec(ERGO_KERNELS)])).unwrap()
    try:
        cat_unit = rt.instance(CATALOG)
        assert cat_unit is not None
        cat: KernelCatalog = getattr(cat_unit, "catalog")
        assert "kernels.ergo" in cat.sources()
        defined = {d.name for d in cat.definitions()}
        for name, *_ in ERGO_DEFINITIONS:
            assert name in defined
            assert cat.select(name, {}).solution == f"reference.{name}"
    finally:
        rt.unload_all().unwrap()


def test_ergo_residual_alpha_beta_tail_stability() -> None:
    s = torch.tensor([-20.0, -2.0, 0.0, 1.0, 5.0, 15.0, 30.0], dtype=torch.float32)
    alpha, beta = formats.ergo_residual_alpha_beta(s)
    s64 = s.double()
    beta64 = torch.sigmoid(s64)
    alpha64 = torch.sqrt(1.0 - beta64 * beta64)
    torch.testing.assert_close(beta.double(), beta64, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(alpha.double(), alpha64, rtol=1e-5, atol=1e-7)
    assert torch.all(alpha > 0)


def test_mxfp4_quantize_dequantize_roundtrip() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 32, 64, dtype=torch.float32)
    packed, scales = formats.quantize_mxfp4(x, block=32)
    assert packed.dtype == torch.uint8 and scales.dtype == torch.uint8
    assert packed.shape == (4, 32, 32)
    recon = formats.dequant_mxfp4(packed, scales, dtype=torch.float32)
    assert recon.shape == x.shape
    cos = F.cosine_similarity(x.flatten(), recon.flatten(), dim=0)
    assert float(cos) > 0.96


def test_interleaved_rope_matches_view_as_complex() -> None:
    torch.manual_seed(0)
    t, hq, hkv, hd = 11, 4, 2, 16
    q = torch.randn(t, hq, hd, dtype=torch.bfloat16)
    k = torch.randn(t, hkv, hd, dtype=torch.bfloat16)
    qw = torch.ones(hd, dtype=torch.float32)
    kw = torch.ones(hd, dtype=torch.float32)
    pos = torch.arange(t, dtype=torch.int64)

    q_out, k_out = ergo_ops.qk_norm_rope(q, k, qw, kw, pos, eps=1e-12, apply_rope=True, rope_theta=1e6)

    inv_freq = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    cis = torch.polar(torch.ones(t, hd // 2, dtype=torch.float64), torch.outer(pos.double(), inv_freq))
    qf = ergo_ops.rms_norm(q, qw, 1e-12)
    kf = ergo_ops.rms_norm(k, kw, 1e-12)
    q_ref = torch.view_as_real(
        torch.view_as_complex(qf.double().reshape(t, hq, hd // 2, 2)) * cis.unsqueeze(1)
    ).flatten(-2).to(torch.bfloat16)
    k_ref = torch.view_as_real(
        torch.view_as_complex(kf.double().reshape(t, hkv, hd // 2, 2)) * cis.unsqueeze(1)
    ).flatten(-2).to(torch.bfloat16)
    torch.testing.assert_close(q_out, q_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out, k_ref, atol=1e-2, rtol=1e-2)


def test_fused_residual_add_norm_and_moe_residual_add_norm_parity() -> None:
    torch.manual_seed(123)
    t, h = 7, 64
    res = torch.randn(t, h, dtype=torch.float32)
    branch = torch.randn(t, h, dtype=torch.bfloat16)
    routed = torch.randn(t, h, dtype=torch.float32)
    shared = torch.randn(t, h, dtype=torch.bfloat16)
    sh_w = 1.0 + 0.1 * torch.randn(h, dtype=torch.float32)
    post_w = 1.0 + 0.1 * torch.randn(h, dtype=torch.float32)
    scale = -1.0 + 0.5 * torch.randn(h, dtype=torch.float32)
    next_w = 1.0 + 0.1 * torch.randn(h, dtype=torch.float32)

    r_ref = ergo_ops.residual_add(res, branch, post_w, scale, 1e-12)
    n_ref = ergo_ops.rms_norm(r_ref, next_w, 1e-12, out_dtype=torch.bfloat16)
    r_fus, n_fus = ergo_ops.residual_add_norm(res, branch, post_w, scale, next_w, 1e-12)
    torch.testing.assert_close(r_fus, r_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(n_fus, n_ref, atol=1e-6, rtol=1e-6)

    sh_n = ergo_ops.rms_norm(shared, sh_w, 1e-12, out_dtype=torch.float32)
    mr_ref = ergo_ops.residual_add(res, routed + sh_n, post_w, scale, 1e-12)
    mn_ref = ergo_ops.rms_norm(mr_ref, next_w, 1e-12, out_dtype=torch.bfloat16)
    mr_fus, mn_fus = ergo_ops.moe_residual_add_norm(res, routed, shared, sh_w, post_w, scale, next_w, 1e-12)
    torch.testing.assert_close(mr_fus, mr_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mn_fus, mn_ref, atol=1e-6, rtol=1e-6)


def test_swa_ring_verify_commit_and_reference_superops() -> None:
    torch.manual_seed(99)
    b, d_steps, hq, hkv, hd, window = 2, 4, 4, 2, 16, 8
    q_dim, kv_dim = hq * hd, hkv * hd
    qkv = torch.randn(b * d_steps, q_dim + 2 * kv_dim, dtype=torch.bfloat16)
    qn_w = 1.0 + 0.1 * torch.randn(hd, dtype=torch.float32)
    kn_w = 1.0 + 0.1 * torch.randn(hd, dtype=torch.float32)
    cos_t = torch.randn(64, hd // 2, dtype=torch.float32)
    sin_t = torch.randn(64, hd // 2, dtype=torch.float32)
    k_ring = torch.randn(4, window, hkv, hd, dtype=torch.bfloat16)
    v_ring = torch.randn(4, window, hkv, hd, dtype=torch.bfloat16)
    slot_ids = torch.tensor([1, 2], dtype=torch.int64)
    pos_ids = torch.tensor([5, 10], dtype=torch.int64)
    cand_k = torch.zeros(b, d_steps, hkv, hd, dtype=torch.bfloat16)
    cand_v = torch.zeros(b, d_steps, hkv, hd, dtype=torch.bfloat16)

    out_swa = ergo_ops.swa_qkv_verify(
        qkv, qn_w, kn_w, cos_t, sin_t, k_ring, v_ring, slot_ids, pos_ids,
        cand_k, cand_v, d_steps, hq, hkv, hd, window=window,
    )
    assert out_swa.shape == (b * d_steps, q_dim)

    kr2 = k_ring.clone()
    vr2 = v_ring.clone()
    commit_steps = torch.tensor([2, 1], dtype=torch.int64)
    ergo_ops.swa_ring_commit_all([k_ring], [v_ring], [cand_k], [cand_v], slot_ids, pos_ids, commit_steps, window)
    ergo_ops.swa_ring_commit(kr2, vr2, cand_k, cand_v, slot_ids, pos_ids, commit_steps, window)
    assert torch.equal(k_ring, kr2) and torch.equal(v_ring, vr2)

    k_pool = torch.randn(64, hkv, hd, dtype=torch.bfloat16)
    v_pool = torch.randn(64, hkv, hd, dtype=torch.bfloat16)
    r2t = torch.zeros(4, 32, dtype=torch.int32)
    r2t[1, :20] = torch.arange(1, 21, dtype=torch.int32)
    r2t[2, :20] = torch.arange(21, 41, dtype=torch.int32)
    out_glob = ergo_ops.global_nope_verify(
        qkv, qn_w, kn_w, k_pool, v_pool, r2t, torch.tensor([1, 2]), pos_ids, d_steps, hq, hkv, hd
    )
    assert out_glob.shape == (b * d_steps, q_dim)

    base = torch.randn(2, 64, dtype=torch.bfloat16)
    emb = torch.randn(2, 16, dtype=torch.bfloat16)
    w2 = torch.randn(64, 16, dtype=torch.bfloat16)
    vals, gidx = ergo_ops.dspark_markov_step(base, emb, w2, lm_head_offset=128)
    ref_v, ref_i = (base + F.linear(emb, w2)).max(dim=-1)
    torch.testing.assert_close(vals, ref_v.float())
    assert torch.equal(gidx, (ref_i + 128).to(torch.int32))
