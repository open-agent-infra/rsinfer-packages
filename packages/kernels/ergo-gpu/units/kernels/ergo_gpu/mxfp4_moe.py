# type: ignore
"""SM100/SM103 production MXFP8 x MXFP4 Grouped GEMM MoE for Amazon Ergo (zero host sync, CUDA-Graph safe).

Pipeline (100% SM103 FP4 Tensor Core, zero BF16 weight materialization, zero Python expert loop, zero atomics):
1. GPU-only bucket count + 4-aligned ``m_indptr`` + ``tok_dst[T, K]`` map
   (deterministic single-CTA for ``T <= 8``; parallel atomic histogram/scatter for ``T > 8``).
2. Fused Triton ``gather + MXFP8 quant + per-group 128x4 swizzle`` -> ``(a1_q, a1_sf)``.
3. ``flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise`` GEMM1 -> ``mid_bf16 [cum_m, I]``.
4. Fused Triton ``ReLU^2 + MXFP8 quant + per-group 128x4 swizzle`` -> ``(a2_q, a2_sf)``.
5. ``flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise`` GEMM2 -> ``y_bf16 [cum_m, H]``.
6. Deterministic zero-atomic Per-Expert Output RMSNorm (``eps=1e-12``) + ``topk_w`` weighted reduction
   in fixed ``k = 0..K-1`` order -> FP32 ``[T, H]``.
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false

from __future__ import annotations

import importlib
import os
from typing import Any

import torch
import triton
import triton.language as tl

_fi: Any = None
_fi_gemm: Any = None
_fi_enums: Any = None
try:
    _fi = importlib.import_module("flashinfer")
    _fi_gemm = importlib.import_module("flashinfer.gemm")
    _fi_enums = importlib.import_module("flashinfer.tllm_enums")
except Exception:
    _fi = None
    _fi_gemm = None
    _fi_enums = None

FP8_E4M3_MAX = 448.0
_GRAPH_MAX_TOKENS = 128
_SERIAL_BUCKET_MAX_TOKENS = 8


def available(device: torch.device) -> bool:
    if _fi_gemm is None or device.type != "cuda":
        return False
    if not hasattr(_fi_gemm, "group_gemm_mxfp8_mxfp4_nt_groupwise"):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def trtllm_moe_available(device: torch.device) -> bool:
    if _fi is None or _fi_enums is None or device.type != "cuda":
        return False
    needed = (
        "trtllm_fp4_block_scale_routed_moe",
        "mxfp8_quantize",
        "shuffle_matrix_a",
        "shuffle_matrix_sf_a",
        "nvfp4_block_scale_interleave",
    )
    if not all(hasattr(_fi, name) for name in needed):
        return False
    if not hasattr(_fi_enums, "ActivationType") or not hasattr(_fi_enums.ActivationType, "Relu2"):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def swizzle_sf_128x4(sf: torch.Tensor) -> torch.Tensor:
    """Convert linear UE8M0 scale tensor ``[..., M, K // 32]`` (``M % 128 == 0, Kb % 4 == 0``) to CUTLASS 128x4 layout."""
    orig = sf.shape
    m, kb = orig[-2], orig[-1]
    if m % 128 != 0 or kb % 4 != 0:
        raise ValueError(f"swizzle_sf_128x4 requires M%128==0 and Kb%4==0, got {orig}")
    lead = orig[:-2]
    x = sf.reshape(*lead, m // 128, 4, 32, kb // 4, 4)
    perm = (*range(len(lead)), len(lead), len(lead) + 3, len(lead) + 2, len(lead) + 1, len(lead) + 4)
    return x.permute(*perm).contiguous().reshape(orig)


@triton.jit
def _build_buckets_small_kernel(
    topk_ptr,       # [T, K] int64
    topk_w_ptr,     # [T, K] float32
    indptr_ptr,     # [E + 1] int32 (4-aligned output)
    counts_ptr,     # [E] int32
    row_tok_ptr,    # [MAX_M] int32 (source token idx, -1 for padding)
    row_exp_ptr,    # [MAX_M] int32 (local expert idx)
    row_w_ptr,      # [MAX_M] float32 (routing weight, 0.0 for padding)
    row_local_ptr,  # [MAX_M] int32 (row index within its expert group, 0..m_g-1)
    tok_dst_ptr,    # [T * K] int32 (mapped row dst in [0..cum_m), or -1 if remote)
    T,
    TOP_K: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
    LOCAL_E: tl.constexpr,
    MAX_M: tl.constexpr,
):
    """Deterministic single-CTA GPU bucketing for decode/small batches (T <= 8): zero host sync, CUDA-Graph safe."""
    e_arange = tl.arange(0, LOCAL_E)
    tl.store(counts_ptr + e_arange, tl.zeros([LOCAL_E], dtype=tl.int32))
    for off in range(0, MAX_M, 256):
        idx = off + tl.arange(0, 256)
        m = idx < MAX_M
        tl.store(row_tok_ptr + idx, tl.full([256], -1, dtype=tl.int32), mask=m)
        tl.store(row_w_ptr + idx, tl.zeros([256], dtype=tl.float32), mask=m)
        tl.store(row_exp_ptr + idx, tl.zeros([256], dtype=tl.int32), mask=m)
        tl.store(row_local_ptr + idx, tl.zeros([256], dtype=tl.int32), mask=m)

    total_pairs = T * TOP_K
    for p in range(0, total_pairs):
        tl.store(tok_dst_ptr + p, -1)
        ge = tl.load(topk_ptr + p)
        le = ge - EXPERT_OFFSET
        if le >= 0 and le < LOCAL_E:
            c = tl.load(counts_ptr + le)
            tl.store(counts_ptr + le, c + 1)

    acc_m = 0
    tl.store(indptr_ptr + 0, 0)
    for e in range(0, LOCAL_E):
        cnt = tl.load(counts_ptr + e)
        pad4 = ((cnt + 3) // 4) * 4
        tl.store(counts_ptr + e, 0)
        for r in range(0, pad4):
            tl.store(row_exp_ptr + acc_m + r, e)
            tl.store(row_local_ptr + acc_m + r, r)
        acc_m += pad4
        tl.store(indptr_ptr + e + 1, acc_m)

    for p in range(0, total_pairs):
        ge = tl.load(topk_ptr + p)
        le = ge - EXPERT_OFFSET
        if le >= 0 and le < LOCAL_E:
            cur = tl.load(counts_ptr + le)
            tl.store(counts_ptr + le, cur + 1)
            base = tl.load(indptr_ptr + le)
            dst = base + cur
            tok = p // TOP_K
            w = tl.load(topk_w_ptr + p)
            tl.store(row_tok_ptr + dst, tok)
            tl.store(row_w_ptr + dst, w)
            tl.store(tok_dst_ptr + p, dst)


@triton.jit
def _hist_pairs_kernel(
    topk_ptr,
    counts_ptr,
    total_pairs,
    EXPERT_OFFSET: tl.constexpr,
    LOCAL_E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_pairs
    ge = tl.load(topk_ptr + idx, mask=mask, other=-1)
    le = (ge - EXPERT_OFFSET).to(tl.int32)
    valid = mask & (le >= 0) & (le < LOCAL_E)
    tl.atomic_add(counts_ptr + tl.where(valid, le, 0), tl.where(valid, 1, 0), mask=valid)


@triton.jit
def _prefix_buckets_kernel(
    counts_ptr,
    indptr_ptr,
    LOCAL_E: tl.constexpr,
):
    acc_m = 0
    tl.store(indptr_ptr + 0, 0)
    for e in range(0, LOCAL_E):
        cnt = tl.load(counts_ptr + e)
        pad4 = ((cnt + 3) // 4) * 4
        tl.store(counts_ptr + e, 0)
        acc_m += pad4
        tl.store(indptr_ptr + e + 1, acc_m)


@triton.jit
def _fill_row_meta_kernel(
    indptr_ptr,
    row_exp_ptr,
    row_local_ptr,
    LOCAL_E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    start = tl.load(indptr_ptr + e)
    end = tl.load(indptr_ptr + e + 1)
    length = end - start
    for off in range(0, length, BLOCK):
        r = off + tl.arange(0, BLOCK)
        m = r < length
        tl.store(row_exp_ptr + start + r, tl.full([BLOCK], e, dtype=tl.int32), mask=m)
        tl.store(row_local_ptr + start + r, r, mask=m)


@triton.jit
def _scatter_pairs_kernel(
    topk_ptr,
    topk_w_ptr,
    indptr_ptr,
    counts_ptr,
    row_tok_ptr,
    row_w_ptr,
    tok_dst_ptr,
    total_pairs,
    TOP_K: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
    LOCAL_E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_pairs
    ge = tl.load(topk_ptr + idx, mask=mask, other=-1)
    le = (ge - EXPERT_OFFSET).to(tl.int32)
    valid = mask & (le >= 0) & (le < LOCAL_E)
    safe_le = tl.where(valid, le, 0)
    cur = tl.atomic_add(counts_ptr + safe_le, tl.where(valid, 1, 0), mask=valid)
    base = tl.load(indptr_ptr + safe_le, mask=valid, other=0)
    dst = base + cur
    tok = (idx // TOP_K).to(tl.int32)
    w = tl.load(topk_w_ptr + idx, mask=valid, other=0.0)
    tl.store(row_tok_ptr + dst, tok, mask=valid)
    tl.store(row_w_ptr + dst, w, mask=valid)
    tl.store(tok_dst_ptr + idx, tl.where(valid, dst, -1), mask=mask)


@triton.jit
def _quant_mxfp8_swizzled_kernel(
    src_ptr,        # [T, K] or [MAX_M, K] bf16
    row_tok_ptr,    # [MAX_M] int32
    row_exp_ptr,    # [MAX_M] int32
    row_local_ptr,  # [MAX_M] int32
    indptr_ptr,     # [E + 1] int32 (indptr[-1] is active cum_m)
    out_q_ptr,      # [MAX_M, K] float8_e4m3fn
    out_sf_ptr,     # [MAX_SF_ROWS * (K // 32)] uint8 (per-group 128x4 swizzled!)
    stride_src,
    stride_q,
    K: tl.constexpr,
    KB: tl.constexpr,        # K // 32
    LOCAL_E: tl.constexpr,
    GATHER: tl.constexpr,
    APPLY_RELU2: tl.constexpr,
):
    """Fused (Gather or ReLU^2) + MXFP8 block-32 quantize + per-group 128x4 CUTLASS scale swizzle.

    Grid: ``(MAX_M, KB // 4)`` — each program processes 1 row x 4 k-blocks (128 elements).
    """
    row = tl.program_id(0)
    k_tile = tl.program_id(1)
    cum_m = tl.load(indptr_ptr + LOCAL_E)
    if row >= cum_m:
        return

    tok = tl.load(row_tok_ptr + row)
    exp_id = tl.load(row_exp_ptr + row)
    r_in_grp = tl.load(row_local_ptr + row)
    # Exact match to FlashInfer group_gemm_mxfp4_groupwise_sm100.cuh:
    # sf_m_offset = (m_indptr[i] + i * 127) // 128 * 128
    m_offset = tl.load(indptr_ptr + exp_id)
    sf_row_base = ((m_offset + exp_id * 127) // 128) * 128

    m_tile = r_in_grp // 128
    r_mod = r_in_grp % 128
    r_sub4 = r_mod // 32
    r_sub32 = r_mod % 32
    sf_base = sf_row_base * KB + (((m_tile * (KB // 4) + k_tile) * 32 + r_sub32) * 4 + r_sub4) * 4

    k_base = k_tile * 128
    offs32 = tl.arange(0, 32)
    is_valid = tok >= 0
    src_row = tok if GATHER else row

    for sub in tl.static_range(0, 4):
        cols = k_base + sub * 32 + offs32
        if is_valid:
            v = tl.load(src_ptr + src_row * stride_src + cols).to(tl.float32)
            if APPLY_RELU2:
                v = tl.maximum(v, 0.0)
                v = v * v
            amax = tl.max(tl.abs(v), axis=0)
            ratio = tl.maximum(amax / 448.0, 1e-30)
            bits = ratio.to(tl.int32, bitcast=True)
            has_man = (bits & 0x007FFFFF) != 0
            exp_u8 = ((bits >> 23) & 0xFF) + tl.where(has_man, 1, 0)
            exp_u8 = tl.minimum(tl.maximum(exp_u8, 1), 254)
            scale = (exp_u8 << 23).to(tl.float32, bitcast=True)
            q_val = tl.clamp(v / scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_q_ptr + row * stride_q + cols, q_val)
            tl.store(out_sf_ptr + sf_base + sub, exp_u8.to(tl.uint8))
        else:
            tl.store(out_q_ptr + row * stride_q + cols, tl.zeros([32], dtype=tl.float8e4nv))
            tl.store(out_sf_ptr + sf_base + sub, tl.cast(127, tl.uint8))


@triton.jit
def _row_rrms_kernel(
    y_ptr,          # [MAX_M, H] bf16
    row_tok_ptr,    # [MAX_M] int32
    row_w_ptr,      # [MAX_M] fp32
    indptr_ptr,     # [LOCAL_E + 1] int32
    rrms_out_ptr,   # [MAX_M] fp32 (rrms * row_w)
    stride_ym,
    LOCAL_E: tl.constexpr,
    H: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute per-active-row ``rsqrt(mean(y^2) + eps) * topk_w`` once per expert output row."""
    row = tl.program_id(0)
    cum_m = tl.load(indptr_ptr + LOCAL_E)
    if row >= cum_m:
        return
    tok = tl.load(row_tok_ptr + row)
    if tok < 0:
        return
    rw = tl.load(row_w_ptr + row)
    y_row = y_ptr + row * stride_ym
    sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, H, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < H
        yv = tl.load(y_row + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += yv * yv
    rrms = tl.rsqrt(tl.sum(sum_sq, axis=0) / H + eps) * rw
    tl.store(rrms_out_ptr + row, rrms)


@triton.jit
def _tok_reduce_kernel(
    y_ptr,          # [MAX_M, H] bf16
    norm_w_ptr,     # [LOCAL_E, H] fp32
    row_exp_ptr,    # [MAX_M] int32
    rrms_ptr,       # [MAX_M] fp32
    tok_dst_ptr,    # [T * TOP_K] int32
    out_ptr,        # [T, H] fp32
    stride_ym,
    stride_ne,
    stride_ot,
    TOP_K: tl.constexpr,
    H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Deterministic zero-atomic reduction across each token's <= TOP_K local experts in fixed k=0..K-1 order."""
    tok = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < H

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    dst_base = tok * TOP_K
    for k in tl.static_range(0, TOP_K):
        dst = tl.load(tok_dst_ptr + dst_base + k)
        if dst >= 0:
            exp_id = tl.load(row_exp_ptr + dst)
            scale = tl.load(rrms_ptr + dst)
            yv = tl.load(y_ptr + dst * stride_ym + cols, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(norm_w_ptr + exp_id * stride_ne + cols, mask=mask, other=0.0).to(tl.float32)
            acc += yv * scale * wv
    tl.store(out_ptr + tok * stride_ot + cols, acc, mask=mask)


def _alloc_workspace(
    device: torch.device,
    cap_m: int,
    cap_sf_rows: int,
    cap_pairs: int,
    local_e: int,
    h: int,
    inter: int,
) -> dict[str, torch.Tensor]:
    # Allocate outside inference_mode so later eager steps (under no_grad) can mutate scratch in-place!
    with torch.inference_mode(False):
        return {
            "indptr": torch.empty((local_e + 1,), dtype=torch.int32, device=device),
            "counts": torch.empty((local_e,), dtype=torch.int32, device=device),
            "row_tok": torch.empty((cap_m,), dtype=torch.int32, device=device),
            "row_exp": torch.empty((cap_m,), dtype=torch.int32, device=device),
            "row_w": torch.empty((cap_m,), dtype=torch.float32, device=device),
            "row_local": torch.empty((cap_m,), dtype=torch.int32, device=device),
            "row_rrms": torch.empty((cap_m,), dtype=torch.float32, device=device),
            "tok_dst": torch.empty((cap_pairs,), dtype=torch.int32, device=device),
            "a1_q": torch.empty((cap_m, h), dtype=torch.float8_e4m3fn, device=device),
            "a1_sf": torch.full((cap_sf_rows, h // 32), 127, dtype=torch.uint8, device=device),
            "mid": torch.empty((cap_m, inter), dtype=torch.bfloat16, device=device),
            "a2_q": torch.empty((cap_m, inter), dtype=torch.float8_e4m3fn, device=device),
            "a2_sf": torch.full((cap_sf_rows, inter // 32), 127, dtype=torch.uint8, device=device),
            "y": torch.empty((cap_m, h), dtype=torch.bfloat16, device=device),
        }


def _slice_workspace(
    base: dict[str, torch.Tensor], max_m: int, max_sf_rows: int, total_pairs: int
) -> dict[str, torch.Tensor]:
    return {
        "indptr": base["indptr"],
        "counts": base["counts"],
        "row_tok": base["row_tok"][:max_m],
        "row_exp": base["row_exp"][:max_m],
        "row_w": base["row_w"][:max_m],
        "row_local": base["row_local"][:max_m],
        "row_rrms": base["row_rrms"][:max_m],
        "tok_dst": base["tok_dst"][:total_pairs],
        "a1_q": base["a1_q"][:max_m],
        "a1_sf": base["a1_sf"][:max_sf_rows],
        "mid": base["mid"][:max_m],
        "a2_q": base["a2_q"][:max_m],
        "a2_sf": base["a2_sf"][:max_sf_rows],
        "y": base["y"][:max_m],
    }


@triton.jit
def _trtllm_route_rrms_kernel(
    rows_ptr,       # [M_perm, H] bf16
    route_idx_ptr,  # [T * K] int32 (-1 for remote experts)
    topk_w_ptr,     # [T * K] fp32
    rrms_out_ptr,   # [T * K] fp32
    stride_rm,
    H: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass per-route RMSNorm inverse-RMS * topk_weight for TRT-LLM MoE un-finalized rows."""
    tid = tl.program_id(0).to(tl.int64)
    r = tl.load(route_idx_ptr + tid).to(tl.int64)
    if r < 0:
        tl.store(rrms_out_ptr + tid, 0.0)
        return
    rw = tl.load(topk_w_ptr + tid).to(tl.float32)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < H
    yv = tl.load(rows_ptr + r * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(yv * yv, axis=0) / H + eps) * rw
    tl.store(rrms_out_ptr + tid, rrms)


@triton.jit
def _trtllm_tok_reduce_kernel(
    rows_ptr,       # [M_perm, H] bf16
    norm_w_ptr,     # [LOCAL_E, H] fp32
    topk_idx_ptr,   # [T * K] int64/int32 (global expert ids)
    route_idx_ptr,  # [T * K] int32
    rrms_ptr,       # [T * K] fp32
    out_ptr,        # [T, H] fp32
    stride_rm,
    stride_ne,
    stride_ot,
    EXPERT_OFFSET: tl.constexpr,
    TOP_K: tl.constexpr,
    H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Deterministic zero-atomic per-expert output RMSNorm + weighted reduction for TRT-LLM MoE."""
    tok = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < H

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    base = tok * TOP_K
    for k in tl.static_range(0, TOP_K):
        r = tl.load(route_idx_ptr + base + k).to(tl.int64)
        if r >= 0:
            le = tl.load(topk_idx_ptr + base + k).to(tl.int64) - EXPERT_OFFSET
            scale = tl.load(rrms_ptr + base + k)
            yv = tl.load(rows_ptr + r * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(norm_w_ptr + le * stride_ne + cols, mask=mask, other=0.0).to(tl.float32)
            acc += yv * scale * wv
    tl.store(out_ptr + tok * stride_ot + cols, acc, mask=mask)


@triton.jit
def _trtllm_norm_reduce_fused_kernel(
    rows_ptr,        # [M_perm, H] bf16 (TRT-LLM GEMM2 un-finalized outputs)
    norm_w_ptr,      # [LOCAL_E, H] fp32 (per-expert output RMSNorm weights)
    topk_idx_ptr,    # [T * TOP_K] int32 (global expert ids)
    topk_w_ptr,      # [T * TOP_K] fp32 (routing weights)
    route_idx_ptr,   # [T * TOP_K] int32 (expanded -> permuted row index, <0 if remote)
    out_ptr,         # [T, H] fp32
    stride_r,
    stride_nw,
    stride_ot,
    EXPERT_OFFSET: tl.constexpr,
    LOCAL_E: tl.constexpr,
    TOP_K: tl.constexpr,
    H: tl.constexpr,
    EPS: tl.constexpr,
):
    """Single-pass fused per-expert output RMSNorm + top-k weighted reduction (1 CTA/token, zero rrms_buf)."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, H)
    acc = tl.zeros((H,), dtype=tl.float32)
    base_p = tok * TOP_K
    for k in tl.static_range(TOP_K):
        p_idx = tl.load(route_idx_ptr + base_p + k).to(tl.int64)
        if p_idx >= 0:
            ge = tl.load(topk_idx_ptr + base_p + k).to(tl.int64)
            le = ge - EXPERT_OFFSET
            if le >= 0 and le < LOCAL_E:
                yv = tl.load(rows_ptr + p_idx * stride_r + cols).to(tl.float32)
                rrms = tl.rsqrt(tl.sum(yv * yv, axis=0) / H + EPS)
                w = tl.load(topk_w_ptr + base_p + k).to(tl.float32)
                nw = tl.load(norm_w_ptr + le * stride_nw + cols).to(tl.float32)
                acc += yv * (rrms * w) * nw
    tl.store(out_ptr + tok * stride_ot + cols, acc.to(out_ptr.dtype.element_ty))


class MoERuntime:
    """Instance-scoped GPU scratch + 128x4 swizzled / TRT-LLM shuffled weight cache (reload-safe, zero module globals)."""

    def __init__(self) -> None:
        self._graph: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
        self._eager: dict[tuple[Any, ...], tuple[int, int, int, dict[str, torch.Tensor]]] = {}
        self._swizzled_scales: dict[int, torch.Tensor] = {}
        self._trtllm_prepared: set[tuple[int, int]] = set()
        self._trtllm_rrms: dict[torch.device, tuple[int, torch.Tensor]] = {}
        self._trtllm_row_idx: dict[tuple[torch.device, str, int, int], torch.Tensor] = {}
        self._trtllm_direct: tuple[Any, Any, Any] | None = None
        self._trtllm_native: tuple[Any, int] | None = None
        self._trtllm_placeholder: dict[torch.device, tuple[int, torch.Tensor]] = {}

    def get_trtllm_native(self, device: torch.device, t: int) -> tuple[Any, int, torch.Tensor] | None:
        """Cache native SM100 TRT-LLM MoE ABI (bypasses ~300us/layer AutoTuner runner construction)."""
        if self._trtllm_native is None:
            try:
                fi_core = importlib.import_module("flashinfer.fused_moe.core")
                fi_core.get_trtllm_moe_sm100_module()
                native_mod = fi_core.gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=False).build_and_load()
                unpacked_int = int(fi_core.RoutingInputMode.UnpackedPrecomputed)
                self._trtllm_native = (native_mod.trtllm_fp4_block_scale_moe, unpacked_int)
            except Exception:
                return None
        cur = self._trtllm_placeholder.get(device)
        if cur is None or cur[0] < t:
            cap = max(t, 16384)
            with torch.inference_mode(False):
                ph = torch.empty((cap, 0), dtype=torch.bfloat16, device=device)
            self._trtllm_placeholder[device] = (cap, ph)
            cur = (cap, ph)
        native_fn, unpacked_int = self._trtllm_native
        return native_fn, unpacked_int, cur[1][:t]

    def get_trtllm_direct(self) -> tuple[Any, Any, Any] | None:
        """Cache direct C++ FlashInfer TRT-LLM MoE entry point (skips Python wrapper & DeprecationWarning)."""
        if self._trtllm_direct is not None:
            return self._trtllm_direct
        try:
            fi_core = importlib.import_module("flashinfer.fused_moe.core")
            mod = fi_core.get_trtllm_moe_sm100_module()
            unpacked = fi_core.RoutingInputMode.UnpackedPrecomputed
            sf_linear = _fi_enums.SfLayout.layout_linear
            self._trtllm_direct = (mod.trtllm_fp4_block_scale_moe, unpacked, sf_linear)
            return self._trtllm_direct
        except Exception:
            return None

    def get_trtllm_rrms(self, device: torch.device, n: int) -> torch.Tensor:
        cur = self._trtllm_rrms.get(device)
        if cur is not None and cur[0] >= n:
            return cur[1][:n]
        cap = max(n, 2048 * 8)
        with torch.inference_mode(False):
            buf = torch.empty((cap,), dtype=torch.float32, device=device)
        self._trtllm_rrms[device] = (cap, buf)
        return buf[:n]

    def _get_shuffle_indices(self, sample_2d: torch.Tensor, kind: str, epilogue_tile_m: int) -> torch.Tensor:
        dev = sample_2d.device
        key = (dev, kind, int(sample_2d.shape[0]), int(sample_2d.shape[1]))
        cached = self._trtllm_row_idx.get(key)
        if cached is not None:
            return cached
        fp4_q = importlib.import_module("flashinfer.quantization.fp4_quantization")
        fi_u = importlib.import_module("flashinfer.utils")
        fn_name = "get_shuffle_matrix_a_row_indices" if kind == "a" else "get_shuffle_matrix_sf_a_row_indices"
        fn = getattr(fp4_q, fn_name, None) or getattr(fi_u, fn_name)
        idx = fn(sample_2d, epilogue_tile_m).to(dev)
        self._trtllm_row_idx[key] = idx
        return idx

    def ensure_trtllm_weights(
        self,
        up_proj: torch.Tensor,
        up_proj_scale: torch.Tensor,
        down_proj: torch.Tensor,
        down_proj_scale: torch.Tensor,
    ) -> None:
        """One-time zero-extra-HBM in-place shuffle of MXFP4 weights & scales into SM103 TRT-LLM Gen layout."""
        key = (int(up_proj.data_ptr()), int(down_proj.data_ptr()))
        if key in self._trtllm_prepared:
            return
        local_e = up_proj.shape[0]
        epilogue_tile_m = 128
        with torch.inference_mode(False):
            up_a_idx = self._get_shuffle_indices(up_proj[0].view(torch.uint8), "a", epilogue_tile_m)
            up_sf_idx = self._get_shuffle_indices(up_proj_scale[0].view(torch.uint8), "sf", epilogue_tile_m)
            dn_a_idx = self._get_shuffle_indices(down_proj[0].view(torch.uint8), "a", epilogue_tile_m)
            dn_sf_idx = self._get_shuffle_indices(down_proj_scale[0].view(torch.uint8), "sf", epilogue_tile_m)
            for i in range(local_e):
                up_proj[i].copy_(up_proj[i].view(torch.uint8).index_select(0, up_a_idx))
                up_s = _fi.nvfp4_block_scale_interleave(up_proj_scale[i].view(torch.uint8).index_select(0, up_sf_idx))
                up_proj_scale[i].copy_(up_s.reshape(up_proj_scale[i].shape))

                down_proj[i].copy_(down_proj[i].view(torch.uint8).index_select(0, dn_a_idx))
                dn_s = _fi.nvfp4_block_scale_interleave(down_proj_scale[i].view(torch.uint8).index_select(0, dn_sf_idx))
                down_proj_scale[i].copy_(dn_s.reshape(down_proj_scale[i].shape))
        self._trtllm_prepared.add(key)

    def get_scratch(
        self,
        device: torch.device,
        t: int,
        top_k: int,
        max_m: int,
        max_sf_rows: int,
        local_e: int,
        h: int,
        inter: int,
    ) -> dict[str, torch.Tensor]:
        total_pairs = t * top_k
        key = (device, local_e, h, inter)
        if t <= _GRAPH_MAX_TOKENS:
            cap_pairs = _GRAPH_MAX_TOKENS * max(top_k, 8)
            cap_m = ((cap_pairs + local_e * 4 + 3) // 4) * 4
            cap_sf = ((cap_m + local_e * 128 + 127) // 128) * 128
            if max_m <= cap_m and max_sf_rows <= cap_sf and total_pairs <= cap_pairs:
                base = self._graph.get(key)
                if base is None:
                    base = _alloc_workspace(device, cap_m, cap_sf, cap_pairs, local_e, h, inter)
                    self._graph[key] = base
                return _slice_workspace(base, max_m, max_sf_rows, total_pairs)

        cur = self._eager.get(key)
        if cur is None or cur[0] < max_m or cur[1] < max_sf_rows or cur[2] < total_pairs:
            cap_m = max(max_m, cur[0] if cur is not None else 0)
            cap_sf = max(max_sf_rows, cur[1] if cur is not None else 0)
            cap_pairs = max(total_pairs, cur[2] if cur is not None else 0)
            base = _alloc_workspace(device, cap_m, cap_sf, cap_pairs, local_e, h, inter)
            self._eager[key] = (cap_m, cap_sf, cap_pairs, base)
            return _slice_workspace(base, max_m, max_sf_rows, total_pairs)
        return _slice_workspace(cur[3], max_m, max_sf_rows, total_pairs)

    def get_swizzled_weight_scale(self, scale_u8: torch.Tensor) -> torch.Tensor:
        ptr = int(scale_u8.data_ptr())
        cached = self._swizzled_scales.get(ptr)
        if cached is not None and cached.shape == scale_u8.shape and cached.device == scale_u8.device:
            return cached
        sw = swizzle_sf_128x4(scale_u8)
        self._swizzled_scales[ptr] = sw
        return sw

    def clear(self) -> None:
        self._swizzled_scales.clear()
        self._trtllm_prepared.clear()
        self._eager.clear()


_DEFAULT_RUNTIME = MoERuntime()


def get_swizzled_weight_scale(scale_u8: torch.Tensor) -> torch.Tensor:
    return _DEFAULT_RUNTIME.get_swizzled_weight_scale(scale_u8)


def clear_caches() -> None:
    _DEFAULT_RUNTIME.clear()


def _moe_mxfp4_trtllm(
    x_bf16: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    up_proj: torch.Tensor,
    up_proj_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_proj_scale: torch.Tensor,
    expert_output_norm: torch.Tensor,
    *,
    expert_offset: int,
    num_experts: int,
    eps: float,
    rt: MoERuntime,
    x_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused SM103 TRT-LLM Gen MXFP8xMXFP4 ReLU^2 MoE (do_finalize=False) + per-expert RMSNorm reduction."""
    t, h = x_bf16.shape
    local_e = up_proj.shape[0]
    inter = up_proj.shape[1]
    top_k = topk_idx.shape[1]
    dev = x_bf16.device

    rt.ensure_trtllm_weights(up_proj, up_proj_scale, down_proj, down_proj_scale)
    if x_quant is not None:
        x_q, x_sf = x_quant
    else:
        x_q, x_sf = _fi.mxfp8_quantize(x_bf16, is_sf_swizzled_layout=False)

    tk_i32 = topk_idx.to(torch.int32).contiguous()
    tk_w_f32 = topk_weights.float().contiguous()
    native = rt.get_trtllm_native(dev, t) if os.environ.get("RSINFER_DISABLE_NATIVE_MOE", "0") != "1" else None
    if native is not None:
        native_fn, unpacked_int, placeholder = native
        tk_w_bf16 = tk_w_f32.to(torch.bfloat16)
        raw = native_fn(
            unpacked_int,
            None,
            tk_i32,
            tk_w_bf16,
            None,
            x_q,
            x_sf.view(torch.float8_e4m3fn),
            up_proj.view(torch.uint8),
            up_proj_scale.view(torch.float8_e4m3fn),
            None,
            None,
            None,
            None,
            None,
            down_proj.view(torch.uint8),
            down_proj_scale.view(torch.float8_e4m3fn),
            None,
            None,
            None,
            None,
            None,
            num_experts,
            top_k,
            0,
            None,
            None,
            inter,
            expert_offset,
            local_e,
            None,
            _fi_enums.RoutingMethodType.TopK.value,
            False,
            (t <= 256),
            _fi_enums.ActivationType.Relu2.value,
            placeholder,
            [-1, -1],
            True,
            None,
            [],
            [],
            False,
            None,
            None,
        )
        rows = torch.from_dlpack(raw[0]).view(-1, h)
        route_idx = torch.from_dlpack(raw[2]).view(-1)[: t * top_k]
    else:
        tune_n = max(8, triton.next_power_of_2(t))
        direct = rt.get_trtllm_direct()
        if direct is not None:
            cpp_moe, routing_unpacked, sf_linear = direct
            result = cpp_moe(
                routing_unpacked,
                None,
                tk_i32,
                tk_w_f32,
                None,
                x_q,
                x_sf.view(torch.float8_e4m3fn),
                up_proj.view(torch.uint8),
                up_proj_scale.view(torch.float8_e4m3fn),
                None,
                None,
                None,
                None,
                None,
                down_proj.view(torch.uint8),
                down_proj_scale.view(torch.float8_e4m3fn),
                None,
                None,
                None,
                None,
                None,
                num_experts,
                top_k,
                0,
                None,
                None,
                inter,
                expert_offset,
                local_e,
                None,
                _fi_enums.RoutingMethodType.TopK.value,
                False,
                (t <= 256),
                _fi_enums.ActivationType.Relu2.value,
                None,
                tune_n,
                True,
                None,
                None,
                None,
                sf_linear,
            )
        else:
            packed_topk = (tk_i32 << 16) | topk_weights.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
            packed_topk = packed_topk.contiguous()
            trtllm_fn = getattr(_fi.trtllm_fp4_block_scale_routed_moe, "__wrapped__", _fi.trtllm_fp4_block_scale_routed_moe)
            result = trtllm_fn(
                topk_ids=packed_topk,
                routing_bias=None,
                hidden_states=x_q,
                hidden_states_scale=x_sf.view(torch.float8_e4m3fn),
                gemm1_weights=up_proj.view(torch.uint8),
                gemm1_weights_scale=up_proj_scale.view(torch.float8_e4m3fn),
                gemm1_bias=None,
                gemm1_alpha=None,
                gemm1_beta=None,
                gemm1_clamp_limit=None,
                gemm2_weights=down_proj.view(torch.uint8),
                gemm2_weights_scale=down_proj_scale.view(torch.float8_e4m3fn),
                gemm2_bias=None,
                output1_scale_scalar=None,
                output1_scale_gate_scalar=None,
                output2_scale_scalar=None,
                num_experts=num_experts,
                top_k=top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=inter,
                local_expert_offset=expert_offset,
                local_num_experts=local_e,
                routed_scaling_factor=None,
                routing_method_type=_fi_enums.RoutingMethodType.TopK.value,
                activation_type=_fi_enums.ActivationType.Relu2.value,
                tune_max_num_tokens=tune_n,
                output=None,
                do_finalize=False,
                enable_pdl=(t <= 256),
            )
        gemm2_out, _, expanded_idx_to_permuted_idx = result[:3]
        rows = gemm2_out.view(-1, gemm2_out.shape[-1])
        route_idx = expanded_idx_to_permuted_idx.view(-1)[: t * top_k].contiguous()

    out_buf = out if out is not None else torch.empty((t, h), dtype=torch.float32, device=dev)
    if h <= 8192 and (h & (h - 1)) == 0:
        warps = 32 if t <= 144 else 8
        _trtllm_norm_reduce_fused_kernel[(t,)](
            rows,
            expert_output_norm.contiguous(),
            tk_i32.view(-1),
            tk_w_f32.view(-1),
            route_idx,
            out_buf,
            rows.stride(0),
            expert_output_norm.stride(0),
            out_buf.stride(0),
            EXPERT_OFFSET=expert_offset,
            LOCAL_E=local_e,
            TOP_K=top_k,
            H=h,
            EPS=eps,
            num_warps=warps,
        )
        return out_buf

    tk_idx_flat = topk_idx.contiguous().view(-1)
    tk_w_flat = tk_w_f32.view(-1)
    rrms_buf = rt.get_trtllm_rrms(dev, t * top_k)
    block_rrms = triton.next_power_of_2(h)
    warps_rrms = max(min(triton.next_power_of_2(triton.cdiv(h, 256)), 32), 4)
    _trtllm_route_rrms_kernel[(t * top_k,)](
        rows,
        route_idx,
        tk_w_flat,
        rrms_buf,
        rows.stride(0),
        H=h,
        eps=eps,
        BLOCK_N=block_rrms,
        num_warps=warps_rrms,
    )
    block_red = 1024 if h >= 1024 else triton.next_power_of_2(h)
    _trtllm_tok_reduce_kernel[(t, triton.cdiv(h, block_red))](
        rows,
        expert_output_norm.contiguous(),
        tk_idx_flat,
        route_idx,
        rrms_buf,
        out_buf,
        rows.stride(0),
        expert_output_norm.stride(0),
        out_buf.stride(0),
        EXPERT_OFFSET=expert_offset,
        TOP_K=top_k,
        H=h,
        BLOCK_N=block_red,
    )
    return out_buf


def moe_mxfp4_sm103(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    up_proj: torch.Tensor,
    up_proj_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_proj_scale: torch.Tensor,
    expert_output_norm: torch.Tensor,
    *,
    expert_offset: int = 0,
    num_experts: int | None = None,
    eps: float = 1e-12,
    swizzled_scales: bool = False,
    runtime: MoERuntime | None = None,
    x_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM103 FlashInfer TRT-LLM Gen / MXFP8xMXFP4 Grouped GEMM MoE (zero host sync, CUDA-Graph safe)."""
    t, h = x.shape
    local_e = up_proj.shape[0]
    inter = up_proj.shape[1]
    top_k = topk_idx.shape[1]
    dev = x.device
    if t == 0 or local_e == 0:
        if out is not None:
            out.zero_()
            return out
        return torch.zeros((t, h), dtype=torch.float32, device=dev)

    rt = _DEFAULT_RUNTIME if runtime is None else runtime
    x_bf16 = x.to(torch.bfloat16).contiguous()

    # Fast path: single fused SM103 TRT-LLM Gen FP4 MoE kernel (~3-4x faster than grouped GEMM!)
    eff_num_experts = num_experts if num_experts is not None else (local_e if expert_offset == 0 else None)
    if (
        not swizzled_scales
        and eff_num_experts is not None
        and h <= 8192
        and os.environ.get("RSINFER_ERGO_MOE_BACKEND", "trtllm") == "trtllm"
        and trtllm_moe_available(dev)
    ):
        return _moe_mxfp4_trtllm(
            x_bf16,
            topk_idx,
            topk_weights,
            up_proj,
            up_proj_scale,
            down_proj,
            down_proj_scale,
            expert_output_norm,
            expert_offset=expert_offset,
            num_experts=eff_num_experts,
            eps=eps,
            rt=rt,
            x_quant=x_quant,
            out=out,
        )

    max_m = ((t * top_k + local_e * 4 + 3) // 4) * 4
    max_sf_rows = ((max_m + local_e * 128 + 127) // 128) * 128

    b = rt.get_scratch(dev, t, top_k, max_m, max_sf_rows, local_e, h, inter)
    tk_idx = topk_idx.contiguous()
    tk_w = topk_weights.float().contiguous()

    # 1. GPU-only bucketing (zero host sync!)
    if t <= _SERIAL_BUCKET_MAX_TOKENS:
        _build_buckets_small_kernel[(1,)](
            tk_idx,
            tk_w,
            b["indptr"],
            b["counts"],
            b["row_tok"],
            b["row_exp"],
            b["row_w"],
            b["row_local"],
            b["tok_dst"],
            t,
            TOP_K=top_k,
            EXPERT_OFFSET=expert_offset,
            LOCAL_E=local_e,
            MAX_M=max_m,
        )
    else:
        total_pairs = t * top_k
        b["counts"].zero_()
        b["row_tok"].fill_(-1)
        b["row_w"].zero_()
        block = 256
        grid_p = (triton.cdiv(total_pairs, block),)
        _hist_pairs_kernel[grid_p](
            tk_idx, b["counts"], total_pairs,
            EXPERT_OFFSET=expert_offset, LOCAL_E=local_e, BLOCK=block,
        )
        _prefix_buckets_kernel[(1,)](
            b["counts"], b["indptr"], LOCAL_E=local_e,
        )
        _fill_row_meta_kernel[(local_e,)](
            b["indptr"], b["row_exp"], b["row_local"], LOCAL_E=local_e, BLOCK=256,
        )
        _scatter_pairs_kernel[grid_p](
            tk_idx, tk_w, b["indptr"], b["counts"], b["row_tok"], b["row_w"], b["tok_dst"],
            total_pairs, TOP_K=top_k, EXPERT_OFFSET=expert_offset, LOCAL_E=local_e, BLOCK=block,
        )

    # 2. Fused Gather + MXFP8 quant + per-group 128x4 scale swizzle for GEMM1
    _quant_mxfp8_swizzled_kernel[(max_m, (h // 32) // 4)](
        x_bf16,
        b["row_tok"],
        b["row_exp"],
        b["row_local"],
        b["indptr"],
        b["a1_q"],
        b["a1_sf"].view(-1),
        x_bf16.stride(0),
        b["a1_q"].stride(0),
        K=h,
        KB=h // 32,
        LOCAL_E=local_e,
        GATHER=True,
        APPLY_RELU2=False,
    )

    # 3. SM103 FP4 Tensor Core Grouped GEMM1: [cum_m, H] x [E, I, H/2] -> [cum_m, I] BF16
    up_sf = up_proj_scale if swizzled_scales else rt.get_swizzled_weight_scale(up_proj_scale)
    _fi_gemm.group_gemm_mxfp8_mxfp4_nt_groupwise(
        b["a1_q"], up_proj, b["a1_sf"], up_sf, b["indptr"], out=b["mid"], out_dtype=torch.bfloat16
    )

    # 4. Fused ReLU^2 + MXFP8 quant + per-group 128x4 scale swizzle for GEMM2
    _quant_mxfp8_swizzled_kernel[(max_m, (inter // 32) // 4)](
        b["mid"],
        b["row_tok"],
        b["row_exp"],
        b["row_local"],
        b["indptr"],
        b["a2_q"],
        b["a2_sf"].view(-1),
        b["mid"].stride(0),
        b["a2_q"].stride(0),
        K=inter,
        KB=inter // 32,
        LOCAL_E=local_e,
        GATHER=False,
        APPLY_RELU2=True,
    )

    # 5. SM103 FP4 Tensor Core Grouped GEMM2: [cum_m, I] x [E, H, I/2] -> [cum_m, H] BF16
    dn_sf = down_proj_scale if swizzled_scales else rt.get_swizzled_weight_scale(down_proj_scale)
    _fi_gemm.group_gemm_mxfp8_mxfp4_nt_groupwise(
        b["a2_q"], down_proj, b["a2_sf"], dn_sf, b["indptr"], out=b["y"], out_dtype=torch.bfloat16
    )

    # 6. Deterministic zero-atomic Per-Expert Output RMSNorm (eps=1e-12) + weighted reduction in fixed k order
    block_rrms = min(triton.next_power_of_2(h), 4096)
    _row_rrms_kernel[(max_m,)](
        b["y"],
        b["row_tok"],
        b["row_w"],
        b["indptr"],
        b["row_rrms"],
        b["y"].stride(0),
        LOCAL_E=local_e,
        H=h,
        eps=eps,
        BLOCK_N=block_rrms,
    )
    out_f32 = torch.empty((t, h), dtype=torch.float32, device=dev)
    block_red = 1024 if h >= 1024 else triton.next_power_of_2(h)
    _tok_reduce_kernel[(t, triton.cdiv(h, block_red))](
        b["y"],
        expert_output_norm.contiguous(),
        b["row_exp"],
        b["row_rrms"],
        b["tok_dst"],
        out_f32,
        b["y"].stride(0),
        expert_output_norm.stride(0),
        out_f32.stride(0),
        TOP_K=top_k,
        H=h,
        BLOCK_N=block_red,
    )
    return out_f32
