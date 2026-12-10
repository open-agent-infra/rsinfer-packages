# type: ignore
"""``kernels.ergo_gpu.ops``: Triton + CUDA GPU implementations of ``ergo.*@1`` (zero sglang/vllm imports).

Designed for Blackwell SM100 / SM103 (and generic CUDA GPUs):
- Fused Triton ``rms_norm`` (FP32 accumulation, ``eps=1e-12``, BF16/FP32 in & out, CUDA-Graph capturable).
- Fused Triton ``residual_add`` (FP32 variance-preserving ``ErgoResidual`` sandwich in 1 launch, capturable).
- Fused Triton ``qk_norm_rope`` (per-head FP32 RMSNorm -> exact BF16 boundary -> Interleaved RoPE, capturable).
- Fast GPU ``swa_ring_attn`` using Flash/SDPA (``enable_gqa=True``) + vectorized ring updates.
- Fast GPU ``moe_mxfp4_local`` with vectorized MXFP4 nibble-unpack & batched active-expert execution
  (fallback when FlashInfer/MegaMoE native SM100/SM103 MXFP4 kernels are unavailable).
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from kernels import ergo_formats as formats
from kernels.ergo_gpu import mxfp4_moe


@triton.jit
def _rms_norm_single_pass_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    xv = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(xv * xv, axis=0) / n_cols + eps)
    tl.store(y_ptr + row * stride_y + cols, xv * rrms * wv, mask=mask)


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, n_cols, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        xv = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += xv * xv
    rrms = tl.rsqrt(tl.sum(sum_sq, axis=0) / n_cols + eps)
    for off in range(0, n_cols, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        xv = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_row + cols, xv * rrms * wv, mask=mask)


@triton.jit
def _ergo_residual_add_kernel(
    res_ptr,
    br_ptr,
    w_ptr,
    alpha_ptr,
    beta_ptr,
    out_ptr,
    stride_res,
    stride_br,
    stride_out,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    r_row = res_ptr + row * stride_res
    b_row = br_ptr + row * stride_br
    o_row = out_ptr + row * stride_out
    sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, n_cols, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        bv = tl.load(b_row + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += bv * bv
    rrms = tl.rsqrt(tl.sum(sum_sq, axis=0) / n_cols + eps)
    for off in range(0, n_cols, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        bv = tl.load(b_row + cols, mask=mask, other=0.0).to(tl.float32)
        rv = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        av = tl.load(alpha_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        betav = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_row + cols, bv * rrms * wv * betav + rv * av, mask=mask)


@triton.jit
def _ergo_residual_add_norm_kernel(
    res_ptr,
    br_ptr,
    post_w_ptr,
    alpha_ptr,
    beta_ptr,
    next_w_ptr,
    out_res_ptr,
    out_next_ptr,
    stride_res,
    stride_br,
    stride_ores,
    stride_onext,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass fused post-norm + ErgoResidual FP32 blend + next pre-RMSNorm (BF16)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    bv = tl.load(br_ptr + row * stride_br + cols, mask=mask, other=0.0).to(tl.float32)
    pw = tl.load(post_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    br_rrms = tl.rsqrt(tl.sum(bv * bv, axis=0) / n_cols + eps)
    br_norm = bv * br_rrms * pw

    rv = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    av = tl.load(alpha_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    betav = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    new_res = br_norm * betav + rv * av
    tl.store(out_res_ptr + row * stride_ores + cols, new_res, mask=mask)

    nw = tl.load(next_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    res_rrms = tl.rsqrt(tl.sum(new_res * new_res, axis=0) / n_cols + eps)
    tl.store(out_next_ptr + row * stride_onext + cols, new_res * res_rrms * nw, mask=mask)


@triton.jit
def _ergo_moe_residual_add_norm_kernel(
    res_ptr,
    routed_ptr,
    shared_ptr,
    shared_w_ptr,
    post_w_ptr,
    alpha_ptr,
    beta_ptr,
    next_w_ptr,
    out_res_ptr,
    out_next_ptr,
    stride_res,
    stride_routed,
    stride_shared,
    stride_ores,
    stride_onext,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass fused shared output RMSNorm + routed add + post-norm + ErgoResidual + next pre-RMSNorm."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    sv = tl.load(shared_ptr + row * stride_shared + cols, mask=mask, other=0.0).to(tl.float32)
    sw = tl.load(shared_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    s_rrms = tl.rsqrt(tl.sum(sv * sv, axis=0) / n_cols + eps)
    s_norm = sv * s_rrms * sw

    rt = tl.load(routed_ptr + row * stride_routed + cols, mask=mask, other=0.0).to(tl.float32)
    bv = rt + s_norm

    pw = tl.load(post_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    br_rrms = tl.rsqrt(tl.sum(bv * bv, axis=0) / n_cols + eps)
    br_norm = bv * br_rrms * pw

    rv = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    av = tl.load(alpha_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    betav = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    new_res = br_norm * betav + rv * av
    tl.store(out_res_ptr + row * stride_ores + cols, new_res, mask=mask)

    nw = tl.load(next_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    res_rrms = tl.rsqrt(tl.sum(new_res * new_res, axis=0) / n_cols + eps)
    tl.store(out_next_ptr + row * stride_onext + cols, new_res * res_rrms * nw, mask=mask)


@triton.jit
def _qk_norm_interleaved_rope_fused_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_oqt,
    stride_oqh,
    stride_okt,
    stride_okh,
    stride_cs,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    half_d: tl.constexpr,
    eps: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    NEOX_ROPE: tl.constexpr,
):
    """Single-launch strided Q+K FP32 QK-norm + Interleaved/NeoX RoPE directly from QKV slices (zero copies)."""
    pid = tl.program_id(0).to(tl.int64)
    total_h = n_q_heads + n_kv_heads
    t_idx = pid // total_h
    h_slot = pid % total_h
    is_q = h_slot < n_q_heads

    pair = tl.arange(0, half_d)
    if NEOX_ROPE:
        c0 = pair
        c1 = pair + half_d
    else:
        c0 = pair * 2
        c1 = pair * 2 + 1
    if is_q:
        h_idx = h_slot
        base = q_ptr + t_idx * stride_qt + h_idx * stride_qh
        obase = oq_ptr + t_idx * stride_oqt + h_idx * stride_oqh
        w_ptr = qw_ptr
    else:
        h_idx = h_slot - n_q_heads
        base = k_ptr + t_idx * stride_kt + h_idx * stride_kh
        obase = ok_ptr + t_idx * stride_okt + h_idx * stride_okh
        w_ptr = kw_ptr

    x0 = tl.load(base + c0).to(tl.float32)
    x1 = tl.load(base + c1).to(tl.float32)
    mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2 * half_d)
    rrms = tl.rsqrt(mean_sq + eps)
    w0 = tl.load(w_ptr + c0).to(tl.float32)
    w1 = tl.load(w_ptr + c1).to(tl.float32)
    y0 = (x0 * rrms * w0).to(tl.bfloat16)
    y1 = (x1 * rrms * w1).to(tl.bfloat16)
    if APPLY_ROPE:
        f0 = y0.to(tl.float32)
        f1 = y1.to(tl.float32)
        cs_off = t_idx * stride_cs + pair
        c = tl.load(cos_ptr + cs_off).to(tl.float32)
        s = tl.load(sin_ptr + cs_off).to(tl.float32)
        r0 = (f0 * c - f1 * s).to(tl.bfloat16)
        r1 = (f0 * s + f1 * c).to(tl.bfloat16)
        tl.store(obase + c0, r0)
        tl.store(obase + c1, r1)
    else:
        tl.store(obase + c0, y0)
        tl.store(obase + c1, y1)


def _norm_warps(n_cols: int) -> int:
    return max(min(triton.next_power_of_2(triton.cdiv(n_cols, 256)), 32), 4)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-12,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x2d = x.contiguous().view(-1, n_cols)
    rows = x2d.shape[0]
    dtype = torch.float32 if out_dtype is None else out_dtype
    y2d = torch.empty((rows, n_cols), dtype=dtype, device=x.device)
    if rows == 0:
        return y2d.view(orig_shape)
    if n_cols <= 8192:
        block_n = triton.next_power_of_2(n_cols)
        _rms_norm_single_pass_kernel[(rows,)](
            x2d, weight.contiguous(), y2d,
            x2d.stride(0), y2d.stride(0),
            n_cols=n_cols, eps=eps, BLOCK_N=block_n,
            num_warps=_norm_warps(n_cols),
        )
    else:
        block_n = 4096
        _rms_norm_kernel[(rows,)](
            x2d, weight.contiguous(), y2d,
            x2d.stride(0), y2d.stride(0),
            n_cols=n_cols, eps=eps, BLOCK_N=block_n,
        )
    return y2d.view(orig_shape)


def residual_add(
    residual_f32: torch.Tensor,
    branch: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual_scale: torch.Tensor,
    eps: float = 1e-12,
    *,
    alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if alpha_beta is None:
        alpha, beta = formats.ergo_residual_alpha_beta(residual_scale)
    else:
        alpha, beta = alpha_beta
    orig_shape = residual_f32.shape
    n_cols = orig_shape[-1]
    r2d = residual_f32.contiguous().view(-1, n_cols)
    b2d = branch.contiguous().view(-1, n_cols)
    rows = r2d.shape[0]
    out2d = torch.empty((rows, n_cols), dtype=torch.float32, device=r2d.device)
    if rows == 0:
        return out2d.view(orig_shape)
    block_n = min(triton.next_power_of_2(n_cols), 4096)
    _ergo_residual_add_kernel[(rows,)](
        r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(), out2d,
        r2d.stride(0), b2d.stride(0), out2d.stride(0),
        n_cols=n_cols, eps=eps, BLOCK_N=block_n,
    )
    return out2d.view(orig_shape)


def residual_add_norm(
    residual_f32: torch.Tensor,
    branch: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual_scale: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float = 1e-12,
    *,
    alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
    inplace_res: bool = False,
    norms_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused FP32 ErgoResidual sandwich + next sublayer pre-RMSNorm (BF16)."""
    if alpha_beta is None:
        alpha, beta = formats.ergo_residual_alpha_beta(residual_scale)
    else:
        alpha, beta = alpha_beta
    orig_shape = residual_f32.shape
    n_cols = orig_shape[-1]
    r2d = residual_f32.contiguous().view(-1, n_cols)
    b2d = branch.contiguous().view(-1, n_cols)
    rows = r2d.shape[0]
    can_ip = inplace_res and r2d.dtype == torch.float32 and r2d.data_ptr() == residual_f32.data_ptr()
    out_res = r2d if can_ip else torch.empty((rows, n_cols), dtype=torch.float32, device=r2d.device)
    out_next = torch.empty((rows, n_cols), dtype=torch.bfloat16, device=r2d.device)
    if rows == 0:
        return out_res.view(orig_shape), out_next.view(orig_shape)
    if (
        norms_rt is not None
        and r2d.is_cuda
        and n_cols == 8192
        and r2d.dtype == torch.float32
        and b2d.dtype == torch.bfloat16
        and post_norm_weight.dtype == torch.float32
        and alpha.dtype == torch.float32
        and beta.dtype == torch.float32
        and next_norm_weight.dtype == torch.float32
    ):
        cuda_mod = norms_rt.get(r2d.device)
        if cuda_mod is not None:
            cuda_mod.launch_rn1_plain(
                r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
                next_norm_weight.contiguous(), out_res, out_next, float(eps),
            )
            return out_res.view(orig_shape), out_next.view(orig_shape)
    if n_cols <= 8192:
        block_n = triton.next_power_of_2(n_cols)
        _ergo_residual_add_norm_kernel[(rows,)](
            r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
            next_norm_weight.contiguous(), out_res, out_next,
            r2d.stride(0), b2d.stride(0), out_res.stride(0), out_next.stride(0),
            n_cols=n_cols, eps=eps, BLOCK_N=block_n,
            num_warps=_norm_warps(n_cols),
        )
        return out_res.view(orig_shape), out_next.view(orig_shape)
    new_res = residual_add(residual_f32, branch, post_norm_weight, residual_scale, eps, alpha_beta=(alpha, beta))
    return new_res, rms_norm(new_res, next_norm_weight, eps, out_dtype=torch.bfloat16)


def moe_residual_add_norm(
    residual_f32: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    shared_norm_weight: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual_scale: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float = 1e-12,
    *,
    alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
    inplace_res: bool = False,
    norms_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused shared output RMSNorm + routed add + ErgoResidual sandwich + next pre-RMSNorm."""
    if alpha_beta is None:
        alpha, beta = formats.ergo_residual_alpha_beta(residual_scale)
    else:
        alpha, beta = alpha_beta
    orig_shape = residual_f32.shape
    n_cols = orig_shape[-1]
    r2d = residual_f32.contiguous().view(-1, n_cols)
    rt2d = routed.contiguous().view(-1, n_cols)
    sh2d = shared.contiguous().view(-1, n_cols)
    rows = r2d.shape[0]
    can_ip = inplace_res and r2d.dtype == torch.float32 and r2d.data_ptr() == residual_f32.data_ptr()
    out_res = r2d if can_ip else torch.empty((rows, n_cols), dtype=torch.float32, device=r2d.device)
    out_next = torch.empty((rows, n_cols), dtype=torch.bfloat16, device=r2d.device)
    if rows == 0:
        return out_res.view(orig_shape), out_next.view(orig_shape)
    if (
        norms_rt is not None
        and r2d.is_cuda
        and n_cols == 8192
        and r2d.dtype == torch.float32
        and rt2d.dtype == torch.bfloat16
        and sh2d.dtype == torch.bfloat16
        and shared_norm_weight.dtype == torch.float32
        and post_norm_weight.dtype == torch.float32
        and alpha.dtype == torch.float32
        and beta.dtype == torch.float32
        and next_norm_weight.dtype == torch.float32
    ):
        cuda_mod = norms_rt.get(r2d.device)
        if cuda_mod is not None:
            cuda_mod.launch_rn2(
                r2d, rt2d, sh2d, shared_norm_weight.contiguous(), post_norm_weight.contiguous(),
                alpha.contiguous(), beta.contiguous(), next_norm_weight.contiguous(),
                out_res, out_next, float(eps),
            )
            return out_res.view(orig_shape), out_next.view(orig_shape)
    if n_cols <= 8192:
        block_n = triton.next_power_of_2(n_cols)
        _ergo_moe_residual_add_norm_kernel[(rows,)](
            r2d, rt2d, sh2d, shared_norm_weight.contiguous(),
            post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
            next_norm_weight.contiguous(), out_res, out_next,
            r2d.stride(0), rt2d.stride(0), sh2d.stride(0), out_res.stride(0), out_next.stride(0),
            n_cols=n_cols, eps=eps, BLOCK_N=block_n,
            num_warps=_norm_warps(n_cols),
        )
        return out_res.view(orig_shape), out_next.view(orig_shape)
    sh_n = rms_norm(shared, shared_norm_weight, eps, out_dtype=torch.float32)
    return residual_add_norm(
        residual_f32, routed.float() + sh_n, post_norm_weight, residual_scale, next_norm_weight, eps,
        alpha_beta=(alpha, beta), inplace_res=inplace_res, norms_rt=norms_rt,
    )


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    positions: torch.Tensor,
    *,
    eps: float = 1e-12,
    apply_rope: bool = True,
    rope_theta: float = 1_000_000.0,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    neox: bool = False,
    cos_sin_table: tuple[torch.Tensor, torch.Tensor] | None = None,
    norms_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch strided Q+K FP32 QK-norm + optional Interleaved/NeoX RoPE (accepts non-contiguous QKV views)."""
    t, hq, hd = q.shape
    hkv = k.shape[1]
    half_d = hd // 2
    # Only require unit stride on the last dimension (head_dim); row/head strides come straight from qkv.split()!
    q_in = q if q.stride(2) == 1 else q.contiguous()
    k_in = k if k.stride(2) == 1 else k.contiguous()
    q_out = torch.empty((t, hq, hd), dtype=q_in.dtype, device=q_in.device)
    k_out = torch.empty((t, hkv, hd), dtype=k_in.dtype, device=k_in.device)
    if t == 0:
        return q_out, k_out
    if (
        apply_rope
        and neox
        and cos_sin_table is not None
        and norms_rt is not None
        and q_in.is_cuda
        and q_in.dtype == torch.bfloat16
        and k_in.dtype == torch.bfloat16
        and hq == 8
        and hkv == 1
        and hd == 128
        and q_in.stride(1) == 128
        and k_in.stride(1) == 128
        and positions.dtype == torch.int64
    ):
        mod = norms_rt.get(q_in.device)
        if mod is not None and hasattr(mod, "launch_dspark_qk_norm_rope_neox"):
            pos_c = positions if positions.is_contiguous() else positions.contiguous()
            mod.launch_dspark_qk_norm_rope_neox(
                q_in,
                k_in,
                q_norm_weight if q_norm_weight.is_contiguous() else q_norm_weight.contiguous(),
                k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous(),
                cos_sin_table[0] if cos_sin_table[0].is_contiguous() else cos_sin_table[0].contiguous(),
                cos_sin_table[1] if cos_sin_table[1].is_contiguous() else cos_sin_table[1].contiguous(),
                pos_c,
                q_out,
                k_out,
                float(eps),
            )
            return q_out, k_out
    if apply_rope:
        if cos_sin is not None:
            cos, sin = cos_sin[0].contiguous(), cos_sin[1].contiguous()
        elif cos_sin_table is not None:
            pos_c = positions.to(torch.int64).clamp(0, cos_sin_table[0].shape[0] - 1)
            cos = cos_sin_table[0].index_select(0, pos_c).contiguous()
            sin = cos_sin_table[1].index_select(0, pos_c).contiguous()
        else:
            cos, sin = formats.interleaved_rope_cos_sin(positions, hd, rope_theta)
    else:
        cos = sin = q_norm_weight  # unused when APPLY_ROPE=False
    cs_stride = cos.stride(0) if apply_rope else 0
    _qk_norm_interleaved_rope_fused_kernel[(t * (hq + hkv),)](
        q_in, k_in, q_norm_weight.contiguous(), k_norm_weight.contiguous(),
        cos, sin, q_out, k_out,
        q_in.stride(0), q_in.stride(1),
        k_in.stride(0), k_in.stride(1),
        q_out.stride(0), q_out.stride(1),
        k_out.stride(0), k_out.stride(1),
        cs_stride,
        n_q_heads=hq, n_kv_heads=hkv, half_d=half_d, eps=eps, APPLY_ROPE=apply_rope, NEOX_ROPE=neox,
    )
    return q_out, k_out


@triton.jit
def _swa512_decode_ring_kernel(
    q_ptr,          # [B, Hq, D]
    k_ptr,          # [B, Hkv, D]
    v_ptr,          # [B, Hkv, D]
    kr_ptr,         # [S, W, Hkv, D]
    vr_ptr,         # [S, W, Hkv, D]
    slot_ids_ptr,   # [B] int64 (1-based; 0 = padding lane)
    pos_ids_ptr,    # [B] int64 (0-based token position)
    out_ptr,        # [B, Hq, D]
    stride_qb, stride_qh,
    stride_kb, stride_kh,
    stride_vb, stride_vh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_ob, stride_oh,
    scale,
    WINDOW: tl.constexpr,
    GQA: tl.constexpr,
    GQA_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Batched zero-host-sync SWA ring-buffer decode + in-place ring write (100% CUDA-Graph capturable).

    Grid: ``(B, Hkv)`` — each program processes all ``GQA`` query heads for one ``(row, kv_head)`` together
    so each K/V tile from the ring buffer is loaded once and shared across all GQA query heads.
    """
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    slot = tl.load(slot_ids_ptr + b).to(tl.int64)
    pos = tl.load(pos_ids_ptr + b).to(tl.int64)

    d_offs = tl.arange(0, HEAD_DIM)
    g_offs = tl.arange(0, GQA_PAD)
    g_mask = g_offs < GQA

    # Load Q [GQA_PAD, D] and current token K/V [D]
    q_base = q_ptr + b * stride_qb + (hkv * GQA + g_offs[:, None]) * stride_qh + d_offs[None, :]
    q_tile = tl.load(q_base, mask=g_mask[:, None], other=0.0)
    k_new = tl.load(k_ptr + b * stride_kb + hkv * stride_kh + d_offs)
    v_new = tl.load(v_ptr + b * stride_vb + hkv * stride_vh + d_offs)

    # Initialize online softmax with current token (k_new, v_new) -> l_i >= 1.0 always, zero self-write race!
    s_cur = tl.sum(q_tile.to(tl.float32) * k_new.to(tl.float32)[None, :], axis=1) * scale
    m_i = s_cur
    l_i = tl.full([GQA_PAD], 1.0, dtype=tl.float32)
    acc = tl.broadcast_to(v_new.to(tl.float32)[None, :], [GQA_PAD, HEAD_DIM])

    if slot > 0 and pos > 0:
        hist_start = tl.maximum(pos - (WINDOW - 1), 0)
        hist_len = (pos - hist_start).to(tl.int32)
        kr_slot_base = kr_ptr + slot * stride_krs + hkv * stride_krh
        vr_slot_base = vr_ptr + slot * stride_vrs + hkv * stride_vrh

        for blk_start in range(0, hist_len, BLOCK_N):
            n_offs = blk_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < hist_len
            ring_idx = ((hist_start + n_offs.to(tl.int64)) % WINDOW).to(tl.int64)

            k_blk = tl.load(
                kr_slot_base + ring_idx[:, None] * stride_krw + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            v_blk = tl.load(
                vr_slot_base + ring_idx[:, None] * stride_vrw + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)

            scores = tl.dot(q_tile, tl.trans(k_blk)) * scale
            scores = tl.where(n_mask[None, :], scores, -float("inf"))
            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new

    out_tile = (acc / l_i[:, None]).to(q_tile.dtype)
    o_base = out_ptr + b * stride_ob + (hkv * GQA + g_offs[:, None]) * stride_oh + d_offs[None, :]
    tl.store(o_base, out_tile, mask=g_mask[:, None])

    # Commit current token K/V into ring buffer after history read (skip slot 0 padding lane)
    if slot > 0:
        w_idx = (pos % WINDOW).to(tl.int64)
        tl.store(kr_ptr + slot * stride_krs + w_idx * stride_krw + hkv * stride_krh + d_offs, k_new)
        tl.store(vr_ptr + slot * stride_vrs + w_idx * stride_vrw + hkv * stride_vrh + d_offs, v_new)


@triton.jit
def _swa512_verify_ring_kernel(
    q_ptr,          # [B, D_STEPS, Hq, HD]
    k_ptr,          # [B, D_STEPS, Hkv, HD]
    v_ptr,          # [B, D_STEPS, Hkv, HD]
    kr_ptr,         # [S, W, Hkv, HD] (read-only!)
    vr_ptr,         # [S, W, Hkv, HD] (read-only!)
    slot_ids_ptr,   # [B] int64 (1-based; 0 = padding lane)
    pos_ids_ptr,    # [B] int64 (start position per row)
    out_ptr,        # [B, D_STEPS, Hq, HD]
    stride_qb, stride_qs, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_ob, stride_os, stride_oh,
    scale,
    WINDOW: tl.constexpr,
    GQA: tl.constexpr,
    GQA_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Batched read-only causal SWA-512 verify kernel (zero host sync, 100% CUDA-Graph capturable).

    Grid: ``(B, D_STEPS, Hkv)`` — attends to ``k_ring[slot, hist_start..start-1]`` plus causal ``k[b, 0..s]``
    without mutating ``k_ring``/``v_ring`` (preserving wrap-around slots if tail tokens are rejected).
    """
    b = tl.program_id(0)
    s = tl.program_id(1)
    hkv = tl.program_id(2)
    slot = tl.load(slot_ids_ptr + b).to(tl.int64)
    start_pos = tl.load(pos_ids_ptr + b).to(tl.int64)
    q_pos = start_pos + s.to(tl.int64)

    d_offs = tl.arange(0, HEAD_DIM)
    g_offs = tl.arange(0, GQA_PAD)
    g_mask = g_offs < GQA

    q_base = q_ptr + b * stride_qb + s * stride_qs + (hkv * GQA + g_offs[:, None]) * stride_qh + d_offs[None, :]
    q_tile = tl.load(q_base, mask=g_mask[:, None], other=0.0)
    q_f32 = q_tile.to(tl.float32)

    # Initialize online softmax with current step s (causal self)
    k_cur = tl.load(k_ptr + b * stride_kb + s * stride_ks + hkv * stride_kh + d_offs).to(tl.float32)
    v_cur = tl.load(v_ptr + b * stride_vb + s * stride_vs + hkv * stride_vh + d_offs).to(tl.float32)
    m_i = tl.sum(q_f32 * k_cur[None, :], axis=1) * scale
    l_i = tl.full([GQA_PAD], 1.0, dtype=tl.float32)
    acc = tl.broadcast_to(v_cur[None, :], [GQA_PAD, HEAD_DIM])

    # Causal prefix within the current verify block: j in [0, s)
    for j in range(0, s):
        if (s - j) < WINDOW:
            kj = tl.load(k_ptr + b * stride_kb + j * stride_ks + hkv * stride_kh + d_offs).to(tl.float32)
            vj = tl.load(v_ptr + b * stride_vb + j * stride_vs + hkv * stride_vh + d_offs).to(tl.float32)
            sc = tl.sum(q_f32 * kj[None, :], axis=1) * scale
            m_new = tl.maximum(m_i, sc)
            alpha = tl.exp(m_i - m_new)
            pj = tl.exp(sc - m_new)
            l_i = l_i * alpha + pj
            acc = acc * alpha[:, None] + pj[:, None] * vj[None, :]
            m_i = m_new

    # History tokens in ring buffer: [max(0, q_pos - (WINDOW - 1)), start_pos)
    if slot > 0 and start_pos > 0:
        hist_start = tl.maximum(q_pos - (WINDOW - 1), 0)
        hist_len = tl.maximum((start_pos - hist_start).to(tl.int32), 0)
        kr_slot_base = kr_ptr + slot * stride_krs + hkv * stride_krh
        vr_slot_base = vr_ptr + slot * stride_vrs + hkv * stride_vrh

        for blk_start in range(0, hist_len, BLOCK_N):
            n_offs = blk_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < hist_len
            ring_idx = ((hist_start + n_offs.to(tl.int64)) % WINDOW).to(tl.int64)
            k_blk = tl.load(
                kr_slot_base + ring_idx[:, None] * stride_krw + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            v_blk = tl.load(
                vr_slot_base + ring_idx[:, None] * stride_vrw + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            scores = tl.dot(q_tile, tl.trans(k_blk)) * scale
            scores = tl.where(n_mask[None, :], scores, -float("inf"))
            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new

    out_tile = (acc / l_i[:, None]).to(q_tile.dtype)
    o_base = out_ptr + b * stride_ob + s * stride_os + (hkv * GQA + g_offs[:, None]) * stride_oh + d_offs[None, :]
    tl.store(o_base, out_tile, mask=g_mask[:, None])


@triton.jit
def _swa512_commit_ring_kernel(
    kr_ptr,         # [S, W, Hkv, HD]
    vr_ptr,         # [S, W, Hkv, HD]
    vk_ptr,         # [B, D_STEPS, Hkv, HD]
    vv_ptr,         # [B, D_STEPS, Hkv, HD]
    slot_ids_ptr,   # [B] int64
    pos_ids_ptr,    # [B] int64
    steps_ptr,      # [B] int64 (inclusive max accepted step 0..D-1)
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_vkb, stride_vks, stride_vkh,
    stride_vvb, stride_vvs, stride_vvh,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Commit accepted verify K/V tokens ``0..steps[b]`` into ``k_ring``/``v_ring`` (zero host sync)."""
    b = tl.program_id(0)
    s = tl.program_id(1)
    hkv = tl.program_id(2)
    slot = tl.load(slot_ids_ptr + b).to(tl.int64)
    max_s = tl.load(steps_ptr + b).to(tl.int64)
    if slot <= 0 or s > max_s:
        return
    start_pos = tl.load(pos_ids_ptr + b).to(tl.int64)
    w_idx = ((start_pos + s.to(tl.int64)) % WINDOW).to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM)
    kv = tl.load(vk_ptr + b * stride_vkb + s * stride_vks + hkv * stride_vkh + d_offs)
    vv = tl.load(vv_ptr + b * stride_vvb + s * stride_vvs + hkv * stride_vvh + d_offs)
    tl.store(kr_ptr + slot * stride_krs + w_idx * stride_krw + hkv * stride_krh + d_offs, kv)
    tl.store(vr_ptr + slot * stride_vrs + w_idx * stride_vrw + hkv * stride_vrh + d_offs, vv)


def swa_ring_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    window: int,
    scale: float | None = None,
) -> torch.Tensor:
    """CUDA-Graph-capturable read-only causal SWA-512 verify over ``[B, D, H, HD]``."""
    b, steps, hq, d = q.shape
    hkv = k.shape[2]
    gqa = hq // hkv
    gqa_pad = max(16, triton.next_power_of_2(gqa))
    inv_sqrt_d = (d ** -0.5) if scale is None else float(scale)
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    out = torch.empty_like(q_c)
    if b == 0 or steps == 0:
        return out
    block_n = 64 if window >= 64 else max(16, triton.next_power_of_2(window))
    _swa512_verify_ring_kernel[(b, steps, hkv)](
        q_c, k_c, v_c, k_ring, v_ring, slot_ids, pos_ids, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
        v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        inv_sqrt_d,
        WINDOW=window,
        GQA=gqa,
        GQA_PAD=gqa_pad,
        HEAD_DIM=d,
        BLOCK_N=block_n,
    )
    return out


def swa_ring_commit(
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    verify_k: torch.Tensor,
    verify_v: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    commit_steps: torch.Tensor,
    window: int,
) -> None:
    """Zero-host-sync Triton commit of accepted verify tokens into ``k_ring``/``v_ring``."""
    b = commit_steps.shape[0]
    steps = verify_k.shape[1]
    hkv = verify_k.shape[2]
    d = verify_k.shape[3]
    if b == 0 or steps == 0:
        return
    vk = verify_k if (verify_k.dtype == k_ring.dtype and verify_k.is_contiguous()) else verify_k[:b].to(k_ring.dtype).contiguous()
    vv = verify_v if (verify_v.dtype == v_ring.dtype and verify_v.is_contiguous()) else verify_v[:b].to(v_ring.dtype).contiguous()
    _swa512_commit_ring_kernel[(b, steps, hkv)](
        k_ring, v_ring, vk, vv, slot_ids[:b], pos_ids[:b], commit_steps,
        k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
        v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
        vk.stride(0), vk.stride(1), vk.stride(2),
        vv.stride(0), vv.stride(1), vv.stride(2),
        WINDOW=window,
        HEAD_DIM=d,
    )


@triton.jit
def _dspark_store_ctx_kv_kernel(
    k_raw_ptr,      # [B, D_STEPS, Hkv, HD]
    v_raw_ptr,      # [B, D_STEPS, Hkv, HD]
    kr_ptr,         # [R+1, RING_CAP, Hkv, HD]
    vr_ptr,         # [R+1, RING_CAP, Hkv, HD]
    knw_ptr,        # [HD] float32
    cos_ptr,        # [ROPE_CAP, HALF_D] float32
    sin_ptr,        # [ROPE_CAP, HALF_D] float32
    rows1_ptr,      # [B] int64
    starts_ptr,     # [B] int64
    accepts_ptr,    # [B] int64
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_cs,
    eps,
    RING_CAP,
    ROPE_CAP,
    HALF_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Fused FP32 k_norm + NeoX half-split RoPE + DSpark context ring scatter (zero host sync, capturable)."""
    b = tl.program_id(0)
    s = tl.program_id(1)
    hkv = tl.program_id(2)
    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    acc = tl.load(accepts_ptr + b).to(tl.int64)
    if row1 <= 0 or s >= acc:
        return
    pos = tl.load(starts_ptr + b).to(tl.int64) + s.to(tl.int64)
    pos_c = tl.minimum(tl.maximum(pos, 0), ROPE_CAP - 1)
    w_idx = (pos % RING_CAP).to(tl.int64)

    h_offs = tl.arange(0, HALF_D)
    k_base = k_raw_ptr + b * stride_kb + s * stride_ks + hkv * stride_kh
    k1 = tl.load(k_base + h_offs).to(tl.float32)
    k2 = tl.load(k_base + HALF_D + h_offs).to(tl.float32)
    mean_sq = (tl.sum(k1 * k1, axis=0) + tl.sum(k2 * k2, axis=0)) / HEAD_DIM
    rrms = tl.math.rsqrt(mean_sq + eps)
    w1 = tl.load(knw_ptr + h_offs).to(tl.float32)
    w2 = tl.load(knw_ptr + HALF_D + h_offs).to(tl.float32)
    k1 = k1 * rrms * w1
    k2 = k2 * rrms * w2

    cos = tl.load(cos_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    sin = tl.load(sin_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    o1 = k1 * cos - k2 * sin
    o2 = k2 * cos + k1 * sin

    kr_dst = kr_ptr + row1 * stride_krs + w_idx * stride_krw + hkv * stride_krh
    tl.store(kr_dst + h_offs, o1)
    tl.store(kr_dst + HALF_D + h_offs, o2)

    d_offs = tl.arange(0, HEAD_DIM)
    v_val = tl.load(v_raw_ptr + b * stride_vb + s * stride_vs + hkv * stride_vh + d_offs)
    tl.store(vr_ptr + row1 * stride_vrs + w_idx * stride_vrw + hkv * stride_vrh + d_offs, v_val)


@triton.jit
def _dspark_block_attn_kernel(
    q_ptr,          # [B, Q_LEN, Hq, HD]
    kb_ptr,         # [B, Q_LEN, Hkv, HD]
    vb_ptr,         # [B, Q_LEN, Hkv, HD]
    kr_ptr,         # [R+1, RING_CAP, Hkv, HD]
    vr_ptr,         # [R+1, RING_CAP, Hkv, HD]
    rows1_ptr,      # [B] int64
    cstarts_ptr,    # [B] int64
    cends_ptr,      # [B] int64
    out_ptr,        # [B, Q_LEN, Hq, HD]
    stride_qb, stride_qs, stride_qh,
    stride_kbb, stride_kbs, stride_kbh,
    stride_vbb, stride_vbs, stride_vbh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_ob, stride_os, stride_oh,
    scale,
    RING_CAP,
    Q_LEN: tl.constexpr,
    GQA: tl.constexpr,
    GQA_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr = False,
):
    """Zero-copy DSpark block attention over context KV ring + block K/V (100% CUDA-Graph capturable)."""
    b = tl.program_id(0)
    s = tl.program_id(1)
    hkv = tl.program_id(2)

    d_offs = tl.arange(0, HEAD_DIM)
    g_offs = tl.arange(0, GQA_PAD)
    g_mask = g_offs < GQA

    q_base = q_ptr + b * stride_qb + s * stride_qs + (hkv * GQA + g_offs[:, None]) * stride_qh + d_offs[None, :]
    q_tile = tl.load(q_base, mask=g_mask[:, None], other=0.0)
    q_f32 = q_tile.to(tl.float32)

    # 1. Self-attention over current draft block (j = 0 .. s if CAUSAL else 0 .. Q_LEN - 1)
    k0 = tl.load(kb_ptr + b * stride_kbb + hkv * stride_kbh + d_offs).to(tl.float32)
    v0 = tl.load(vb_ptr + b * stride_vbb + hkv * stride_vbh + d_offs).to(tl.float32)
    m_i = tl.sum(q_f32 * k0[None, :], axis=1) * scale
    l_i = tl.full([GQA_PAD], 1.0, dtype=tl.float32)
    acc = tl.broadcast_to(v0[None, :], [GQA_PAD, HEAD_DIM])

    end_j = (s + 1) if CAUSAL else Q_LEN
    for j in range(1, end_j):
        kj = tl.load(kb_ptr + b * stride_kbb + j * stride_kbs + hkv * stride_kbh + d_offs).to(tl.float32)
        vj = tl.load(vb_ptr + b * stride_vbb + j * stride_vbs + hkv * stride_vbh + d_offs).to(tl.float32)
        sc = tl.sum(q_f32 * kj[None, :], axis=1) * scale
        m_new = tl.maximum(m_i, sc)
        alpha = tl.exp(m_i - m_new)
        pj = tl.exp(sc - m_new)
        l_i = l_i * alpha + pj
        acc = acc * alpha[:, None] + pj[:, None] * vj[None, :]
        m_i = m_new

    # 2. Zero-copy cross-attention directly over populated context KV ring [max(cstart, cend - RING_CAP), cend)
    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    cstart = tl.load(cstarts_ptr + b).to(tl.int64)
    cend = tl.load(cends_ptr + b).to(tl.int64)
    if row1 > 0 and cstart >= 0 and cend > cstart:
        hist_start = tl.maximum(cstart, cend - RING_CAP)
        hist_len = (cend - hist_start).to(tl.int32)
        kr_base = kr_ptr + row1 * stride_krs + hkv * stride_krh
        vr_base = vr_ptr + row1 * stride_vrs + hkv * stride_vrh

        for blk_start in range(0, hist_len, BLOCK_N):
            n_offs = blk_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < hist_len
            ring_idx = ((hist_start + n_offs.to(tl.int64)) % RING_CAP).to(tl.int64)
            k_blk = tl.load(
                kr_base + ring_idx[:, None] * stride_krw + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            v_blk = tl.load(
                vr_base + ring_idx[:, None] * stride_vrw + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            scores = tl.dot(q_tile, tl.trans(k_blk)) * scale
            scores = tl.where(n_mask[None, :], scores, -float("inf"))
            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(n_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new

    out_tile = (acc / l_i[:, None]).to(q_tile.dtype)
    o_base = out_ptr + b * stride_ob + s * stride_os + (hkv * GQA + g_offs[:, None]) * stride_oh + d_offs[None, :]
    tl.store(o_base, out_tile, mask=g_mask[:, None])


def dspark_store_kv(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    accepts: torch.Tensor,
    eps: float = 1e-12,
) -> None:
    """Zero-host-sync Triton fused k_norm + NeoX RoPE + DSpark context KV ring scatter."""
    b, d_steps, hkv, hd = k_raw.shape
    if b == 0 or d_steps == 0:
        return
    kc = k_raw.contiguous()
    vc = v_raw.contiguous()
    _dspark_store_ctx_kv_kernel[(b, d_steps, hkv)](
        kc, vc, k_ring, v_ring,
        k_norm_w.contiguous(), cos_table.contiguous(), sin_table.contiguous(),
        rows1, starts, accepts,
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
        v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
        cos_table.stride(0),
        float(eps),
        int(k_ring.shape[1]),
        int(cos_table.shape[0]),
        HALF_D=hd // 2,
        HEAD_DIM=hd,
    )


def dspark_block_attn(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rows1: torch.Tensor,
    ctx_starts: torch.Tensor,
    ctx_ends: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Zero-copy CUDA-Graph-capturable Triton DSpark block attention."""
    b, q_len, hq, hd = q.shape
    hkv = k_blk.shape[2]
    gqa = hq // hkv
    gqa_pad = max(16, triton.next_power_of_2(gqa))
    inv_sqrt_d = (hd ** -0.5) if scale is None else float(scale)
    qc = q.contiguous()
    kc = k_blk.contiguous()
    vc = v_blk.contiguous()
    out = torch.empty_like(qc)
    if b == 0 or q_len == 0:
        return out
    _dspark_block_attn_kernel[(b, q_len, hkv)](
        qc, kc, vc, k_ring, v_ring, rows1, ctx_starts, ctx_ends, out,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
        v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        inv_sqrt_d,
        int(k_ring.shape[1]),
        Q_LEN=q_len,
        GQA=gqa,
        GQA_PAD=gqa_pad,
        HEAD_DIM=hd,
        BLOCK_N=64,
        CAUSAL=causal,
    )
    return out


@triton.jit
def _dspark_store_paged_kv_kernel(
    k_raw_ptr,      # [B, D_STEPS, Hkv, HD]
    v_raw_ptr,      # [B, D_STEPS, Hkv, HD]
    kp_ptr,         # [NUM_SLOTS, Hkv, HD]
    vp_ptr,         # [NUM_SLOTS, Hkv, HD]
    r2t_ptr,        # [MAX_ROWS + 1, MAX_CTX] int32
    knw_ptr,        # [HD] float32
    cos_ptr,        # [ROPE_CAP, HALF_D] float32
    sin_ptr,        # [ROPE_CAP, HALF_D] float32
    rows1_ptr,      # [B] int64
    starts_ptr,     # [B] int64
    accepts_ptr,    # [B] int64
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_kps, stride_kph,
    stride_vps, stride_vph,
    stride_r2t,
    stride_cs,
    eps,
    ROPE_CAP,
    HALF_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Fused FP32 k_norm + NeoX RoPE + Radix-cached paged KV scatter for DSpark context (zero host sync)."""
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    hkv = tl.program_id(2).to(tl.int64)
    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    acc = tl.load(accepts_ptr + b).to(tl.int64)
    if row1 <= 0 or s >= acc:
        return
    pos = tl.load(starts_ptr + b).to(tl.int64) + s
    pos_c = tl.minimum(tl.maximum(pos, 0), ROPE_CAP - 1)
    slot = tl.load(r2t_ptr + row1 * stride_r2t + pos).to(tl.int64)

    h_offs = tl.arange(0, HALF_D)
    k_base = k_raw_ptr + b * stride_kb + s * stride_ks + hkv * stride_kh
    k1 = tl.load(k_base + h_offs).to(tl.float32)
    k2 = tl.load(k_base + HALF_D + h_offs).to(tl.float32)
    mean_sq = (tl.sum(k1 * k1, axis=0) + tl.sum(k2 * k2, axis=0)) / HEAD_DIM
    rrms = tl.math.rsqrt(mean_sq + eps)
    w1 = tl.load(knw_ptr + h_offs).to(tl.float32)
    w2 = tl.load(knw_ptr + HALF_D + h_offs).to(tl.float32)
    k1 = k1 * rrms * w1
    k2 = k2 * rrms * w2

    cos = tl.load(cos_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    sin = tl.load(sin_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    o1 = k1 * cos - k2 * sin
    o2 = k2 * cos + k1 * sin

    kp_dst = kp_ptr + slot * stride_kps + hkv * stride_kph
    tl.store(kp_dst + h_offs, o1)
    tl.store(kp_dst + HALF_D + h_offs, o2)

    d_offs = tl.arange(0, HEAD_DIM)
    v_val = tl.load(v_raw_ptr + b * stride_vb + s * stride_vs + hkv * stride_vh + d_offs)
    tl.store(vp_ptr + slot * stride_vps + hkv * stride_vph + d_offs, v_val)


@triton.jit
def _dspark_store_paged_kv_prefill_kernel(
    all_kv_ptr,     # [T, L, 2 * Hkv * HD] bf16
    kp_ptrs_ptr,    # [L] int64 device pointers -> [NUM_SLOTS, Hkv, HD] bf16
    vp_ptrs_ptr,    # [L] int64 device pointers -> [NUM_SLOTS, Hkv, HD] bf16
    knw_all_ptr,    # [L, HD] float32
    r2t_ptr,        # [MAX_ROWS + 1, MAX_CTX] int32
    cos_ptr,        # [ROPE_CAP, HALF_D] float32
    sin_ptr,        # [ROPE_CAP, HALF_D] float32
    tok_row1_ptr,   # [T] int64
    tok_pos_ptr,    # [T] int64
    stride_kvt, stride_kvl,
    stride_knwl,
    stride_kps, stride_kph,
    stride_vps, stride_vph,
    stride_r2t,
    stride_cs,
    eps,
    ROPE_CAP,
    HKV: tl.constexpr,
    HALF_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Single-launch fused FP32 k_norm + NeoX RoPE + paged KV scatter across ALL prefill tokens & ALL DSpark layers."""
    t = tl.program_id(0).to(tl.int64)
    lh = tl.program_id(1).to(tl.int64)
    li = lh // HKV
    hkv = lh % HKV

    row1 = tl.load(tok_row1_ptr + t).to(tl.int64)
    if row1 <= 0:
        return
    pos = tl.load(tok_pos_ptr + t).to(tl.int64)
    pos_c = tl.minimum(tl.maximum(pos, 0), ROPE_CAP - 1)
    slot = tl.load(r2t_ptr + row1 * stride_r2t + pos).to(tl.int64)

    h_offs = tl.arange(0, HALF_D)
    kv_row = all_kv_ptr + t * stride_kvt + li * stride_kvl
    k_base = kv_row + hkv * HEAD_DIM
    k1 = tl.load(k_base + h_offs).to(tl.float32)
    k2 = tl.load(k_base + HALF_D + h_offs).to(tl.float32)
    mean_sq = (tl.sum(k1 * k1, axis=0) + tl.sum(k2 * k2, axis=0)) / HEAD_DIM
    rrms = tl.math.rsqrt(mean_sq + eps)
    knw_base = knw_all_ptr + li * stride_knwl
    w1 = tl.load(knw_base + h_offs).to(tl.float32)
    w2 = tl.load(knw_base + HALF_D + h_offs).to(tl.float32)
    k1 = k1 * rrms * w1
    k2 = k2 * rrms * w2

    cos = tl.load(cos_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    sin = tl.load(sin_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    o1 = (k1 * cos - k2 * sin).to(tl.bfloat16)
    o2 = (k2 * cos + k1 * sin).to(tl.bfloat16)

    kp_addr = tl.load(kp_ptrs_ptr + li).to(tl.uint64)
    vp_addr = tl.load(vp_ptrs_ptr + li).to(tl.uint64)
    kp_ptr = kp_addr.to(tl.pointer_type(tl.bfloat16))
    vp_ptr = vp_addr.to(tl.pointer_type(tl.bfloat16))

    kp_dst = kp_ptr + slot * stride_kps + hkv * stride_kph
    tl.store(kp_dst + h_offs, o1)
    tl.store(kp_dst + HALF_D + h_offs, o2)

    d_offs = tl.arange(0, HEAD_DIM)
    v_val = tl.load(kv_row + (HKV + hkv) * HEAD_DIM + d_offs)
    tl.store(vp_ptr + slot * stride_vps + hkv * stride_vph + d_offs, v_val)


@triton.jit
def _dspark_store_paged_kv_all_kernel(
    all_kv_ptr,     # [B, D, L, 2 * Hkv * HD] bf16
    kp_ptrs_ptr,    # [L] int64 device pointers -> [NUM_SLOTS, Hkv, HD] bf16
    vp_ptrs_ptr,    # [L] int64 device pointers -> [NUM_SLOTS, Hkv, HD] bf16
    knw_all_ptr,    # [L, HD] float32
    r2t_ptr,        # [MAX_ROWS + 1, MAX_CTX] int32
    cos_ptr,        # [ROPE_CAP, HALF_D] float32
    sin_ptr,        # [ROPE_CAP, HALF_D] float32
    rows1_ptr,      # [B] int64
    starts_ptr,     # [B] int64
    accepts_ptr,    # [B] int64
    stride_kvb, stride_kvs, stride_kvl,
    stride_knwl,
    stride_kps, stride_kph,
    stride_vps, stride_vph,
    stride_r2t,
    stride_cs,
    eps,
    ROPE_CAP,
    HKV: tl.constexpr,
    HALF_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Single-launch CUDA-Graph-safe fused FP32 k_norm + NeoX RoPE + paged KV scatter across ALL DSpark layers."""
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    lh = tl.program_id(2).to(tl.int64)
    li = lh // HKV
    hkv = lh % HKV

    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    acc = tl.load(accepts_ptr + b).to(tl.int64)
    if row1 <= 0 or s >= acc:
        return
    start_pos = tl.load(starts_ptr + b).to(tl.int64)
    pos = start_pos + s
    pos_c = tl.minimum(tl.maximum(pos, 0), ROPE_CAP - 1)
    slot = tl.load(r2t_ptr + row1 * stride_r2t + pos).to(tl.int64)

    h_offs = tl.arange(0, HALF_D)
    kv_row = all_kv_ptr + b * stride_kvb + s * stride_kvs + li * stride_kvl
    k_base = kv_row + hkv * HEAD_DIM
    k1 = tl.load(k_base + h_offs).to(tl.float32)
    k2 = tl.load(k_base + HALF_D + h_offs).to(tl.float32)
    mean_sq = (tl.sum(k1 * k1, axis=0) + tl.sum(k2 * k2, axis=0)) / HEAD_DIM
    rrms = tl.math.rsqrt(mean_sq + eps)
    knw_base = knw_all_ptr + li * stride_knwl
    w1 = tl.load(knw_base + h_offs).to(tl.float32)
    w2 = tl.load(knw_base + HALF_D + h_offs).to(tl.float32)
    k1 = k1 * rrms * w1
    k2 = k2 * rrms * w2

    cos = tl.load(cos_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    sin = tl.load(sin_ptr + pos_c * stride_cs + h_offs).to(tl.float32)
    o1 = (k1 * cos - k2 * sin).to(tl.bfloat16)
    o2 = (k2 * cos + k1 * sin).to(tl.bfloat16)

    kp_addr = tl.load(kp_ptrs_ptr + li).to(tl.uint64)
    vp_addr = tl.load(vp_ptrs_ptr + li).to(tl.uint64)
    kp_ptr = kp_addr.to(tl.pointer_type(tl.bfloat16))
    vp_ptr = vp_addr.to(tl.pointer_type(tl.bfloat16))

    kp_dst = kp_ptr + slot * stride_kps + hkv * stride_kph
    tl.store(kp_dst + h_offs, o1)
    tl.store(kp_dst + HALF_D + h_offs, o2)

    d_offs = tl.arange(0, HEAD_DIM)
    v_val = tl.load(kv_row + (HKV + hkv) * HEAD_DIM + d_offs)
    tl.store(vp_ptr + slot * stride_vps + hkv * stride_vph + d_offs, v_val)


@triton.jit
def _dspark_paged_block_attn_splitk_kernel(
    q_ptr,          # [B, Q_LEN, Hq, HD]
    kb_ptr,         # [B, Q_LEN, Hkv, HD]
    vb_ptr,         # [B, Q_LEN, Hkv, HD]
    kp_ptr,         # [NUM_SLOTS, Hkv, HD]
    vp_ptr,         # [NUM_SLOTS, Hkv, HD]
    r2t_ptr,        # [MAX_ROWS + 1, MAX_CTX] int32
    rows1_ptr,      # [B] int64
    cends_ptr,      # [B] int64
    mid_o_ptr,      # [B * Q_LEN, Hq, NUM_SPLITS, HD] fp32
    mid_lse_ptr,    # [B * Q_LEN, Hq, NUM_SPLITS] fp32
    stride_qb, stride_qs, stride_qh,
    stride_kbb, stride_kbs, stride_kbh,
    stride_vbb, stride_vbs, stride_vbh,
    stride_kps, stride_kph,
    stride_vps, stride_vph,
    stride_r2t,
    stride_mobq, stride_moh, stride_mosp,
    stride_mlbq, stride_mlh,
    scale_log2,
    WINDOW,
    Q_LEN: tl.constexpr,
    GQA: tl.constexpr,
    M_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    CAUSAL: tl.constexpr = False,
):
    """Packed-Q Split-K Tensor-Core DSpark block attention over paged KV (reads KV ONCE for all Q_LEN tokens!)."""
    b = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    sp_id = tl.program_id(2).to(tl.int64)

    r = tl.arange(0, M_PAD)
    r_mask = r < (Q_LEN * GQA)
    s_idx = (r // GQA).to(tl.int64)
    g_idx = (r % GQA).to(tl.int64)
    head_ids = hkv * GQA + g_idx
    d_offs = tl.arange(0, HEAD_DIM)

    q_base = q_ptr + b * stride_qb + s_idx[:, None] * stride_qs + head_ids[:, None] * stride_qh + d_offs[None, :]
    q_tile = tl.load(q_base, mask=r_mask[:, None], other=0.0)
    q_f32 = q_tile.to(tl.float32)

    m_i = tl.full([M_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_PAD], dtype=tl.float32)
    acc = tl.zeros([M_PAD, HEAD_DIM], dtype=tl.float32)

    # Split 0 handles self-attention over current draft block (j = 0 .. s if CAUSAL else 0 .. Q_LEN - 1)
    if sp_id == 0:
        for j in tl.static_range(Q_LEN):
            kj = tl.load(kb_ptr + b * stride_kbb + j * stride_kbs + hkv * stride_kbh + d_offs).to(tl.float32)
            vj = tl.load(vb_ptr + b * stride_vbb + j * stride_vbs + hkv * stride_vbh + d_offs).to(tl.float32)
            sc = tl.sum(q_f32 * kj[None, :], axis=1) * scale_log2
            valid_j = (r_mask & (j <= s_idx)) if CAUSAL else r_mask
            sc = tl.where(valid_j, sc, -float("inf"))
            m_new = tl.maximum(m_i, sc)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_safe))
            pj = tl.where(valid_j, tl.exp2(sc - m_safe), 0.0)
            l_i = l_i * alpha + pj
            acc = acc * alpha[:, None] + pj[:, None] * vj[None, :]
            m_i = m_new

    # All splits cooperatively scan Radix-cached paged context [max(0, cend - WINDOW), cend) ONCE for all Q_LEN*GQA queries
    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    cend = tl.load(cends_ptr + b).to(tl.int64)
    if row1 > 0 and cend > 0:
        hist_start = tl.maximum(cend - WINDOW, 0)
        hist_len = (cend - hist_start).to(tl.int32)
        raw_chunk = (hist_len + NUM_SPLITS - 1) // NUM_SPLITS
        chunk = ((raw_chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        s_lo = (sp_id * chunk).to(tl.int32)
        s_hi = tl.minimum(s_lo + chunk, hist_len)
        r2t_row = r2t_ptr + row1 * stride_r2t

        for blk_start in range(s_lo, s_hi, BLOCK_N):
            n_offs = blk_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < s_hi
            pos = hist_start + n_offs.to(tl.int64)
            slots = tl.load(r2t_row + pos, mask=n_mask, other=0).to(tl.int64)
            k_blk = tl.load(
                kp_ptr + slots[:, None] * stride_kps + hkv * stride_kph + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            v_blk = tl.load(
                vp_ptr + slots[:, None] * stride_vps + hkv * stride_vph + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(q_tile.dtype)
            scores = tl.dot(q_tile, tl.trans(k_blk)) * scale_log2
            scores = tl.where(n_mask[None, :], scores, -float("inf"))
            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_safe))
            p = tl.where(n_mask[None, :], tl.exp2(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
            m_i = m_new

    has_val = l_i > 0.0
    safe_l = tl.where(has_val, l_i, 1.0)
    lse = tl.where(has_val, m_i + tl.log2(safe_l), -float("inf"))
    part_o = tl.where(has_val[:, None], acc / safe_l[:, None], 0.0)

    bq_idx = b * Q_LEN + s_idx
    tl.store(
        mid_lse_ptr + bq_idx * stride_mlbq + head_ids * stride_mlh + sp_id,
        lse,
        mask=r_mask,
    )
    tl.store(
        mid_o_ptr + bq_idx[:, None] * stride_mobq + head_ids[:, None] * stride_moh + sp_id * stride_mosp + d_offs[None, :],
        part_o,
        mask=r_mask[:, None],
    )


@triton.jit
def _dspark_paged_reduce_kernel(
    mid_o_ptr,      # [B * Q_LEN, Hq, NUM_SPLITS, HD] fp32
    mid_lse_ptr,    # [B * Q_LEN, Hq, NUM_SPLITS] fp32
    out_ptr,        # [B, Q_LEN, Hq, HD] bf16
    stride_mobq, stride_moh, stride_mosp,
    stride_mlbq, stride_mlh,
    stride_ob, stride_os, stride_oh,
    Q_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage-2 Split-K base-2 log-sum-exp reduction for DSpark paged block attention."""
    bq = tl.program_id(0).to(tl.int64)
    hq_i = tl.program_id(1).to(tl.int64)
    sp_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, HEAD_DIM)

    lse_vec = tl.load(mid_lse_ptr + bq * stride_mlbq + hq_i * stride_mlh + sp_offs)
    m_max = tl.max(lse_vec, axis=0)
    w = tl.where(lse_vec == -float("inf"), 0.0, tl.exp2(lse_vec - m_max))
    w_sum = tl.sum(w, axis=0)
    o_mat = tl.load(
        mid_o_ptr + bq * stride_mobq + hq_i * stride_moh + sp_offs[:, None] * stride_mosp + d_offs[None, :]
    )
    out_row = tl.sum(o_mat * w[:, None], axis=0) / w_sum

    b = bq // Q_LEN
    s = bq % Q_LEN
    tl.store(out_ptr + b * stride_ob + s * stride_os + hq_i * stride_oh + d_offs, out_row)


class DSparkAttnScratch:
    """Per-instance Split-K scratch buffers for CUDA-Graph-capturable DSpark paged attention."""

    def __init__(self, num_splits: int = 16) -> None:
        self.num_splits = num_splits
        self._bufs: dict[tuple[Any, ...], tuple[int, torch.Tensor, torch.Tensor]] = {}
        self._retired: list[tuple[torch.Tensor, torch.Tensor]] = []

    def get(
        self, device: torch.device, bq: int, hq: int, hd: int, splits: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sp = self.num_splits if splits is None else splits
        key = (device, hq, hd, sp)
        cur = self._bufs.get(key)
        if cur is not None and cur[0] >= bq:
            return cur[1][:bq], cur[2][:bq]
        if cur is not None:
            # Keep replaced buffers alive so previously captured CUDA Graphs never dangle freed pointers.
            self._retired.append((cur[1], cur[2]))
        cap_bq = max(bq, 256 * 8)
        with torch.inference_mode(False):
            mid_o = torch.empty((cap_bq, hq, sp, hd), dtype=torch.float32, device=device)
            mid_lse = torch.empty((cap_bq, hq, sp), dtype=torch.float32, device=device)
        self._bufs[key] = (cap_bq, mid_o, mid_lse)
        return mid_o[:bq], mid_lse[:bq]


def dspark_store_paged_kv(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    accepts: torch.Tensor,
    eps: float = 1e-12,
) -> None:
    """Zero-host-sync Triton fused k_norm + NeoX RoPE + Radix-cached paged KV scatter."""
    b, d_steps, hkv, hd = k_raw.shape
    if b == 0 or d_steps == 0:
        return
    kc = k_raw.contiguous()
    vc = v_raw.contiguous()
    kp = k_pool.view(-1, hkv, hd)
    vp = v_pool.view(-1, hkv, hd)
    _dspark_store_paged_kv_kernel[(b, d_steps, hkv)](
        kc, vc, kp, vp, req_to_token,
        k_norm_w.contiguous(), cos_table.contiguous(), sin_table.contiguous(),
        rows1, starts, accepts,
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        kp.stride(0), kp.stride(1),
        vp.stride(0), vp.stride(1),
        req_to_token.stride(0),
        cos_table.stride(0),
        float(eps),
        int(cos_table.shape[0]),
        HALF_D=hd // 2,
        HEAD_DIM=hd,
    )


def dspark_store_paged_kv_prefill(
    all_kv: torch.Tensor,
    k_pools: Sequence[torch.Tensor],
    v_pools: Sequence[torch.Tensor],
    k_norm_w_all: torch.Tensor,
    req_to_token: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    tok_row1: torch.Tensor,
    tok_pos: torch.Tensor,
    hkv: int,
    hd: int,
    *,
    eps: float = 1e-12,
    ptrs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Single-launch fused FP32 k_norm + NeoX RoPE + paged KV scatter across ALL prefill tokens & ALL DSpark layers."""
    tot_tok = int(all_kv.shape[0])
    num_layers = len(k_pools)
    if tot_tok == 0 or num_layers == 0:
        return
    kv_c = all_kv.contiguous()
    kp0 = k_pools[0].view(-1, hkv, hd)
    vp0 = v_pools[0].view(-1, hkv, hd)
    if ptrs is None:
        dev = kv_c.device
        kp_ptrs = torch.tensor([p.data_ptr() for p in k_pools], dtype=torch.int64, device=dev)
        vp_ptrs = torch.tensor([p.data_ptr() for p in v_pools], dtype=torch.int64, device=dev)
    else:
        kp_ptrs, vp_ptrs = ptrs
    knw_c = k_norm_w_all.contiguous()
    cos_c = cos_table.contiguous()
    sin_c = sin_table.contiguous()
    _dspark_store_paged_kv_prefill_kernel[(tot_tok, num_layers * hkv)](
        kv_c, kp_ptrs, vp_ptrs, knw_c, req_to_token, cos_c, sin_c,
        tok_row1, tok_pos,
        kv_c.stride(0), kv_c.stride(1),
        knw_c.stride(0),
        kp0.stride(0), kp0.stride(1),
        vp0.stride(0), vp0.stride(1),
        req_to_token.stride(0),
        cos_c.stride(0),
        float(eps),
        int(cos_c.shape[0]),
        HKV=hkv,
        HALF_D=hd // 2,
        HEAD_DIM=hd,
    )


def dspark_store_paged_kv_all(
    all_kv: torch.Tensor,
    k_pools: Sequence[torch.Tensor],
    v_pools: Sequence[torch.Tensor],
    k_norm_w_all: torch.Tensor,
    req_to_token: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    accepts: torch.Tensor,
    hkv: int,
    hd: int,
    *,
    eps: float = 1e-12,
    ptrs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Single-launch CUDA-Graph-safe store of accepted DSpark verify K/V tokens across all layers."""
    b, d_steps = int(all_kv.shape[0]), int(all_kv.shape[1])
    num_layers = len(k_pools)
    if b == 0 or d_steps == 0 or num_layers == 0:
        return
    kv_c = all_kv.contiguous()
    kp0 = k_pools[0].view(-1, hkv, hd)
    vp0 = v_pools[0].view(-1, hkv, hd)
    if ptrs is None:
        dev = kv_c.device
        kp_ptrs = torch.tensor([p.data_ptr() for p in k_pools], dtype=torch.int64, device=dev)
        vp_ptrs = torch.tensor([p.data_ptr() for p in v_pools], dtype=torch.int64, device=dev)
    else:
        kp_ptrs, vp_ptrs = ptrs
    knw_c = k_norm_w_all.contiguous()
    cos_c = cos_table.contiguous()
    sin_c = sin_table.contiguous()
    _dspark_store_paged_kv_all_kernel[(b, d_steps, num_layers * hkv)](
        kv_c, kp_ptrs, vp_ptrs, knw_c, req_to_token, cos_c, sin_c,
        rows1, starts, accepts,
        kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
        knw_c.stride(0),
        kp0.stride(0), kp0.stride(1),
        vp0.stride(0), vp0.stride(1),
        req_to_token.stride(0),
        cos_c.stride(0),
        float(eps),
        int(cos_c.shape[0]),
        HKV=hkv,
        HALF_D=hd // 2,
        HEAD_DIM=hd,
    )


def dspark_paged_block_attn(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    ctx_ends: torch.Tensor,
    window: int = 32768,
    scale: float | None = None,
    causal: bool = False,
    *,
    page_size: int = 1,
    pack_pages: bool = True,
    scratch: DSparkAttnScratch | None = None,
    sm103_scratch: Any = None,
) -> torch.Tensor:
    """SM103 Blackwell trtllm-gen + page-16 coalesced Triton DSpark block attention over paged KV."""
    from kernels.ergo_gpu import sm103_dspark_attn

    b, q_len, hq, hd = q.shape
    hkv = k_blk.shape[2]
    inv_sqrt_d = (hd ** -0.5) if scale is None else float(scale)
    if (
        sm103_scratch is not None
        and sm103_dspark_attn.can_use_sm103_dspark_attn(q, k_blk, k_pool, page_size)
    ):
        return sm103_dspark_attn.run_dspark_paged_block_attn_sm103(
            q,
            k_blk,
            v_blk,
            k_pool,
            v_pool,
            req_to_token,
            rows1,
            ctx_ends,
            int(window),
            inv_sqrt_d,
            bool(causal),
            scratch=sm103_scratch,
            pack_pages=pack_pages,
        )
    gqa = hq // hkv
    m_pad = max(16, triton.next_power_of_2(q_len * gqa))
    scale_log2 = inv_sqrt_d * 1.4426950408889634
    qc = q.contiguous()
    kc = k_blk.contiguous()
    vc = v_blk.contiguous()
    out = torch.empty_like(qc)
    if b == 0 or q_len == 0:
        return out
    kp = k_pool.view(-1, hkv, hd)
    vp = v_pool.view(-1, hkv, hd)
    num_splits = 32 if b <= 4 else (16 if b <= 16 else (8 if b <= 64 else 4))
    bq = b * q_len
    if scratch is not None:
        mid_o, mid_lse = scratch.get(q.device, bq, hq, hd, splits=num_splits)
    else:
        mid_o = torch.empty((bq, hq, num_splits, hd), dtype=torch.float32, device=q.device)
        mid_lse = torch.empty((bq, hq, num_splits), dtype=torch.float32, device=q.device)
    _dspark_paged_block_attn_splitk_kernel[(b, hkv, num_splits)](
        qc, kc, vc, kp, vp, req_to_token, rows1, ctx_ends, mid_o, mid_lse,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        kp.stride(0), kp.stride(1),
        vp.stride(0), vp.stride(1),
        req_to_token.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        scale_log2,
        int(window),
        Q_LEN=q_len,
        GQA=gqa,
        M_PAD=m_pad,
        HEAD_DIM=hd,
        BLOCK_N=64,
        NUM_SPLITS=num_splits,
        CAUSAL=causal,
        num_warps=4,
        num_stages=3,
    )
    _dspark_paged_reduce_kernel[(bq, hq)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        Q_LEN=q_len,
        HEAD_DIM=hd,
        NUM_SPLITS=num_splits,
        num_warps=1,
    )
    return out


@triton.jit
def _swa512_prefill_ring_kernel(
    q_ptr,          # [QL, Hq, D]
    k_ptr,          # [QL, Hkv, D]
    v_ptr,          # [QL, Hkv, D]
    kr_ptr,         # [S, W, Hkv, D]
    vr_ptr,         # [S, W, Hkv, D]
    out_ptr,        # [QL, Hq, D]
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_ot, stride_oh,
    ql,
    start_pos,
    slot,
    scale,
    WINDOW: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """O(L * WINDOW) FlashAttention SWA-512 prefill kernel reading ring history + contiguous chunk K/V.

    Zero O(L^2) dense attention mask allocation; <= 9 key tiles per 64-token query block!
    """
    pid_m = tl.program_id(0).to(tl.int64)
    hq_i = tl.program_id(1).to(tl.int64)
    hkv_i = hq_i // GQA

    q_m0 = pid_m * BLOCK_M
    m_offs = q_m0 + tl.arange(0, BLOCK_M)
    q_mask = m_offs < ql
    q_pos = start_pos + m_offs
    d_offs = tl.arange(0, HEAD_DIM)

    q_tile = tl.load(
        q_ptr + m_offs[:, None] * stride_qt + hq_i * stride_qh + d_offs[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # 1. History tokens in k_ring/v_ring: [max(0, start_pos + q_m0 - (WINDOW - 1)), start_pos)
    if slot > 0 and start_pos > 0:
        h_lo = tl.maximum(start_pos + q_m0 - (WINDOW - 1), 0)
        h_len = (start_pos - h_lo).to(tl.int32)
        if h_len > 0:
            kr_base = kr_ptr + slot * stride_krs + hkv_i * stride_krh
            vr_base = vr_ptr + slot * stride_vrs + hkv_i * stride_vrh
            for h_blk in range(0, h_len, BLOCK_N):
                n_offs = h_blk + tl.arange(0, BLOCK_N)
                n_mask = n_offs < h_len
                k_pos = h_lo + n_offs.to(tl.int64)
                ring_idx = (k_pos % WINDOW).to(tl.int64)
                k_tile = tl.load(
                    kr_base + ring_idx[:, None] * stride_krw + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(q_tile.dtype)
                v_tile = tl.load(
                    vr_base + ring_idx[:, None] * stride_vrw + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(q_tile.dtype)
                scores = tl.dot(q_tile, tl.trans(k_tile)) * scale
                delta = q_pos[:, None] - k_pos[None, :]
                valid = q_mask[:, None] & n_mask[None, :] & (delta >= 0) & (delta < WINDOW)
                scores = tl.where(valid, scores, -float("inf"))
                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
                p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
                m_i = m_new

    # 2. Contiguous new tokens in this prefill chunk: local [max(0, q_m0 - (WINDOW - 1)), min(q_m0 + BLOCK_M, ql))
    n_lo = tl.maximum(q_m0 - (WINDOW - 1), 0).to(tl.int32)
    n_hi = tl.minimum(q_m0 + BLOCK_M, ql).to(tl.int32)
    k_head_base = k_ptr + hkv_i * stride_kh
    v_head_base = v_ptr + hkv_i * stride_vh
    for n_blk in range(n_lo, n_hi, BLOCK_N):
        k_loc = n_blk + tl.arange(0, BLOCK_N)
        n_mask = k_loc < n_hi
        k_tile = tl.load(
            k_head_base + k_loc[:, None].to(tl.int64) * stride_kt + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(q_tile.dtype)
        v_tile = tl.load(
            v_head_base + k_loc[:, None].to(tl.int64) * stride_vt + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(q_tile.dtype)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale
        delta = m_offs[:, None] - k_loc[None, :].to(tl.int64)
        valid = q_mask[:, None] & n_mask[None, :] & (delta >= 0) & (delta < WINDOW)
        scores = tl.where(valid, scores, -float("inf"))
        m_blk = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out_tile = (acc / safe_l[:, None]).to(q_tile.dtype)
    tl.store(
        out_ptr + m_offs[:, None] * stride_ot + hq_i * stride_oh + d_offs[None, :],
        out_tile,
        mask=q_mask[:, None],
    )


@triton.jit
def _swa512_prefill_batched_ring_kernel(
    q_ptr,          # [T, Hq, D]
    k_ptr,          # [T, Hkv, D]
    v_ptr,          # [T, Hkv, D]
    kr_ptr,         # [S, W, Hkv, D]
    vr_ptr,         # [S, W, Hkv, D]
    q_offs_ptr,     # [B] int64
    q_lens_ptr,     # [B] int64
    sp_ptr,         # [B] int64
    slots_ptr,      # [B] int64
    out_ptr,        # [T, Hq, D]
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    stride_ot, stride_oh,
    scale_log2,
    WINDOW: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    POW2_WIN: tl.constexpr,
):
    """Single-launch batched SWA-512 causal prefill across ALL B rows (exp2 + unmasked interior loop)."""
    pid_m = tl.program_id(0).to(tl.int64)
    hq_i = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    ql = tl.load(q_lens_ptr + b).to(tl.int64)
    q_m0 = pid_m * BLOCK_M
    if q_m0 >= ql:
        return

    tok_off = tl.load(q_offs_ptr + b).to(tl.int64)
    start_pos = tl.load(sp_ptr + b).to(tl.int64)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    hkv_i = hq_i // GQA

    m_offs = q_m0 + tl.arange(0, BLOCK_M)
    q_mask = m_offs < ql
    q_pos = start_pos + m_offs
    d_offs = tl.arange(0, HEAD_DIM)

    q_base = q_ptr + tok_off * stride_qt
    k_base = k_ptr + tok_off * stride_kt
    v_base = v_ptr + tok_off * stride_vt
    o_base = out_ptr + tok_off * stride_ot

    q_tile = tl.load(
        q_base + m_offs[:, None] * stride_qt + hq_i * stride_qh + d_offs[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if slot > 0 and start_pos > 0:
        h_lo = tl.maximum(start_pos + q_m0 - (WINDOW - 1), 0)
        h_len = (start_pos - h_lo).to(tl.int32)
        if h_len > 0:
            kr_base = kr_ptr + slot * stride_krs + hkv_i * stride_krh
            vr_base = vr_ptr + slot * stride_vrs + hkv_i * stride_vrh
            for h_blk in range(0, h_len, BLOCK_N):
                n_offs = h_blk + tl.arange(0, BLOCK_N)
                n_mask = n_offs < h_len
                k_pos = h_lo + n_offs.to(tl.int64)
                ring_idx = (k_pos & (WINDOW - 1)).to(tl.int64) if POW2_WIN else (k_pos % WINDOW).to(tl.int64)
                k_tile = tl.load(
                    kr_base + ring_idx[:, None] * stride_krw + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(q_tile.dtype)
                v_tile = tl.load(
                    vr_base + ring_idx[:, None] * stride_vrw + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(q_tile.dtype)
                scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
                delta = q_pos[:, None] - k_pos[None, :]
                valid = q_mask[:, None] & n_mask[None, :] & (delta >= 0) & (delta < WINDOW)
                scores = tl.where(valid, scores, -float("inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=1))
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_safe))
                p = tl.where(valid, tl.exp2(scores - m_safe[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
                m_i = m_new

    n_lo = tl.maximum(q_m0 - (WINDOW - 1), 0).to(tl.int32)
    n_hi = tl.minimum(q_m0 + BLOCK_M, ql).to(tl.int32)
    # Split [n_lo, n_hi) into:
    #   [n_lo, int_lo): left window-cutoff boundary (masked)
    #   [int_lo, int_hi): unmasked interior (0 <= q - k < WINDOW guaranteed for all q, k!)
    #   [int_hi, n_hi): right causal diagonal (masked)
    raw_int_lo = ((q_m0 + BLOCK_M - WINDOW + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    int_lo = tl.minimum(tl.maximum(n_lo, raw_int_lo.to(tl.int32)), n_hi)
    int_hi = tl.maximum(int_lo, tl.minimum(((q_m0 // BLOCK_N) * BLOCK_N).to(tl.int32), n_hi))

    k_head_base = k_base + hkv_i * stride_kh
    v_head_base = v_base + hkv_i * stride_vh

    for n_blk in range(n_lo, int_lo, BLOCK_N):
        k_loc = n_blk + tl.arange(0, BLOCK_N)
        n_mask = k_loc < int_lo
        k_tile = tl.load(
            k_head_base + k_loc[:, None].to(tl.int64) * stride_kt + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(q_tile.dtype)
        v_tile = tl.load(
            v_head_base + k_loc[:, None].to(tl.int64) * stride_vt + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(q_tile.dtype)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
        delta = m_offs[:, None] - k_loc[None, :].to(tl.int64)
        valid = q_mask[:, None] & n_mask[None, :] & (delta >= 0) & (delta < WINDOW)
        scores = tl.where(valid, scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_safe))
        p = tl.where(valid, tl.exp2(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
        m_i = m_new

    for n_blk in range(int_lo, int_hi, BLOCK_N):
        k_loc = n_blk + tl.arange(0, BLOCK_N)
        k_tile = tl.load(
            k_head_base + k_loc[:, None].to(tl.int64) * stride_kt + d_offs[None, :],
        ).to(q_tile.dtype)
        v_tile = tl.load(
            v_head_base + k_loc[:, None].to(tl.int64) * stride_vt + d_offs[None, :],
        ).to(q_tile.dtype)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_new))
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
        m_i = m_new

    for n_blk in range(int_hi, n_hi, BLOCK_N):
        k_loc = n_blk + tl.arange(0, BLOCK_N)
        n_mask = k_loc < n_hi
        k_tile = tl.load(
            k_head_base + k_loc[:, None].to(tl.int64) * stride_kt + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(q_tile.dtype)
        v_tile = tl.load(
            v_head_base + k_loc[:, None].to(tl.int64) * stride_vt + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(q_tile.dtype)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
        delta = m_offs[:, None] - k_loc[None, :].to(tl.int64)
        valid = q_mask[:, None] & n_mask[None, :] & (delta >= 0) & (delta < WINDOW)
        scores = tl.where(valid, scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_safe))
        p = tl.where(valid, tl.exp2(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None])
        m_i = m_new

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    out_tile = (acc / safe_l[:, None]).to(q_tile.dtype)
    tl.store(
        o_base + m_offs[:, None] * stride_ot + hq_i * stride_oh + d_offs[None, :],
        out_tile,
        mask=q_mask[:, None],
    )


@triton.jit
def _swa512_prefill_write_ring_kernel(
    k_ptr,          # [T, Hkv, D]
    v_ptr,          # [T, Hkv, D]
    kr_ptr,         # [S, W, Hkv, D]
    vr_ptr,         # [S, W, Hkv, D]
    q_offs_ptr,     # [B] int64
    q_lens_ptr,     # [B] int64
    sp_ptr,         # [B] int64
    slots_ptr,      # [B] int64
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_krs, stride_krw, stride_krh,
    stride_vrs, stride_vrw, stride_vrh,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Single-launch batched SWA-512 ring write for ALL B prefill rows (replaces B x arange + 2*index_copy_)."""
    b = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1).to(tl.int64)
    hkv_i = tl.program_id(2).to(tl.int64)

    slot = tl.load(slots_ptr + b).to(tl.int64)
    ql = tl.load(q_lens_ptr + b).to(tl.int64)
    keep = tl.minimum(ql, WINDOW)
    if slot <= 0 or i >= keep:
        return

    tok_off = tl.load(q_offs_ptr + b).to(tl.int64)
    start_pos = tl.load(sp_ptr + b).to(tl.int64)
    src_shift = ql - keep
    src_idx = tok_off + src_shift + i
    w_idx = (start_pos + src_shift + i) % WINDOW
    d_offs = tl.arange(0, HEAD_DIM)

    kv = tl.load(k_ptr + src_idx * stride_kt + hkv_i * stride_kh + d_offs)
    vv = tl.load(v_ptr + src_idx * stride_vt + hkv_i * stride_vh + d_offs)
    tl.store(kr_ptr + slot * stride_krs + w_idx * stride_krw + hkv_i * stride_krh + d_offs, kv)
    tl.store(vr_ptr + slot * stride_vrs + w_idx * stride_vrw + hkv_i * stride_vrh + d_offs, vv)


def swa_ring_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    slot_ids: torch.Tensor,
    q_lens: list[int],
    start_positions: list[int],
    window: int,
    scale: float | None = None,
    *,
    pos_ids: torch.Tensor | None = None,
    decode: bool = False,
    slot_ids_list: Sequence[int] | None = None,
    q_offs: torch.Tensor | None = None,
    q_lens_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Production GPU SWA-512 ring-buffer attention: batched CUDA-Graph Triton decode + batched Triton prefill."""
    d = q.shape[2]
    inv_sqrt_d = (d ** -0.5) if scale is None else float(scale)

    # Fast batched, zero-host-sync, CUDA-Graph-capturable decode kernel (1 token per row)
    if decode and pos_ids is not None and q.shape[0] == slot_ids.shape[0] and (d & (d - 1)) == 0 and d >= 16:
        b, hq, _ = q.shape
        hkv = k.shape[1]
        gqa = hq // hkv
        gqa_pad = max(16, triton.next_power_of_2(gqa))
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        out = torch.empty_like(q_c)
        if b == 0:
            return out
        block_n = 64 if window >= 64 else max(16, triton.next_power_of_2(window))
        _swa512_decode_ring_kernel[(b, hkv)](
            q_c, k_c, v_c, k_ring, v_ring, slot_ids, pos_ids, out,
            q_c.stride(0), q_c.stride(1),
            k_c.stride(0), k_c.stride(1),
            v_c.stride(0), v_c.stride(1),
            k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
            v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
            out.stride(0), out.stride(1),
            inv_sqrt_d,
            WINDOW=window,
            GQA=gqa,
            GQA_PAD=gqa_pad,
            HEAD_DIM=d,
            BLOCK_N=block_n,
        )
        return out

    out = torch.empty_like(q)
    device = q.device
    hq = q.shape[1]
    hkv = k.shape[1]
    gqa = hq // hkv
    use_triton_prefill = (d & (d - 1)) == 0 and d >= 16 and q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1
    b_rows = len(q_lens)
    if use_triton_prefill and b_rows > 0:
        max_ql = max(q_lens)
        if max_ql == 0:
            return out
        if q_offs is None or q_lens_dev is None or pos_ids is None:
            offs_l: list[int] = []
            acc_o = 0
            for ql in q_lens:
                offs_l.append(acc_o)
                acc_o += ql
            q_offs = torch.tensor(offs_l, dtype=torch.int64, device=device)
            q_lens_dev = torch.tensor(q_lens, dtype=torch.int64, device=device)
            sp_dev = torch.tensor(start_positions, dtype=torch.int64, device=device)
        else:
            sp_dev = pos_ids
        block_m = 64 if max_ql >= 32 else 16
        block_n = 64 if window >= 64 else max(16, triton.next_power_of_2(window))
        pow2_win = (window > 0) and ((window & (window - 1)) == 0)
        _swa512_prefill_batched_ring_kernel[(triton.cdiv(max_ql, block_m), hq, b_rows)](
            q, k, v, k_ring, v_ring, q_offs, q_lens_dev, sp_dev, slot_ids, out,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            v.stride(0), v.stride(1),
            k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
            v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
            out.stride(0), out.stride(1),
            inv_sqrt_d * 1.4426950408889634,
            WINDOW=window,
            GQA=gqa,
            HEAD_DIM=d,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            POW2_WIN=pow2_win,
            num_warps=4,
            num_stages=3,
        )
        max_keep = min(max_ql, window)
        if max_keep > 0:
            _swa512_prefill_write_ring_kernel[(b_rows, max_keep, hkv)](
                k, v, k_ring, v_ring, q_offs, q_lens_dev, sp_dev, slot_ids,
                k.stride(0), k.stride(1),
                v.stride(0), v.stride(1),
                k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
                v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
                WINDOW=window,
                HEAD_DIM=d,
                num_warps=4,
            )
        return out

    slots_list = slot_ids_list if slot_ids_list else slot_ids.tolist()

    off = 0
    for row_i, (ql, sp) in enumerate(zip(q_lens, start_positions, strict=True)):
        if ql <= 0:
            continue
        slot = int(slots_list[row_i])
        q_row = q[off : off + ql]
        k_new = k[off : off + ql]
        v_new = v[off : off + ql]

        if use_triton_prefill:
            block_m = 64 if ql >= 32 else 16
            block_n = 64 if window >= 64 else max(16, triton.next_power_of_2(window))
            out_row = out[off : off + ql]
            _swa512_prefill_ring_kernel[(triton.cdiv(ql, block_m), hq)](
                q_row, k_new, v_new, k_ring, v_ring, out_row,
                q_row.stride(0), q_row.stride(1),
                k_new.stride(0), k_new.stride(1),
                v_new.stride(0), v_new.stride(1),
                k_ring.stride(0), k_ring.stride(1), k_ring.stride(2),
                v_ring.stride(0), v_ring.stride(1), v_ring.stride(2),
                out_row.stride(0), out_row.stride(1),
                ql, sp, slot, inv_sqrt_d,
                WINDOW=window,
                GQA=gqa,
                HEAD_DIM=d,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=4,
                num_stages=2,
            )
        else:
            hist_start = max(0, sp - (window - 1))
            hist_len = sp - hist_start
            if hist_len > 0 and slot > 0:
                hist_pos = torch.arange(hist_start, sp, dtype=torch.int64, device=device) % window
                k_all = torch.cat((k_ring[slot].index_select(0, hist_pos).to(q.dtype), k_new), dim=0)
                v_all = torch.cat((v_ring[slot].index_select(0, hist_pos).to(q.dtype), v_new), dim=0)
            else:
                k_all, v_all, hist_len = k_new, v_new, 0

            qt = q_row.transpose(0, 1).unsqueeze(0)  # [1, Hq, ql, D]
            kt = k_all.transpose(0, 1).unsqueeze(0)  # [1, Hkv, kl, D]
            vt = v_all.transpose(0, 1).unsqueeze(0)
            if ql == 1:
                ao = F.scaled_dot_product_attention(qt, kt, vt, scale=inv_sqrt_d, enable_gqa=True)
            else:
                q_pos = torch.arange(sp, sp + ql, device=device).unsqueeze(1)
                k_pos = torch.arange(sp - hist_len, sp + ql, device=device).unsqueeze(0)
                delta = q_pos - k_pos
                valid = (delta >= 0) & (delta < window)
                am = torch.zeros((1, 1, ql, k_all.shape[0]), dtype=q.dtype, device=device)
                am.masked_fill_(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))
                ao = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=am, scale=inv_sqrt_d, enable_gqa=True)
            out[off : off + ql] = ao.squeeze(0).transpose(0, 1)

        if slot > 0:
            keep = min(ql, window)
            src_start = ql - keep
            write_pos = torch.arange(sp + src_start, sp + ql, dtype=torch.int64, device=device) % window
            k_ring[slot].index_copy_(0, write_pos, k_new[src_start:].to(k_ring.dtype))
            v_ring[slot].index_copy_(0, write_pos, v_new[src_start:].to(v_ring.dtype))
        off += ql
    return out


@triton.jit
def _dequant_mxfp4_bf16_kernel(
    w_ptr,      # [N, K//2] uint8
    s_ptr,      # [N, K//32] uint8 (UE8M0)
    out_ptr,    # [N, K] bfloat16
    stride_wn,
    stride_sn,
    stride_on,
    n_rows,
    k_blocks: tl.constexpr,  # K // 32
):
    """Vectorized MXFP4 (E2M1 nibble + UE8M0 block-32) -> BF16 dequantizer (1 block = 32 vals per program)."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    if row >= n_rows:
        return

    # UE8M0 scale byte -> float32 power-of-two via IEEE-754 exponent bits (exp << 23)
    s_u8 = tl.load(s_ptr + row * stride_sn + blk).to(tl.int32)
    scale = (s_u8 << 23).to(tl.float32, bitcast=True)

    # Load 16 packed bytes = 32 FP4 E2M1 values
    bi = tl.arange(0, 16)
    packed = tl.load(w_ptr + row * stride_wn + blk * 16 + bi).to(tl.int32)
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF

    # Exact E2M1 decoding: bit3=sign, bit2:1=exp, bit0=man (inlined for Triton AST)
    s_lo = tl.where((lo & 8) != 0, -1.0, 1.0)
    m_lo = lo & 7
    e_lo = m_lo >> 1
    f_lo = (m_lo & 1).to(tl.float32)
    val_lo = s_lo * tl.where(e_lo == 0, f_lo * 0.5, (1.0 + f_lo * 0.5) * tl.exp2((e_lo - 1).to(tl.float32)))

    s_hi = tl.where((hi & 8) != 0, -1.0, 1.0)
    m_hi = hi & 7
    e_hi = m_hi >> 1
    f_hi = (m_hi & 1).to(tl.float32)
    val_hi = s_hi * tl.where(e_hi == 0, f_hi * 0.5, (1.0 + f_hi * 0.5) * tl.exp2((e_hi - 1).to(tl.float32)))

    v_lo = (val_lo * scale).to(tl.bfloat16)
    v_hi = (val_hi * scale).to(tl.bfloat16)
    base = out_ptr + row * stride_on + blk * 32
    tl.store(base + bi * 2, v_lo)
    tl.store(base + bi * 2 + 1, v_hi)


@triton.jit
def _expert_rmsnorm_weighted_add_kernel(
    y_ptr,      # [M, H] bfloat16
    w_ptr,      # [H] float32 (this expert's output_norm.scale)
    tok_ptr,    # [M] int64 token indices
    tw_ptr,     # [M] float32 routing weights
    out_ptr,    # [T, H] float32 accumulator (atomic/non-overlapping per expert)
    stride_ym,
    stride_ot,
    h_dim: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    tok = tl.load(tok_ptr + m)
    rw = tl.load(tw_ptr + m).to(tl.float32)
    y_row = y_ptr + m * stride_ym
    o_row = out_ptr + tok * stride_ot

    sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, h_dim, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < h_dim
        yv = tl.load(y_row + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += yv * yv
    rrms = tl.rsqrt(tl.sum(sum_sq, axis=0) / h_dim + eps) * rw

    for off in range(0, h_dim, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < h_dim
        yv = tl.load(y_row + cols, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        prev = tl.load(o_row + cols, mask=mask, other=0.0)
        tl.store(o_row + cols, prev + yv * rrms * wv, mask=mask)


def dequant_mxfp4_triton(weight_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Fast GPU Triton MXFP4 ``[N, K//2]`` + ``[N, K//32]`` -> BF16 ``[N, K]``."""
    n_rows, half_k = weight_u8.shape
    k = half_k * 2
    out = torch.empty((n_rows, k), dtype=torch.bfloat16, device=weight_u8.device)
    _dequant_mxfp4_bf16_kernel[(n_rows, k // 32)](
        weight_u8, scale_u8, out,
        weight_u8.stride(0), scale_u8.stride(0), out.stride(0),
        n_rows, k_blocks=k // 32,
    )
    return out


def moe_mxfp4_local(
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
    runtime: mxfp4_moe.MoERuntime | None = None,
    x_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM103 FlashInfer TRT-LLM Gen / MXFP8xMXFP4 Grouped GEMM MoE (falls back to Triton dequant on non-SM100)."""
    t, h = x.shape
    local_e = up_proj.shape[0]
    inter = up_proj.shape[1]
    if (
        t > 0
        and local_e > 0
        and h % 128 == 0
        and inter % 128 == 0
        and os.environ.get("RSINFER_ERGO_MOE_FALLBACK", "0") != "1"
        and mxfp4_moe.available(x.device)
    ):
        return mxfp4_moe.moe_mxfp4_sm103(
            x,
            topk_idx,
            topk_weights,
            up_proj,
            up_proj_scale,
            down_proj,
            down_proj_scale,
            expert_output_norm,
            expert_offset=expert_offset,
            num_experts=num_experts,
            eps=eps,
            runtime=runtime,
            x_quant=x_quant,
            out=out,
        )

    out_f32 = torch.zeros((t, h), dtype=torch.float32, device=x.device)
    if t == 0 or local_e == 0:
        return out_f32
    x_bf16 = x.to(torch.bfloat16)
    e_end = expert_offset + local_e
    local_mask = (topk_idx >= expert_offset) & (topk_idx < e_end)
    if not bool(local_mask.any().item()):
        return out_f32

    # Sort local (token, expert) assignments once on GPU to avoid scanning topk_idx per expert
    tok_all, k_all = torch.where(local_mask)
    le_all = topk_idx[tok_all, k_all] - expert_offset
    tw_all = topk_weights[tok_all, k_all].float()
    order = torch.argsort(le_all)
    le_sorted = le_all.index_select(0, order)
    tok_sorted = tok_all.index_select(0, order).contiguous()
    tw_sorted = tw_all.index_select(0, order).contiguous()

    uniq_le, counts = torch.unique_consecutive(le_sorted, return_counts=True)
    block_n = min(triton.next_power_of_2(h), 4096)
    off = 0
    for le_i, cnt_i in zip(uniq_le.tolist(), counts.tolist(), strict=True):
        tok_e = tok_sorted[off : off + cnt_i]
        tw_e = tw_sorted[off : off + cnt_i]
        off += cnt_i

        x_sel = x_bf16.index_select(0, tok_e)
        w_up = dequant_mxfp4_triton(up_proj[le_i], up_proj_scale[le_i])
        mid = F.relu(F.linear(x_sel, w_up))
        mid = mid * mid
        w_down = dequant_mxfp4_triton(down_proj[le_i], down_proj_scale[le_i])
        y = F.linear(mid, w_down).contiguous()

        # Since each token routes to at most 1 slot per expert, tok_e has unique token IDs!
        _expert_rmsnorm_weighted_add_kernel[(cnt_i,)](
            y, expert_output_norm[le_i].contiguous(), tok_e, tw_e, out_f32,
            y.stride(0), out_f32.stride(0),
            h_dim=h, eps=eps, BLOCK_N=block_n,
        )
    if out is not None:
        out.copy_(out_f32)
        return out
    return out_f32


def residual_add_norm_mxfp8(
    residual_f32: torch.Tensor,
    branch: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual_scale: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float = 1e-12,
    *,
    alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
    mega_dest: tuple[torch.Tensor, torch.Tensor, int, int] | None = None,
    inplace_res: bool = False,
    norms_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass post-attn RMSNorm + ErgoResidual + pre-FFN RMSNorm + block-32 UE8M0 MXFP8 quant."""
    from kernels.ergo_gpu import sm103_fused

    if alpha_beta is None:
        alpha, beta = formats.ergo_residual_alpha_beta(residual_scale)
    else:
        alpha, beta = alpha_beta
    h = residual_f32.shape[-1]
    if (
        residual_f32.is_cuda
        and h <= 8192
        and h % 32 == 0
        and os.environ.get("RSINFER_DISABLE_FUSED_MXFP8_SANDWICH", "0") != "1"
    ):
        return sm103_fused.residual_add_norm_mxfp8(
            residual_f32, branch, post_norm_weight, alpha, beta, next_norm_weight,
            eps=eps, mega_dest=mega_dest, inplace_res=inplace_res, norms_rt=norms_rt,
        )
    new_res, x_next = residual_add_norm(
        residual_f32, branch, post_norm_weight, residual_scale, next_norm_weight, eps,
        alpha_beta=(alpha, beta), inplace_res=inplace_res, norms_rt=norms_rt,
    )
    return new_res, x_next, None, None


def swa_qkv_verify(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    out_cand_k: torch.Tensor,
    out_cand_v: torch.Tensor,
    d_steps: int,
    hq: int,
    hkv: int,
    hd: int,
    window: int = 512,
    scale: float | None = None,
    eps: float = 1e-12,
    *,
    scratch: Any = None,
) -> torch.Tensor:
    """SM103 Blackwell fused QKV -> QK-norm + RoPE + candidate KV write + SWA-512 verify."""
    from kernels.ergo_gpu import sm103_swa_verify

    inv_sqrt_d = (hd ** -0.5) if scale is None else float(scale)
    if (
        os.environ.get("RSINFER_DISABLE_SM103_SWA_VERIFY", "0") != "1"
        and sm103_swa_verify.can_use_sm103_swa_verify(qkv, k_ring, d_steps, hq, hkv, hd, window, inv_sqrt_d, eps)
    ):
        return sm103_swa_verify.swa_qkv_verify_sm103(
            qkv, q_norm_weight, k_norm_weight, cos_table, sin_table,
            k_ring, v_ring, slot_ids, pos_ids, out_cand_k, out_cand_v, d_steps,
            scratch=scratch,
        )
    # Clean Triton fallback on non-SM100 or custom shapes
    b = int(slot_ids.shape[0])
    q_dim, kv_dim = hq * hd, hkv * hd
    qf, kf, vf = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q = qf.view(b * d_steps, hq, hd)
    k = kf.view(b * d_steps, hkv, hd)
    v = vf.contiguous().view(b, d_steps, hkv, hd)
    steps_off = torch.arange(d_steps, dtype=torch.int64, device=qkv.device)
    flat_pos = (pos_ids.unsqueeze(1) + steps_off.unsqueeze(0)).reshape(-1).clamp(0, cos_table.shape[0] - 1)
    cs = (cos_table.index_select(0, flat_pos), sin_table.index_select(0, flat_pos))
    q_rot, k_rot = qk_norm_rope(q, k, q_norm_weight, k_norm_weight, flat_pos, eps=eps, apply_rope=True, cos_sin=cs)
    q4 = q_rot.view(b, d_steps, hq, hd)
    k4 = k_rot.view(b, d_steps, hkv, hd)
    out_cand_k[:b].copy_(k4.to(out_cand_k.dtype))
    out_cand_v[:b].copy_(v.to(out_cand_v.dtype))
    out4 = swa_ring_verify(q4, k4, v, k_ring, v_ring, slot_ids, pos_ids, window, inv_sqrt_d)
    return out4.reshape(b * d_steps, q_dim)


def global_nope_verify(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    pos_ids: torch.Tensor,
    d_steps: int,
    hq: int,
    hkv: int,
    hd: int,
    scale: float | None = None,
    eps: float = 1e-12,
    *,
    page_size: int = 1,
    scratch: Any = None,
    pack_pages: bool = True,
) -> torch.Tensor:
    """Fused QK-norm + paged KV scatter + SM-saturating Split-K causal Global NoPE verify."""
    from kernels.ergo_gpu import sm103_global_verify

    inv_sqrt_d = (hd ** -0.5) if scale is None else float(scale)
    if (
        os.environ.get("RSINFER_DISABLE_SM103_GLOBAL_VERIFY", "0") != "1"
        and sm103_global_verify.can_use_global_nope_verify(qkv, k_pool, d_steps, hq, hkv, hd)
    ):
        return sm103_global_verify.global_nope_verify_sm103(
            qkv, q_norm_weight, k_norm_weight, k_pool, v_pool, req_to_token, rows1, pos_ids,
            d_steps, scale=inv_sqrt_d, eps=eps, page_size=page_size, scratch=scratch, pack_pages=pack_pages,
        )
    # Self-contained PyTorch fallback for custom head counts/dtypes (zero cross-unit imports)
    b = int(rows1.shape[0])
    q_dim, kv_dim = hq * hd, hkv * hd
    qf, kf, vf = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q = qf.view(b * d_steps, hq, hd)
    k = kf.view(b * d_steps, hkv, hd)
    v = vf.contiguous().view(b, d_steps, hkv, hd)
    dummy_pos = torch.zeros((b * d_steps,), dtype=torch.int64, device=qkv.device)
    q_n, k_n = qk_norm_rope(q, k, q_norm_weight, k_norm_weight, dummy_pos, eps=eps, apply_rope=False)
    q4 = q_n.view(b, d_steps, hq, hd)
    k4 = k_n.view(b, d_steps, hkv, hd)
    kp = k_pool.view(-1, hkv, hd)
    vp = v_pool.view(-1, hkv, hd)
    out = torch.empty((b, d_steps, hq, hd), dtype=qkv.dtype, device=qkv.device)
    gqa = hq // hkv
    for bi in range(b):
        r1 = int(rows1[bi].item())
        sp = int(pos_ids[bi].item())
        if r1 <= 0:
            out[bi].zero_()
            continue
        for s in range(d_steps):
            slot = int(req_to_token[r1, sp + s].item())
            kp[slot].copy_(k4[bi, s].to(kp.dtype))
            vp[slot].copy_(v[bi, s].to(vp.dtype))
        slots_all = req_to_token[r1, : sp + d_steps].to(torch.int64)
        k_all = kp.index_select(0, slots_all).float()
        v_all = vp.index_select(0, slots_all).float()
        if gqa > 1:
            k_all = k_all.repeat_interleave(gqa, dim=1)
            v_all = v_all.repeat_interleave(gqa, dim=1)
        qi = q4[bi].float().transpose(0, 1)
        scores = torch.matmul(qi, k_all.transpose(0, 1).transpose(-1, -2)) * inv_sqrt_d
        k_pos = torch.arange(sp + d_steps, device=qkv.device)[None, :]
        q_pos = (sp + torch.arange(d_steps, device=qkv.device))[:, None]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), v_all.transpose(0, 1))
        out[bi].copy_(attn.transpose(0, 1).to(out.dtype))
    return out.reshape(b * d_steps, q_dim)


def swa_qkv_prefill(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    slot_ids: torch.Tensor,
    q_offs: torch.Tensor,
    q_lens: torch.Tensor,
    start_positions: torch.Tensor,
    max_ql: int,
    hq: int,
    hkv: int,
    hd: int,
    window: int = 512,
    scale: float | None = None,
    eps: float = 1e-12,
    *,
    scratch: Any = None,
    force_ragged: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Blackwell SM103 FA4 CuTe fused QK-norm + Interleaved RoPE + SWA-512 prefill + ring writeback."""
    from kernels.ergo_gpu import sm103_swa_prefill

    if scratch is None or not sm103_swa_prefill.can_use_swa_qkv_prefill(
        qkv, k_ring, hq, hkv, hd, window, scratch=scratch
    ):
        return None
    inv_sqrt_d = (hd ** -0.5) if scale is None else float(scale)
    return sm103_swa_prefill.swa_qkv_prefill_sm103(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos,
        sin,
        k_ring,
        v_ring,
        slot_ids,
        q_offs,
        q_lens,
        start_positions,
        max_ql,
        window,
        inv_sqrt_d,
        eps,
        scratch=scratch,
        force_ragged=force_ragged,
        out=out,
    )


def global_prefill_trtllm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    out_cache_loc: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_len_cpu: torch.Tensor,
    page_size: int,
    hq: int,
    hkv: int,
    hd: int,
    scale: float,
    step_id: int,
    *,
    runtime: Any = None,
) -> torch.Tensor | None:
    """Blackwell SM100/SM103 FlashInfer ``trtllm-gen`` paged prefill over native ``page_size=16`` pages."""
    from kernels.ergo_gpu import sm103_global_verify

    return sm103_global_verify.global_prefill_trtllm_sm103(
        q, k, v, k_pool, v_pool, out_cache_loc,
        qo_indptr_cpu, kv_indptr_cpu, kv_page_indices, kv_last_page_len_cpu,
        page_size, hq, hkv, hd, scale, step_id, runtime=runtime,
    )


def swa_ring_commit_all(
    k_rings: list[torch.Tensor],
    v_rings: list[torch.Tensor],
    verify_ks: list[torch.Tensor],
    verify_vs: list[torch.Tensor],
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    commit_steps: torch.Tensor,
    window: int,
    *,
    ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    track_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """1-launch batched Triton commit (+ optional zero-host-sync GPU track snapshot) across all SWA-512 layers."""
    from kernels.ergo_gpu import sm103_fused

    n_layers = len(k_rings)
    if n_layers == 0 or commit_steps.shape[0] == 0:
        return
    kr0 = k_rings[0]
    vk0 = verify_ks[0]
    if (
        kr0.is_cuda
        and kr0.dtype == torch.bfloat16
        and kr0.shape[2] == 1
        and kr0.stride(-1) == 1
        and vk0.dtype == torch.bfloat16
        and vk0.stride(-1) == 1
    ):
        if ptrs is None:
            dev = kr0.device
            kr_ptrs = torch.tensor([t.data_ptr() for t in k_rings], dtype=torch.int64, device=dev)
            vr_ptrs = torch.tensor([t.data_ptr() for t in v_rings], dtype=torch.int64, device=dev)
            vk_ptrs = torch.tensor([t.data_ptr() for t in verify_ks], dtype=torch.int64, device=dev)
            vv_ptrs = torch.tensor([t.data_ptr() for t in verify_vs], dtype=torch.int64, device=dev)
        else:
            kr_ptrs, vr_ptrs, vk_ptrs, vv_ptrs = ptrs
        if track_info is not None:
            t_lanes, t_srcs, t_dsts, t_steps = track_info
            sm103_fused.swa_ring_track_snapshot_all(
                kr_ptrs, vr_ptrs, vk_ptrs, vv_ptrs,
                t_lanes, t_srcs, t_dsts, pos_ids, t_steps,
                num_layers=n_layers,
                stride_krs=int(kr0.stride(0)),
                stride_krw=int(kr0.stride(1)),
                stride_vkb=int(vk0.stride(0)),
                stride_vks=int(vk0.stride(1)),
                window=window,
                head_dim=int(kr0.shape[3]),
            )
        sm103_fused.swa_ring_commit_all(
            kr_ptrs, vr_ptrs, vk_ptrs, vv_ptrs,
            slot_ids, pos_ids, commit_steps,
            num_layers=n_layers,
            d_steps=int(vk0.shape[1]),
            stride_krs=int(kr0.stride(0)),
            stride_krw=int(kr0.stride(1)),
            stride_vkb=int(vk0.stride(0)),
            stride_vks=int(vk0.stride(1)),
            window=window,
            head_dim=int(kr0.shape[3]),
        )
        return
    for kr, vr, vk, vv in zip(k_rings, v_rings, verify_ks, verify_vs, strict=True):
        swa_ring_commit(kr, vr, vk, vv, slot_ids, pos_ids, commit_steps, window)


def dspark_markov_step(
    base_logits: torch.Tensor,
    prev_emb: torch.Tensor | None,
    w2_shard: torch.Tensor,
    lm_head_offset: int,
    *,
    scratch: Any = None,
    prev_tok: torch.Tensor | None = None,
    w1: torch.Tensor | None = None,
    return_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass Triton DSpark VanillaMarkov bias dot + add + local vocab argmax."""
    from kernels.ergo_gpu import sm103_fused

    emb_dtype = w1.dtype if (prev_emb is None and w1 is not None) else (prev_emb.dtype if prev_emb is not None else torch.bfloat16)
    if (
        base_logits.is_cuda
        and base_logits.dtype == torch.bfloat16
        and emb_dtype == torch.bfloat16
        and w2_shard.dtype == torch.bfloat16
        and w2_shard.shape[1] % 32 == 0
        and os.environ.get("RSINFER_DISABLE_FUSED_MARKOV", "0") != "1"
    ):
        return sm103_fused.dspark_markov_local_max(
            base_logits,
            prev_emb,
            w2_shard,
            lm_head_offset,
            scratch=scratch,
            prev_tok=prev_tok,
            w1=w1,
            return_partials=return_partials,
        )
    if prev_emb is None:
        assert prev_tok is not None and w1 is not None
        prev_emb = F.embedding(prev_tok, w1)
    bias = F.linear(prev_emb, w2_shard)
    vals, idx = (base_logits + bias).max(dim=-1)
    return vals.float(), (idx + int(lm_head_offset)).to(torch.int32)


def moe_route(
    x: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int = 8,
    routed_scaling_factor: float = 2.0 * math.sqrt(2.0),
    *,
    out_idx: torch.Tensor | None = None,
    out_w: torch.Tensor | None = None,
    pad_rows: int | None = None,
    norms_rt: Any = None,
    router_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU fused BF16->FP32 Tensor Core router GEMM + deterministic sigmoid/bias Top-K routing."""
    from kernels.ergo_gpu import sm103_fused

    t = int(x.shape[0])
    h = int(x.shape[1])
    e = int(gate_kernel.shape[1])
    total_rows = int(pad_rows) if pad_rows is not None else t
    if t == 0:
        oi = out_idx if out_idx is not None else torch.empty((total_rows, top_k), dtype=torch.int64, device=x.device)
        ow = out_w if out_w is not None else torch.empty((total_rows, top_k), dtype=torch.float32, device=x.device)
        if total_rows > 0:
            oi.fill_(-1)
            ow.zero_()
        return oi, ow
    if (
        router_rt is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and h == 8192
        and e == 256
        and top_k == 8
        and os.environ.get("RSINFER_DISABLE_FUSED_MOE_ROUTE", "0") != "1"
    ):
        oi = out_idx if out_idx is not None else torch.empty((total_rows, 8), dtype=torch.int64, device=x.device)
        ow = out_w if out_w is not None else torch.empty((total_rows, 8), dtype=torch.float32, device=x.device)
        if total_rows == 0 or router_rt.run(x, gate_kernel, router_bias, oi, ow, float(routed_scaling_factor)):
            return oi, ow
    if (
        norms_rt is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and e == 256
        and top_k == 8
        and os.environ.get("RSINFER_DISABLE_FUSED_MOE_ROUTE", "0") != "1"
    ):
        cuda_mod = norms_rt.get(x.device)
        if cuda_mod is not None and hasattr(cuda_mod, "launch_moe_route_e256_k8"):
            oi = out_idx if out_idx is not None else torch.empty((total_rows, 8), dtype=torch.int64, device=x.device)
            ow = out_w if out_w is not None else torch.empty((total_rows, 8), dtype=torch.float32, device=x.device)
            if total_rows > 0:
                xc = x if x.is_contiguous() else x.contiguous()
                gc = gate_kernel if gate_kernel.is_contiguous() else gate_kernel.contiguous()
                bc = router_bias if router_bias.is_contiguous() else router_bias.contiguous()
                lbuf = norms_rt.route_logits_scratch(x.device, max(t, 1), 256)
                cuda_mod.launch_moe_route_e256_k8(
                    xc, gc, bc, lbuf, oi, ow, total_rows, float(routed_scaling_factor)
                )
            return oi, ow
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and h % 64 == 0
        and 0 < e <= 1024
        and 0 < top_k <= e
        and os.environ.get("RSINFER_DISABLE_FUSED_MOE_ROUTE", "0") != "1"
    ):
        return sm103_fused.moe_route_triton(
            x, gate_kernel, router_bias, top_k, routed_scaling_factor,
            out_idx=out_idx, out_w=out_w, pad_rows=pad_rows,
        )
    logits = torch.matmul(x.float(), gate_kernel.float())
    scores = torch.sigmoid(logits)
    biased = scores + router_bias.float().unsqueeze(0)
    _, topk_idx = torch.topk(biased, k=top_k, dim=-1, sorted=True)
    topk_w = scores.gather(-1, topk_idx)
    topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    topk_w = topk_w * float(routed_scaling_factor)
    if out_idx is not None and out_w is not None:
        t = int(x.shape[0])
        tot = int(pad_rows) if pad_rows is not None else t
        if t > 0:
            out_idx[:t].copy_(topk_idx)
            out_w[:t].copy_(topk_w)
        if tot > t:
            out_idx[t:tot].fill_(-1)
            out_w[t:tot].zero_()
        return out_idx, out_w
    return topk_idx, topk_w


def megamoe_init(
    group: Any,
    device: torch.device,
    *,
    num_experts: int = 256,
    top_k: int = 8,
    hidden: int = 8192,
    inter: int = 4096,
    max_tokens_total: int = 16384,
    runtime: Any = None,
) -> Any:
    """Initialize and return the instance-scoped SM103 Native Ergo MegaMoE runtime (or ``None``)."""
    if runtime is None:
        return None
    ok = runtime.init(
        group,
        device,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_tokens_total=max_tokens_total,
    )
    return runtime if ok else None


def norms_cuda_init(group: Any, device: torch.device, *, runtime: Any = None) -> bool:
    """Initialize cached warp-coalesced CUDA H=8192 residual-norm kernels (rank-0 build + barrier)."""
    if runtime is None:
        return False
    return bool(runtime.init(group, device))


def nvls_init(
    group: Any,
    device: torch.device,
    *,
    hidden: int = 8192,
    max_tokens: int = 16384,
    norms_rt: Any = None,
    runtime: Any = None,
) -> Any:
    """Initialize and return the instance-scoped isolated-GPU NVLS multicast runtime (or ``None``)."""
    if runtime is None or norms_rt is None:
        return None
    ok = runtime.init(norms_rt, group, device, hidden=hidden, max_tokens=max_tokens)
    return runtime if ok else None


def lt_init(
    group: Any,
    device: torch.device,
    *,
    runtime: Any = None,
    swa_scratch: Any = None,
    global_fa4_scratch: Any = None,
    lm_head_argmax_rt: Any = None,
    router_rt: Any = None,
    relu2_rt: Any = None,
    dspark_sm103_scratch: Any = None,
    dspark_swiglu_rt: Any = None,
) -> Any:
    """Initialize and return the instance-scoped SM103 static-workspace cuBLASLt runtime (or ``None``)."""
    for rt in (
        swa_scratch,
        global_fa4_scratch,
        lm_head_argmax_rt,
        relu2_rt,
        dspark_sm103_scratch,
        dspark_swiglu_rt,
    ):
        if rt is not None and hasattr(rt, "warmup"):
            try:
                rt.warmup(device)
            except Exception:
                pass
    if router_rt is not None and hasattr(router_rt, "init"):
        try:
            router_rt.init(group, device)
        except Exception:
            pass
    if runtime is None:
        return None
    ok = runtime.init(group, device)
    return runtime if ok else None


def lm_head_local_argmax(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_offset: int,
    *,
    runtime: Any = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """SM103 fused LM-Head BF16 projection + local first-index argmax (returns ``None`` on fallback)."""
    if runtime is None:
        return None
    return runtime.run(x, weight, vocab_offset)


def global_qkv_prefill(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    out_cache_loc: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_len_cpu: torch.Tensor,
    page_size: int,
    hq: int,
    hkv: int,
    hd: int,
    scale: float,
    eps: float,
    step_id: int,
    *,
    scratch: Any = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """SM103 FA4 CuTe fused QK-Norm + paged KV scatter + causal Global NoPE prefill (returns ``None`` on fallback)."""
    if scratch is None:
        return None
    return scratch.run(
        qkv,
        q_norm_w,
        k_norm_w,
        k_pool,
        v_pool,
        out_cache_loc,
        qo_indptr_cpu,
        kv_indptr_cpu,
        kv_page_indices,
        kv_last_page_len_cpu,
        page_size,
        hq,
        hkv,
        hd,
        scale,
        eps,
        step_id,
        out=out,
    )


def bf16_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    lt_rt: Any = None,
) -> torch.Tensor:
    """SM103 auto-tuned static-workspace cuBLASLt BF16 linear (falls back cleanly to ``torch.mm``/``F.linear``)."""
    if lt_rt is not None:
        return lt_rt.linear_bf16(x, weight, out=out)
    if out is not None and x.ndim == 2 and weight.dtype == x.dtype and out.dtype == x.dtype:
        torch.mm(x, weight.t(), out=out)
        return out
    y = F.linear(x, weight)
    if out is not None:
        out.copy_(y)
        return out
    return y


def fp8_rowwise_mm(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    lt_rt: Any = None,
) -> torch.Tensor:
    """SM103 auto-tuned CUTLASS/cuBLASLt per-row FP8-E4M3 linear -> BF16."""
    if lt_rt is not None:
        return lt_rt.linear_fp8_bf16(x_fp8, w_fp8, scale_x, scale_w, out=out)
    y = torch._scaled_mm(
        x_fp8.contiguous(),
        w_fp8.contiguous().t(),
        scale_x.contiguous().view(-1, 1),
        scale_w.contiguous().view(1, -1),
        out_dtype=torch.bfloat16,
    )
    if out is not None:
        out.copy_(y)
        return out
    return y


def fp8_wo_mm(
    x_bf16: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_w: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_sfd: torch.Tensor | None = None,
    lt_rt: Any = None,
) -> torch.Tensor:
    """Fused PDL per-row E4M3 quant + SM103 CUTLASS FP8 ``wo`` linear -> BF16 (or MXFP8 when ``out_sfd`` is set)."""
    if out_sfd is not None and out is not None and lt_rt is not None:
        if lt_rt.fp8_wo_mxfp8(x_bf16, w_fp8, scale_w, out, out_sfd):
            return out
        raise RuntimeError("SM103 CUTLASS MXFP8 wo epilogue failed")
    if lt_rt is not None:
        return lt_rt.fp8_wo_bf16(x_bf16, w_fp8, scale_w, out=out)
    xf = x_bf16.float()
    sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
    xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return fp8_rowwise_mm(xq, w_fp8, sx, scale_w, out=out)


def fp8_relu2_dense(
    x_bf16: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    w_dn_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    sms: int | None = None,
    scale_x: torch.Tensor | None = None,
    lt_rt: Any = None,
) -> torch.Tensor:
    """Fused PDL SM103 CUTLASS FP8 ReLU^2 Shared Expert FFN -> BF16."""
    if lt_rt is not None:
        return lt_rt.fp8_relu2_dense_bf16(
            x_bf16, w_up_fp8, w_up_scale, w_dn_fp8, w_dn_scale, out=out, sms=sms, scale_x=scale_x
        )
    if scale_x is not None and x_bf16.dtype == torch.float8_e4m3fn:
        xq, sx = x_bf16, scale_x
    else:
        xf = x_bf16.float()
        sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
        xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    h = fp8_rowwise_mm(xq, w_up_fp8, sx, w_up_scale)
    h = F.relu(h)
    h = h * h
    hf = h.float()
    sh = (hf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
    hq = (hf / sh.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return fp8_rowwise_mm(hq, w_dn_fp8, sh, w_dn_scale, out=out)


def fp8_dspark_swiglu(
    x_in: torch.Tensor,
    w_gu_fp8: torch.Tensor,
    w_gu_scale: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    w_dn_scale: torch.Tensor,
    *,
    scale_x: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lt_rt: Any = None,
) -> torch.Tensor:
    """SM103 CUTLASS FP8 DSpark SwiGLU FFN with fused PDL silu_and_mul_quant -> BF16."""
    if lt_rt is not None:
        return lt_rt.fp8_dspark_swiglu_bf16(
            x_in, w_gu_fp8, w_gu_scale, w_dn_fp8, w_dn_scale, scale_x=scale_x, out=out
        )
    if scale_x is not None and x_in.dtype == torch.float8_e4m3fn:
        xq, sx = x_in, scale_x
    else:
        xf = x_in.float()
        sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
        xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    h = fp8_rowwise_mm(xq, w_gu_fp8, sx, w_gu_scale)
    inter = int(h.shape[-1]) // 2
    g_part, u_part = h.split((inter, inter), dim=-1)
    act = F.silu(g_part) * u_part
    af = act.float()
    sa = (af.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
    aq = (af / sa.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return fp8_rowwise_mm(aq, w_dn_fp8, sa, w_dn_scale, out=out)


def fp8_fc_mm(
    x_bf16: torch.Tensor,
    w_fc_fp8: torch.Tensor,
    w_fc_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    lt_rt: Any = None,
) -> torch.Tensor:
    """Fused PDL per-row E4M3 quant + SM103 CUTLASS FP8 DSpark ``fc_shard`` linear -> BF16."""
    if lt_rt is not None:
        return lt_rt.fp8_fc_bf16(x_bf16, w_fc_fp8, w_fc_scale, out=out)
    xf = x_bf16.float()
    sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
    xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return fp8_rowwise_mm(xq, w_fc_fp8, sx, w_fc_scale, out=out)


def silu_and_mul(gate_up: torch.Tensor, *, norms_rt: Any = None) -> torch.Tensor:
    """Fused vectorized CUDA ``silu(gate) * up`` over ``[T, 2 * I]`` BF16."""
    inter = int(gate_up.shape[-1]) // 2
    if (
        norms_rt is not None
        and gate_up.is_cuda
        and gate_up.dtype == torch.bfloat16
        and gate_up.ndim == 2
        and inter % 8 == 0
    ):
        mod = norms_rt.get(gate_up.device)
        if mod is not None and hasattr(mod, "launch_silu_and_mul_bf16"):
            gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
            out = torch.empty((gate_up.shape[0], inter), dtype=torch.bfloat16, device=gate_up.device)
            mod.launch_silu_and_mul_bf16(gu_c, out)
            return out
    g_part, u_part = gate_up.split((inter, inter), dim=-1)
    return F.silu(g_part) * u_part


def quant_fp8_rowwise(
    x: torch.Tensor,
    *,
    norm_w: torch.Tensor | None = None,
    eps: float = 1e-12,
    norms_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass warp-coalesced per-row dynamic FP8-E4M3 quantization for ``[T, H]`` BF16 (with optional fused RMSNorm)."""
    xc = x if x.is_contiguous() else x.contiguous()
    if (
        norms_rt is not None
        and xc.is_cuda
        and xc.dtype == torch.bfloat16
        and xc.ndim == 2
        and xc.shape[1] == 8192
    ):
        mod = norms_rt.get(xc.device)
        if norm_w is not None:
            if mod is not None and hasattr(mod, "launch_rms_norm_fp8_h8192"):
                out_q = torch.empty(xc.shape, dtype=torch.float8_e4m3fn, device=xc.device)
                out_s = torch.empty((xc.shape[0],), dtype=torch.float32, device=xc.device)
                mod.launch_rms_norm_fp8_h8192(
                    xc,
                    norm_w if norm_w.is_contiguous() else norm_w.contiguous(),
                    out_q,
                    out_s,
                    float(eps),
                )
                return out_q, out_s
        elif mod is not None and hasattr(mod, "launch_quant_fp8_rowwise_h8192"):
            out_q = torch.empty(xc.shape, dtype=torch.float8_e4m3fn, device=xc.device)
            out_s = torch.empty((xc.shape[0],), dtype=torch.float32, device=xc.device)
            mod.launch_quant_fp8_rowwise_h8192(xc, out_q, out_s)
            return out_q, out_s
    xf = rms_norm(xc, norm_w, eps=eps, out_dtype=torch.float32) if norm_w is not None else xc.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1e-6)
    scale = amax * (1.0 / 448.0)
    q = (xf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def lm_unpermute(gathered: torch.Tensor) -> torch.Tensor:
    """Coalesced Triton unpermute of ``[tp, M, V_loc]`` all-gathered logits -> ``[M, tp * V_loc]``."""
    from kernels.ergo_gpu import sm103_fused

    if gathered.is_cuda:
        return sm103_fused.lm_unpermute_triton(gathered)
    tp_size, m, local_v = gathered.shape
    return gathered.transpose(0, 1).reshape(m, tp_size * local_v)


def relu2_dense(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    up_buf: torch.Tensor | None = None,
    lt_rt: Any = None,
    relu2_rt: Any = None,
) -> torch.Tensor:
    """GPU non-gated ``ReLU^2`` MLP with SM103 Split-K PDL + quack.gemm_act."""
    if relu2_rt is not None and hasattr(relu2_rt, "run"):
        fast = relu2_rt.run(x, up_weight, down_weight, out=out, up_buf=up_buf)
        if fast is not None:
            return fast
    if lt_rt is not None and hasattr(lt_rt, "linear_bf16_relu2"):
        h = lt_rt.linear_bf16_relu2(x, up_weight, out=up_buf)
        return bf16_mm(h, down_weight, out=out, lt_rt=lt_rt)
    from kernels.ergo_gpu import sm103_fused

    h = bf16_mm(x, up_weight, out=up_buf, lt_rt=lt_rt)
    if h.is_cuda and h.is_contiguous():
        sm103_fused.relu2_inplace(h)
    else:
        h = F.relu(h)
        h = h * h
    return bf16_mm(h, down_weight, out=out, lt_rt=lt_rt)


def dspark_swiglu(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    lt_rt: Any = None,
    norms_rt: Any = None,
    swiglu_rt: Any = None,
) -> torch.Tensor:
    """GPU DSpark SwiGLU FFN with SM103 QuACK gemm_gated + Split-K PDL cuBLASLt."""
    if swiglu_rt is not None and hasattr(swiglu_rt, "run"):
        fast = swiglu_rt.run(x, gate_up_weight, down_weight, out=out)
        if fast is not None:
            return fast
    gu = bf16_mm(x, gate_up_weight, lt_rt=lt_rt)
    act = silu_and_mul(gu, norms_rt=norms_rt)
    return bf16_mm(act, down_weight, out=out, lt_rt=lt_rt)
