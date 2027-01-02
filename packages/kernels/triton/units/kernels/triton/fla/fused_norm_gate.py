# type: ignore
# SPDX-License-Identifier: Apache-2.0
# SGLang source: kernels/ops/attention/fla/fused_norm_gate.py
# Adapted from fla/modules/fused_norm_gate.py.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang. See LICENSE.fla.
from typing import Optional
import torch
import triton
import triton.language as tl
from triton import cdiv, next_power_of_2
from kernels.triton.fla import block_ptr_compat
from kernels.triton.arch import get_jit_cuda_arch, is_arch_support_pdl



@triton.jit
def layer_norm_gated_fwd_kernel(
    x,  # pointer to the input
    g,  # pointer to the gate
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    residual,  # pointer to the residual
    residual_out,  # pointer to the residual
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps,  # epsilon to avoid division by zero
    T,  # number of rows in x
    D: tl.constexpr,  # number of columns in x
    BT: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    G_STRIDED: tl.constexpr = False,
    G_HEADS: tl.constexpr = 1,
    stride_g_tok=0,
    stride_g_head=0,
    live_rows=None,
    HAS_LIVE_ROWS: tl.constexpr = False,
):
    # PDL: x is the producer's output (e.g. the fused KDA verify kernel, which
    # triggers its dependents right after the o store), so every load sits
    # behind the wait; the launch/prologue overlaps the producer's tail.
    if USE_GDC:
        tl.extra.cuda.gdc_wait()

    i_t = tl.program_id(0)

    if not HAS_LIVE_ROWS or i_t * BT < tl.load(live_rows) * 64:
        o_d = tl.arange(0, BD)
        m_d = o_d < D

        p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
        if HAS_RESIDUAL:
            p_res = tl.make_block_ptr(
                residual, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0)
            )
            b_x += tl.load(p_res, boundary_check=(0, 1)).to(tl.float32)
        if STORE_RESIDUAL_OUT:
            p_res_out = tl.make_block_ptr(
                residual_out, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0)
            )
            tl.store(
                p_res_out, b_x.to(p_res_out.dtype.element_ty), boundary_check=(0, 1)
            )
        if not IS_RMS_NORM:
            b_mean = tl.sum(b_x, axis=1) / D
            p_mean = tl.make_block_ptr(mean, (T,), (1,), (i_t * BT,), (BT,), (0,))
            tl.store(p_mean, b_mean.to(p_mean.dtype.element_ty), boundary_check=(0,))
            b_xbar = tl.where(m_d[None, :], b_x - b_mean[:, None], 0.0)
            b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
        else:
            b_xbar = tl.where(m_d[None, :], b_x, 0.0)
            b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
        b_rstd = 1 / tl.sqrt(b_var + eps)

        p_rstd = tl.make_block_ptr(rstd, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), boundary_check=(0,))

        if HAS_WEIGHT:
            b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
        if HAS_BIAS:
            b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
        b_x_hat = (
            (b_x - b_mean[:, None]) * b_rstd[:, None]
            if not IS_RMS_NORM
            else b_x * b_rstd[:, None]
        )
        b_y = b_x_hat * b_w[None, :] if HAS_WEIGHT else b_x_hat
        if HAS_BIAS:
            b_y = b_y + b_b[None, :]

        # swish/sigmoid output gate
        if G_STRIDED:
            # strided [tokens, G_HEADS, D] gate: row = token * G_HEADS + head
            o_r = i_t * BT + tl.arange(0, BT)
            m_r = o_r < T
            g_off = (o_r // G_HEADS).to(tl.int64) * stride_g_tok + (
                o_r % G_HEADS
            ) * stride_g_head
            b_g = tl.load(
                g + g_off[:, None] + o_d[None, :],
                mask=m_r[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            p_g = tl.make_block_ptr(g, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
            b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            b_y = b_y * b_g * tl.sigmoid(b_g)
        elif ACTIVATION == "sigmoid":
            b_y = b_y * tl.sigmoid(b_g)

        # Write output
        p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def layer_norm_gated_fwd_kernel1(
    x,  # pointer to the input
    g,  # pointer to the gate
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    residual,  # pointer to the residual
    residual_out,  # pointer to the residual
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps,  # epsilon to avoid division by zero
    D: tl.constexpr,  # number of columns in x
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    g += i_t * D
    if HAS_RESIDUAL:
        residual += i_t * D
    if STORE_RESIDUAL_OUT:
        residual_out += i_t * D

    o_d = tl.arange(0, BD)
    m_d = o_d < D
    b_x = tl.load(x + o_d, mask=m_d, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        b_x += tl.load(residual + o_d, mask=m_d, other=0.0).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        tl.store(residual_out + o_d, b_x, mask=m_d)
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=0) / D
        tl.store(mean + i_t, b_mean)
        b_xbar = tl.where(m_d, b_x - b_mean, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    else:
        b_xbar = tl.where(m_d, b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)
    tl.store(rstd + i_t, b_rstd)

    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
    b_x_hat = (b_x - b_mean) * b_rstd if not IS_RMS_NORM else b_x * b_rstd
    b_y = b_x_hat * b_w if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b

    # swish/sigmoid output gate
    b_g = tl.load(g + o_d, mask=m_d, other=0.0).to(tl.float32)
    if ACTIVATION == "swish" or ACTIVATION == "silu":
        b_y = b_y * b_g * tl.sigmoid(b_g)
    elif ACTIVATION == "sigmoid":
        b_y = b_y * tl.sigmoid(b_g)

    # Write output
    tl.store(y + o_d, b_y, mask=m_d)


def layer_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
    g_strided: tuple[int, int, int] | None = None,  # (heads, token stride, head stride)
    live_rows: torch.Tensor | None = None,
    preserve_input: bool = False,
):
    if residual is not None:
        residual_dtype = residual.dtype
    T, D = x.shape
    if live_rows is not None:
        assert x.is_cuda and x.dtype == torch.bfloat16 and D == 128
        assert (
            is_rms_norm
            and activation == "sigmoid"
            and residual is None
            and bias is None
        )
        assert T % 64 == 0 and T >= 2048 * 64
        assert live_rows.shape == (1,) and live_rows.dtype == torch.int32
        assert live_rows.device == x.device
        assert torch.cuda.get_device_capability(x.device) == (10, 3)
    if residual is not None:
        assert residual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)
    if residual is not None or (
        residual_dtype is not None and residual_dtype != x.dtype
    ):
        residual_out = torch.empty(T, D, device=x.device, dtype=residual_dtype)
    else:
        residual_out = None
    # allocate output: write in place on the inference hot path (including live_rows where
    # tail rows are skipped); only allocate a new buffer when out_dtype differs or the
    # caller must preserve x untouched (prenorm residual or autograd backward).
    if out_dtype is not None or (preserve_input and residual_out is None):
        y = torch.empty_like(x, dtype=out_dtype)
    else:
        y = x
    mean = (
        torch.empty((T,), dtype=torch.float, device=x.device)
        if not is_rms_norm
        else None
    )
    rstd = torch.empty((T,), dtype=torch.float, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps

    if D <= 512:
        use_pdl = is_arch_support_pdl()
        BT = 32
        use_bt8 = 8 <= T <= 256 if is_rms_norm and activation == "sigmoid" else T == 64
        if use_pdl and use_bt8 and (D, x.dtype) == (128, torch.bfloat16):
            arch = get_jit_cuda_arch()
            if (arch.major, arch.minor) == (10, 3):
                # Small sigmoid-gated RMSNorm batches use eight rows per CTA.
                # Other norm modes retain their T=64 selection.
                BT = 8
        pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if use_pdl else {}
        layer_norm_gated_fwd_kernel[(cdiv(T, BT),)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            T=T,
            D=D,
            BD=BD,
            BT=BT,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            STORE_RESIDUAL_OUT=residual_out is not None,
            HAS_RESIDUAL=residual is not None,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            num_warps=4,
            live_rows=live_rows,
            HAS_LIVE_ROWS=live_rows is not None,
            **pdl_kwargs,
            **(
                dict(
                    G_STRIDED=True,
                    G_HEADS=g_strided[0],
                    stride_g_tok=g_strided[1],
                    stride_g_head=g_strided[2],
                )
                if g_strided is not None
                else {}
            ),
        )
    else:
        if g_strided is not None:
            g = g.reshape(-1, D)
        layer_norm_gated_fwd_kernel1[(T,)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            D=D,
            BD=BD,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            STORE_RESIDUAL_OUT=residual_out is not None,
            HAS_RESIDUAL=residual is not None,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            num_warps=4,
        )
    # residual_out is None if residual is None and residual_dtype == input_dtype
    return y, mean, rstd, residual_out if residual_out is not None else x


class LayerNormGatedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        g: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        activation: str,
        residual: torch.Tensor | None = None,
        eps: float = 1e-6,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
        is_rms_norm: bool = False,
        preserve_input: bool | None = None,
    ):
        x_shape_og = x.shape
        g_shape_og = g.shape
        # reshape input data into 2D tensor
        x = x.reshape(-1, x.shape[-1])
        # A column slice of a fused projection can't be viewed as [rows, D];
        # pass its strides instead of copying.
        g_strided = None
        if (
            not g.is_contiguous()
            and g.dim() >= 3
            and g.shape[-1] == x.shape[-1]
            and g.shape[-1] <= 512
            and g.stride(-1) == 1
            and g.stride(-2) == g.shape[-1]
            and all(n == 1 for n in g.shape[:-3])
        ):
            g_strided = (g.shape[-2], g.stride(-3), g.stride(-2))
        else:
            g = g.reshape(-1, g.shape[-1]).contiguous()
        if residual is not None:
            assert residual.shape == x_shape_og
            residual = residual.reshape(-1, residual.shape[-1])
        residual_dtype = (
            residual.dtype
            if residual is not None
            else (torch.float if residual_in_fp32 else None)
        )
        keep_input = (
            prenorm or any(ctx.needs_input_grad)
            if preserve_input is None
            else (prenorm or preserve_input)
        )
        y, mean, rstd, residual_out = layer_norm_gated_fwd(
            x=x,
            g=g,
            weight=weight,
            bias=bias,
            activation=activation,
            eps=eps,
            residual=residual,
            residual_dtype=residual_dtype,
            is_rms_norm=is_rms_norm,
            g_strided=g_strided,
            preserve_input=keep_input,
        )
        ctx.save_for_backward(residual_out, g, weight, bias, mean, rstd)
        ctx.x_shape_og = x_shape_og
        ctx.g_shape_og = g_shape_og
        ctx.activation = activation
        ctx.eps = eps
        ctx.is_rms_norm = is_rms_norm
        ctx.has_residual = residual is not None
        ctx.prenorm = prenorm
        ctx.x_dtype = x.dtype
        y = y.reshape(x_shape_og)
        return y if not prenorm else (y, residual_out.reshape(x_shape_og))


def rms_norm_gated(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str = "swish",
    residual: torch.Tensor | None = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    eps: float = 1e-6,
):
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, g, weight, bias, residual)
    )
    return LayerNormGatedFunction.apply(
        x,
        g,
        weight,
        bias,
        activation,
        residual,
        eps,
        prenorm,
        residual_in_fp32,
        True,
        prenorm or needs_grad,
    )
