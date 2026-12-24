# type: ignore
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton scatter of MLA latent (with optional FP8 cast), index_k and index_gate."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_kv_write_kernel(
    latent_pool_ptr,
    index_k_pool_ptr,
    index_gate_pool_ptr,
    out_loc_ptr,
    index_out_loc_ptr,
    latent_ptr,
    index_k_ptr,
    index_gate_ptr,
    stride_lp: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_gp: tl.constexpr,
    stride_l,
    stride_k,
    stride_g,
    LATENT_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_I: tl.constexpr,
    FP8_LATENT: tl.constexpr,
):
    row = tl.program_id(0)
    loc = tl.load(out_loc_ptr + row).to(tl.int64)
    if loc >= 0:
        offs_l = tl.arange(0, BLOCK_L)
        mask_l = offs_l < LATENT_DIM
        lat = tl.load(latent_ptr + row * stride_l + offs_l, mask=mask_l)
        if FP8_LATENT:
            lat = lat.to(tl.float8e4nv)
        tl.store(latent_pool_ptr + loc * stride_lp + offs_l, lat, mask=mask_l)

    iloc = tl.load(index_out_loc_ptr + row).to(tl.int64)
    if iloc >= 0:
        offs_i = tl.arange(0, BLOCK_I)
        mask_i = offs_i < INDEX_DIM
        ik = tl.load(index_k_ptr + row * stride_k + offs_i, mask=mask_i)
        tl.store(index_k_pool_ptr + iloc * stride_kp + offs_i, ik, mask=mask_i)
        ig = tl.load(index_gate_ptr + row * stride_g + offs_i, mask=mask_i)
        tl.store(index_gate_pool_ptr + iloc * stride_gp + offs_i, ig, mask=mask_i)


def mla_kv_write(
    latent_pool: torch.Tensor,
    index_k_pool: torch.Tensor,
    index_gate_pool: torch.Tensor,
    out_loc: torch.Tensor,
    latent: torch.Tensor,
    index_k: torch.Tensor,
    index_gate: torch.Tensor,
    index_out_loc: torch.Tensor | None = None,
) -> None:
    rows = out_loc.shape[0]
    if rows == 0:
        return
    latent_dim = latent.shape[-1]
    index_dim = index_k.shape[-1]
    fp8_latent = latent_pool.dtype == torch.uint8
    lp = latent_pool.view(torch.float8_e4m3fn) if fp8_latent else latent_pool
    lp = lp.view(-1, latent_dim)
    kp = index_k_pool.view(-1, index_dim)
    gp = index_gate_pool.view(-1, index_dim)
    lat = latent if latent.stride(-1) == 1 else latent.contiguous()
    ik = index_k if index_k.stride(-1) == 1 else index_k.contiguous()
    ig = index_gate if index_gate.stride(-1) == 1 else index_gate.contiguous()
    loc = out_loc if out_loc.is_contiguous() else out_loc.contiguous()
    iloc = loc if index_out_loc is None else (index_out_loc if index_out_loc.is_contiguous() else index_out_loc.contiguous())
    _mla_kv_write_kernel[(rows,)](
        lp,
        kp,
        gp,
        loc,
        iloc,
        lat,
        ik,
        ig,
        lp.stride(0),
        kp.stride(0),
        gp.stride(0),
        lat.stride(0),
        ik.stride(0),
        ig.stride(0),
        LATENT_DIM=latent_dim,
        INDEX_DIM=index_dim,
        BLOCK_L=triton.next_power_of_2(latent_dim),
        BLOCK_I=triton.next_power_of_2(index_dim),
        FP8_LATENT=fp8_latent,
        num_warps=4,
    )
