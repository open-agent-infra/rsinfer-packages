# type: ignore
# SPDX-License-Identifier: Apache-2.0
"""The prefill causal depthwise conv1d for the tokens after a row's first chunk.

``causal_conv1d._causal_conv1d_fwd_kernel`` walks the tokens of a chunk one after another, each a
load, a few multiply-adds and a store: the walk waits on memory once per token. A token past the first
chunk reads its ``width - 1`` predecessors from ``x`` alone, so a program here loads a
``[tokens, channels]`` tile once per kernel tap and stores the whole tile; the arithmetic per element
(fp32 accumulation over the taps in the same order, then SiLU) is that kernel's.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from kernels.triton.causal_conv1d import PAD_SLOT_ID

BLOCK_M = 32
BLOCK_N = 128


@triton.jit
def _conv1d_tail_kernel(
    x_ptr,  # (dim, cu_seqlen), channel-last in memory
    w_ptr,  # (dim, width)
    bias_ptr,
    query_start_loc_ptr,
    cache_indices_ptr,
    out_pos_ptr,
    o_ptr,  # (dim // OUTPUT_SPLIT_SIZE, cu_seqlen, OUTPUT_SPLIT_SIZE)
    dim: tl.constexpr,
    total_tokens: tl.int32,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    pad_slot_id: tl.constexpr,
    HEAD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    OUTPUT_SPLIT_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_OUT_POS: tl.constexpr = False,
):
    idx_seq = tl.program_id(0)
    first = HEAD + tl.program_id(1) * BLOCK_M
    seq_start = tl.load(query_start_loc_ptr + idx_seq)
    seqlen = tl.load(query_start_loc_ptr + idx_seq + 1) - seq_start
    if first >= seqlen:
        return
    if tl.load(cache_indices_ptr + idx_seq) == pad_slot_id:
        return

    idx_tokens = first + tl.arange(0, BLOCK_M)
    idx_feats = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = idx_feats < dim
    mask_t = idx_tokens < seqlen
    mask = mask_t[:, None] & mask_n[None, :]
    tokens = (seq_start + idx_tokens).to(tl.int64)
    x_ptrs = x_ptr + (tokens * stride_x_token)[:, None] + (idx_feats * stride_x_dim)[None, :]

    if HAS_BIAS:
        acc = tl.load(bias_ptr + idx_feats, mask=mask_n, other=0.0).to(tl.float32)[None, :] + tl.zeros(
            (BLOCK_M, BLOCK_N), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for j in tl.static_range(KERNEL_WIDTH):
        w_col = tl.load(w_ptr + idx_feats * stride_w_dim + j * stride_w_width, mask=mask_n, other=0.0)
        x_tap = tl.load(x_ptrs - (KERNEL_WIDTH - 1 - j) * stride_x_token, mask=mask, other=0.0)
        acc += x_tap * w_col[None, :]

    if SILU_ACTIVATION:
        acc = acc / (1 + tl.exp(-acc))
    dst_tokens = tl.load(out_pos_ptr + tokens, mask=mask_t, other=0).to(tl.int64) if HAS_OUT_POS else tokens
    o_ptrs = (
        o_ptr
        + ((idx_feats // OUTPUT_SPLIT_SIZE).to(tl.int64) * total_tokens * OUTPUT_SPLIT_SIZE)[None, :]
        + (dst_tokens * OUTPUT_SPLIT_SIZE)[:, None]
        + (idx_feats % OUTPUT_SPLIT_SIZE)[None, :]
    )
    tl.store(o_ptrs, acc, mask=mask)


def conv1d_tail(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor,
                query_start_loc: torch.Tensor, seq_lens_cpu: list[int], cache_indices: torch.Tensor, head: int,
                output_split_size: int, silu: bool, out_pos: torch.Tensor | None = None) -> None:
    """Tokens ``head ..`` of every sequence of ``x`` ``(dim, cu_seqlen)`` into ``out``, split in planes."""
    dim, cu_seqlen = x.shape
    width = weight.shape[1]
    assert head >= width - 1 and output_split_size > 0 and dim % output_split_size == 0
    assert out.shape == (dim // output_split_size, cu_seqlen, output_split_size) and out.is_contiguous()
    longest = max(seq_lens_cpu)
    if longest <= head:
        return
    _conv1d_tail_kernel[(len(seq_lens_cpu), triton.cdiv(longest - head, BLOCK_M), triton.cdiv(dim, BLOCK_N))](
        x, weight, bias, query_start_loc, cache_indices,
        out_pos if out_pos is not None else query_start_loc,
        out,
        dim, cu_seqlen, x.stride(0), x.stride(1), weight.stride(0), weight.stride(1), PAD_SLOT_ID,
        HEAD=head, HAS_BIAS=bias is not None, KERNEL_WIDTH=width, SILU_ACTIVATION=silu,
        OUTPUT_SPLIT_SIZE=output_split_size, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        HAS_OUT_POS=out_pos is not None,
        num_warps=4,
    )
