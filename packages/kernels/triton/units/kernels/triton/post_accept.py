# type: ignore
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton ``spec.post_accept@1`` metadata update for speculative decode steps."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=("bs", "stride_t_b", "track_grid"))
def _fused_post_accept_kernel(
    tokens_ptr,
    accept_ptr,
    starts_ptr,
    idx_ptr,
    last_tok_ptr,
    committed_ptr,
    commit_steps_ptr,
    kept_ptr,
    extend_last_ptr,
    stride_t_b,
    bs,
    track_grid,
    STEPS: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < bs
    acc = tl.load(accept_ptr + offs, mask=m, other=1)
    st = tl.load(starts_ptr + offs, mask=m, other=0)
    row_idx = tl.load(idx_ptr + offs, mask=m, other=0)
    cstep = acc - 1
    tl.store(commit_steps_ptr + offs, cstep, mask=m)
    tl.store(extend_last_ptr + offs, offs.to(tl.int64) * STEPS + cstep, mask=m)
    end = st + acc
    tl.store(committed_ptr + row_idx, end, mask=m)
    last_t = tl.load(tokens_ptr + offs.to(tl.int64) * stride_t_b + cstep, mask=m, other=0)
    tl.store(last_tok_ptr + row_idx, last_t, mask=m)
    if HAS_TRACK:
        crosses = (st // track_grid) != (end // track_grid)
        raw_k = (end // track_grid) * track_grid - st - 1
        kept = tl.where(crosses, tl.maximum(raw_k, 0), -1)
    else:
        kept = tl.full([BLOCK_B], -1, dtype=tl.int64)
    tl.store(kept_ptr + offs, kept, mask=m)


def run_post_accept(
    tokens: torch.Tensor,
    accept: torch.Tensor,
    starts: torch.Tensor,
    idx: torch.Tensor,
    last_tok_table: torch.Tensor,
    committed_dev: torch.Tensor,
    commit_steps: torch.Tensor,
    kept: torch.Tensor,
    extend_last_idx: torch.Tensor,
    steps: int,
    track_grid: int,
) -> None:
    """Compute ``commit_steps``, ``kept``, ``extend_last_idx`` and update ``last_token`` + ``committed_dev`` in 1 kernel."""
    bs = int(accept.shape[0])
    if bs == 0:
        return
    tok = tokens if (tokens.dtype == torch.int64 and tokens.stride(-1) == 1) else tokens.to(torch.int64).contiguous()
    acc = accept if (accept.dtype == torch.int64 and accept.is_contiguous()) else accept.to(torch.int64).contiguous()
    st = starts if (starts.dtype == torch.int64 and starts.is_contiguous()) else starts.to(torch.int64).contiguous()
    ix = idx if (idx.dtype == torch.int64 and idx.is_contiguous()) else idx.to(torch.int64).contiguous()
    block_b = 64
    _fused_post_accept_kernel[(triton.cdiv(bs, block_b),)](
        tok,
        acc,
        st,
        ix,
        last_tok_table,
        committed_dev,
        commit_steps,
        kept,
        extend_last_idx,
        tok.stride(0),
        bs,
        int(track_grid),
        STEPS=steps,
        HAS_TRACK=track_grid > 0,
        BLOCK_B=block_b,
        num_warps=2,
    )
