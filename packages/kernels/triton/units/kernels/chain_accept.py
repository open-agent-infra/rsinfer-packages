# type: ignore
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton non-greedy chain speculative acceptance kernel for ``spec.accept@1``.

Replaces the ~65 eager PyTorch ops per verify step (Murmur3 coin hashing, chain rejection loop,
residual distribution clone/scatter, full-vocab ``cumsum`` and ``searchsorted``) with a single
zero-allocation streaming Triton kernel that preserves exact bit-for-bit Murmur3 seeded coins
and inverse-CDF semantics against ``kernels.reference.spec.accept``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rotl32(x, r):
    return (x << r) | (x >> (32 - r))


@triton.jit
def _murmur3_mix(h, k):
    c1 = tl.full((), 0xCC9E2D51, tl.uint32)
    c2 = tl.full((), 0x1B873593, tl.uint32)
    c3 = tl.full((), 5, tl.uint32)
    c4 = tl.full((), 0xE6546B64, tl.uint32)
    k = k * c1
    k = _rotl32(k, 15)
    k = k * c2
    h = _rotl32(h ^ k, 13)
    return h * c3 + c4


@triton.jit
def _fmix32(h):
    m1 = tl.full((), 0x85EBCA6B, tl.uint32)
    m2 = tl.full((), 0xC2B2AE35, tl.uint32)
    h = h ^ (h >> 16)
    h = h * m1
    h = h ^ (h >> 13)
    h = h * m2
    return h ^ (h >> 16)


@triton.jit
def _coin(h_base, col):
    c = tl.full((), col, tl.uint32)
    h = _murmur3_mix(h_base, c)
    h = _fmix32(h ^ tl.full((), 16, tl.uint32))
    u = (h.to(tl.float64) / 4294967295.0).to(tl.float32)
    return tl.minimum(u, 0.9999999403953552)


@triton.jit
def _fused_chain_accept_kernel(
    probs_ptr,
    drafts_ptr,
    seeds_ptr,
    starts_ptr,
    tokens_ptr,
    accept_ptr,
    stride_p_b,
    stride_p_s,
    stride_d_b,
    stride_d_j,
    stride_t_b,
    vocab,
    STEPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    seed = tl.load(seeds_ptr + row).to(tl.uint64)
    start = tl.load(starts_ptr + row).to(tl.uint64)
    seed_lo = seed.to(tl.uint32)
    seed_hi = (seed >> 32).to(tl.uint32)
    start_lo = start.to(tl.uint32)

    h_base = tl.full((), 0, tl.uint32)
    h_base = _murmur3_mix(h_base, seed_lo)
    h_base = _murmur3_mix(h_base, seed_hi)
    h_base = _murmur3_mix(h_base, start_lo)

    alive = tl.full((), 1, dtype=tl.int32)
    accepted = tl.full((), 0, dtype=tl.int32)
    refused = tl.full((), 0, dtype=tl.int64)
    has_refused = tl.full((), 0, dtype=tl.int32)

    for j in tl.static_range(0, STEPS - 1):
        d_j = tl.load(drafts_ptr + row * stride_d_b + j * stride_d_j)
        tl.store(tokens_ptr + row * stride_t_b + j, d_j)
        p_j = tl.load(probs_ptr + row * stride_p_b + j * stride_p_s + d_j)
        c_j = _coin(h_base, j)
        ok = (alive != 0) & (p_j > 0.0) & (c_j < p_j)
        just_ref = (alive != 0) & (~ok)
        refused = tl.where(just_ref, d_j, refused)
        has_refused = tl.where(just_ref, 1, has_refused)
        accepted = accepted + ok.to(tl.int32)
        alive = ok.to(tl.int32)

    if STEPS > 1:
        d0 = tl.load(drafts_ptr + row * stride_d_b)
        tl.store(tokens_ptr + row * stride_t_b + (STEPS - 1), d0)

    p_row_base = probs_ptr + row * stride_p_b + accepted.to(tl.int64) * stride_p_s
    ref_mask_en = has_refused != 0

    total_sum = tl.full((), 0.0, dtype=tl.float32)
    offs = tl.arange(0, BLOCK_V)
    for base in range(0, vocab, BLOCK_V):
        idx = base + offs
        m = idx < vocab
        p = tl.load(p_row_base + idx, mask=m, other=0.0)
        p = tl.where(ref_mask_en & (idx.to(tl.int64) == refused), 0.0, p)
        total_sum += tl.sum(p, axis=0)

    u = _coin(h_base, STEPS) * total_sum

    running = tl.full((), 0.0, dtype=tl.float32)
    drawn = tl.full((), vocab - 1, dtype=tl.int64)
    found = tl.full((), 0, dtype=tl.int32)
    for base in range(0, vocab, BLOCK_V):
        if found == 0:
            idx = base + offs
            m = idx < vocab
            p = tl.load(p_row_base + idx, mask=m, other=0.0)
            p = tl.where(ref_mask_en & (idx.to(tl.int64) == refused), 0.0, p)
            blk_sum = tl.sum(p, axis=0)
            if running + blk_sum > u:
                cdf = running + tl.cumsum(p, axis=0)
                gt = m & (cdf > u)
                cand = tl.where(gt, idx, vocab)
                best = tl.min(cand, axis=0)
                if best < vocab:
                    drawn = best.to(tl.int64)
                    found = 1
            running += blk_sum

    tl.store(tokens_ptr + row * stride_t_b + accepted.to(tl.int64), drawn)
    tl.store(accept_ptr + row, (accepted + 1).to(tl.int64))


def fused_chain_accept(
    probs: torch.Tensor,
    drafts: torch.Tensor,
    seeds: torch.Tensor,
    starts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Murmur3 chain rejection + streaming inverse-CDF draw on ``probs`` ``[bs, steps, vocab]``."""
    bs, steps, vocab = probs.shape
    device = probs.device
    tokens = torch.empty((bs, steps), dtype=torch.int64, device=device)
    accept = torch.empty((bs,), dtype=torch.int64, device=device)
    if bs == 0:
        return tokens, accept
    p = probs if (probs.dtype == torch.float32 and probs.stride(-1) == 1) else probs.to(torch.float32).contiguous()
    d = drafts if drafts.dtype == torch.int64 else drafts.to(torch.int64)
    sd = seeds if (seeds.dtype == torch.int64 and seeds.is_contiguous()) else seeds.to(torch.int64).contiguous()
    st = starts if (starts.dtype == torch.int64 and starts.is_contiguous()) else starts.to(torch.int64).contiguous()
    block_v = 8192 if vocab >= 8192 else max(128, triton.next_power_of_2(vocab))
    _fused_chain_accept_kernel[(bs,)](
        p,
        d,
        sd,
        st,
        tokens,
        accept,
        p.stride(0),
        p.stride(1),
        d.stride(0),
        d.stride(1) if d.ndim >= 2 and d.shape[1] > 0 else 1,
        tokens.stride(0),
        vocab,
        STEPS=steps,
        BLOCK_V=block_v,
        num_warps=8,
    )
    return tokens, accept
