# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Torch coin generation and acceptance for the reference and fused sampling paths."""

from __future__ import annotations

from collections.abc import Sequence

import torch

EPS = 1e-6


def parameters(temperatures: Sequence[float], top_ks: Sequence[int], vocab: int) -> tuple[tuple[float, ...], tuple[int, ...]]:
    temps = tuple(1.0 if t < EPS else float(t) for t in temperatures)
    ks = tuple(1 if t < EPS else vocab if k <= 0 else min(k, vocab) for t, k in zip(temperatures, top_ks, strict=True))
    return temps, ks


def _fmix32(h: torch.Tensor) -> torch.Tensor:
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def _rotl32(x: torch.Tensor, r: int) -> torch.Tensor:
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _murmur3_mix(h: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    k = (k * 0xCC9E2D51) & 0xFFFFFFFF
    k = _rotl32(k, 15)
    k = (k * 0x1B873593) & 0xFFFFFFFF
    h = h ^ k
    h = _rotl32(h, 13)
    return (h * 5 + 0xE6546B64) & 0xFFFFFFFF


def murmur_hash32(seed: torch.Tensor, positions: torch.Tensor, col_indices: torch.Tensor) -> torch.Tensor:
    """``murmur_hash32_kernel``: the 64-bit seed, 32-bit position and 32-bit column as four
    32-bit blocks; ``[n, m]`` hashes, kept in int64 (every value fits in 32 bits)."""
    assert seed.shape == positions.shape, "Seed and positions must have the same shape (n,)"
    seed = seed.to(torch.int64)
    rows = seed.shape[0]
    h = torch.zeros((rows, 1), dtype=torch.int64, device=seed.device)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF)[:, None])
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF)[:, None])
    h = _murmur3_mix(h, (positions.to(torch.int64) & 0xFFFFFFFF)[:, None])
    h = _murmur3_mix(h.expand(rows, col_indices.shape[0]), (col_indices.to(torch.int64) & 0xFFFFFFFF)[None, :])
    return _fmix32(h ^ 16)


def _seeded_coins(seeds: torch.Tensor, starts: torch.Tensor, draft_tokens: int) -> torch.Tensor:
    """``_seeded_verify_coins``: ``[bs, D + 1]`` in ``[0, 1)``; columns ``0 .. D - 1`` decide the drafts,
    column ``D`` the final draw."""
    cols = torch.arange(draft_tokens + 1, device=seeds.device, dtype=torch.int64)
    uniforms = murmur_hash32(seeds, starts, cols).to(torch.float64) / 0xFFFFFFFF
    return uniforms.to(torch.float32).clamp_(max=1.0 - 2 ** -24)


def renorm(probs: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """``top_k_renorm_prob`` then ``top_p_renorm_prob`` per row."""
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    ranks = torch.arange(probs.shape[-1], device=probs.device).view(1, -1)
    sorted_probs = torch.where(ranks < top_ks.view(-1, 1), sorted_probs, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    before = sorted_probs.cumsum(dim=-1) - sorted_probs
    sorted_probs = torch.where(before < top_ps.view(-1, 1), sorted_probs, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    return torch.zeros_like(probs).scatter_(-1, order, sorted_probs)


def draw_chain(probs: torch.Tensor, drafts: torch.Tensor, seeds: torch.Tensor,
               starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bs, steps, vocab = probs.shape
    device = probs.device
    coins = _seeded_coins(seeds, starts.to(torch.int64), steps)
    rows = torch.arange(bs, device=device)
    alive = torch.ones(bs, dtype=torch.bool, device=device)
    accepted = torch.zeros(bs, dtype=torch.int64, device=device)
    refused = torch.full((bs,), -1, dtype=torch.int64, device=device)
    for j in range(steps - 1):
        p = probs[rows, j, drafts[:, j]]
        ok = alive & (p > 0) & (coins[:, j] < p)
        refused = torch.where(alive & ~ok, drafts[:, j], refused)
        accepted += ok.to(torch.int64)
        alive &= ok
    q = probs[rows, accepted]  # the distribution at the place drawn from
    residual = torch.where((torch.arange(vocab, device=device).view(1, -1) == refused.view(-1, 1)), 0.0, q)
    cdf = residual.cumsum(dim=-1)
    u = coins[:, steps] * cdf[:, -1]
    drawn = torch.searchsorted(cdf, u.view(-1, 1), right=True).view(-1).clamp_max(vocab - 1)
    tokens = torch.cat([drafts, drafts[:, :1]], dim=1)
    tokens[rows, accepted] = drawn
    return tokens, accepted + 1
