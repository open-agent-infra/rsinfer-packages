"""``kernels.ergo.ops``: exact PyTorch reference ops for Amazon Ergo (CPU & CUDA, zero sglang/vllm imports).

Every op matches the exact mathematical specification verified from ``Amazon-FMR/Ergo`` safetensors
and upstream ``ErgoForCausalLM``:
- FP32 RMSNorm with ``eps=1e-12``
- Variance-preserving FP32 ``ErgoResidual`` sandwich update
- Per-head FP32 QK-norm + Interleaved adjacent-pair RoPE (48 local SWA layers) / NoPE (16 global layers)
- Ring-buffer SWA-512 causal attention over ``state.swa.slots@1``
- Non-gated ``ReLU^2`` Dense FFN (Layer 0)
- DeepSeek-style sigmoid top-k router (transposed ``gate_kernel [H, E]``, ``router_bias``, ``2*sqrt(2)`` scaling)
- MXFP4 routed MoE with per-expert output RMSNorm before top-k weighting + BF16 shared expert with output RMSNorm
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from kernels import ergo_formats as formats


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-12,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """RMSNorm computed in FP32 with FP32 weight, optional cast to ``out_dtype``."""
    x_f32 = x.float()
    rrms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_f32 * rrms * weight.float()
    if out_dtype is None:
        return y
    return y.to(out_dtype)


def residual_add(
    residual_f32: torch.Tensor,
    branch: torch.Tensor,
    post_norm_weight: torch.Tensor,
    residual_scale: torch.Tensor,
    eps: float = 1e-12,
    *,
    alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact FP32 ``ErgoResidual`` sandwich update: ``beta * rms_norm(branch) + alpha * residual``."""
    if alpha_beta is None:
        alpha, beta = formats.ergo_residual_alpha_beta(residual_scale)
    else:
        alpha, beta = alpha_beta
    branch_normed = rms_norm(branch, post_norm_weight, eps=eps, out_dtype=torch.float32)
    return branch_normed * beta + residual_f32.float() * alpha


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 ErgoResidual sandwich update + next sublayer pre-RMSNorm (BF16)."""
    new_res = residual_add(
        residual_f32, branch, post_norm_weight, residual_scale, eps=eps, alpha_beta=alpha_beta
    )
    if inplace_res and residual_f32.dtype == torch.float32:
        residual_f32.copy_(new_res)
        new_res = residual_f32
    next_in = rms_norm(new_res, next_norm_weight, eps=eps, out_dtype=torch.bfloat16)
    return new_res, next_in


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused shared expert output RMSNorm + routed sum + ErgoResidual sandwich + next pre-RMSNorm."""
    shared_normed = rms_norm(shared, shared_norm_weight, eps=eps, out_dtype=torch.float32)
    branch = routed.float() + shared_normed
    return residual_add_norm(
        residual_f32,
        branch,
        post_norm_weight,
        residual_scale,
        next_norm_weight,
        eps=eps,
        alpha_beta=alpha_beta,
        inplace_res=inplace_res,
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head FP32 QK-norm (``eps=1e-12``) + optional Interleaved or NeoX half-split RoPE.

    Args:
        q: ``[T, Hq, D]`` BF16/FP32
        k: ``[T, Hkv, D]`` BF16/FP32
        q_norm_weight, k_norm_weight: ``[D]`` FP32
        positions: ``[T]`` int64/int32
    Returns:
        ``(q_out, k_out)`` in ``q.dtype``.
    """
    out_dtype = q.dtype
    q_n = rms_norm(q, q_norm_weight, eps=eps, out_dtype=out_dtype)
    k_n = rms_norm(k, k_norm_weight, eps=eps, out_dtype=out_dtype)
    if apply_rope:
        head_dim = q.shape[-1]
        if cos_sin is not None:
            cos, sin = cos_sin
        elif cos_sin_table is not None:
            pos_c = positions.to(torch.int64).clamp(0, cos_sin_table[0].shape[0] - 1)
            cos = cos_sin_table[0].index_select(0, pos_c)
            sin = cos_sin_table[1].index_select(0, pos_c)
        else:
            cos, sin = formats.interleaved_rope_cos_sin(positions, head_dim, rope_theta)
        q_f, k_f = q_n.float(), k_n.float()
        cos_u = cos.unsqueeze(1)  # [T, 1, D/2]
        sin_u = sin.unsqueeze(1)
        if neox:
            half = head_dim // 2
            q0, q1 = q_f[..., :half], q_f[..., half:]
            k0, k1 = k_f[..., :half], k_f[..., half:]
            q_rot = torch.cat((q0 * cos_u - q1 * sin_u, q0 * sin_u + q1 * cos_u), dim=-1)
            k_rot = torch.cat((k0 * cos_u - k1 * sin_u, k0 * sin_u + k1 * cos_u), dim=-1)
        else:
            # Interleaved adjacent-pair rotation (matches upstream q_norm -> BF16 -> complex RoPE -> BF16)
            q_even, q_odd = q_f[..., 0::2], q_f[..., 1::2]
            k_even, k_odd = k_f[..., 0::2], k_f[..., 1::2]
            q_rot = torch.stack((q_even * cos_u - q_odd * sin_u, q_even * sin_u + q_odd * cos_u), dim=-1).flatten(-2)
            k_rot = torch.stack((k_even * cos_u - k_odd * sin_u, k_even * sin_u + k_odd * cos_u), dim=-1).flatten(-2)
        return q_rot.to(out_dtype), k_rot.to(out_dtype)
    return q_n, k_n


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
    """Reference SWA-512 ring-buffer causal attention (updates ``k_ring``/``v_ring`` in place).

    Handles prefill (arbitrary chunk lengths including ``q_len > window``), decode (``q_len == 1``),
    and multi-token verify (``q_len == D``) with exact causal sliding-window mask ``0 <= p_q - p_k < window``.

    Args:
        q: ``[T, Hq, D]``
        k, v: ``[T, Hkv, D]``
        k_ring, v_ring: ``[slots + 1, window, Hkv, D]`` (index 0 is padding slot)
        slot_ids: ``[B]`` int64 (1-based slot indices into ``k_ring``/``v_ring``)
        q_lens: length-``B`` list of query token counts per row
        start_positions: length-``B`` list of first query token position per row
        window: sliding window size (512 for Ergo)
    Returns:
        ``[T, Hq, D]`` in ``q.dtype``.
    """
    _ = (pos_ids, decode, q_offs, q_lens_dev)
    hq, d = q.shape[1], q.shape[2]
    hkv = k.shape[1]
    assert hq % hkv == 0
    gqa = hq // hkv
    inv_sqrt_d = (d ** -0.5) if scale is None else float(scale)
    out = torch.empty_like(q)
    device = q.device
    slots_list = slot_ids_list if slot_ids_list else slot_ids.tolist()

    off = 0
    for row_i, (ql, sp) in enumerate(zip(q_lens, start_positions, strict=True)):
        if ql <= 0:
            continue
        slot = int(slots_list[row_i])
        q_row = q[off : off + ql]  # [ql, Hq, D]
        k_new = k[off : off + ql]  # [ql, Hkv, D]
        v_new = v[off : off + ql]  # [ql, Hkv, D]

        # Build the contiguous key/value span needed by queries [sp, sp + ql):
        # earliest attended key position is max(0, sp - (window - 1)).
        hist_start = max(0, sp - (window - 1))
        hist_len = sp - hist_start  # <= window - 1
        if hist_len > 0 and slot > 0:
            hist_pos = torch.arange(hist_start, sp, dtype=torch.int64, device=device) % window
            k_hist = k_ring[slot].index_select(0, hist_pos).to(q.dtype)
            v_hist = v_ring[slot].index_select(0, hist_pos).to(q.dtype)
            k_all = torch.cat((k_hist, k_new), dim=0)  # [hist_len + ql, Hkv, D]
            v_all = torch.cat((v_hist, v_new), dim=0)
        else:
            k_all = k_new
            v_all = v_new
            hist_len = 0

        # Exact causal sliding-window attention in FP32 scores for reference precision
        q_t = q_row.transpose(0, 1).float()  # [Hq, ql, D]
        k_t = k_all.transpose(0, 1).float()  # [Hkv, kl, D]
        v_t = v_all.transpose(0, 1).float()
        if gqa > 1:
            k_t = k_t.repeat_interleave(gqa, dim=0)
            v_t = v_t.repeat_interleave(gqa, dim=0)
        q_pos = torch.arange(sp, sp + ql, device=device).unsqueeze(1)  # [ql, 1]
        k_pos = torch.arange(sp - hist_len, sp + ql, device=device).unsqueeze(0)  # [1, kl]
        delta = q_pos - k_pos
        valid = (delta >= 0) & (delta < window)
        scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * inv_sqrt_d
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        row_out = torch.matmul(probs, v_t).transpose(0, 1).to(q.dtype)  # [ql, Hq, D]
        out[off : off + ql] = row_out

        # Update ring buffer with the newest <= window tokens of this row
        if slot > 0:
            keep = min(ql, window)
            src_start = ql - keep
            write_pos = torch.arange(sp + src_start, sp + ql, dtype=torch.int64, device=device) % window
            k_ring[slot].index_copy_(0, write_pos, k_new[src_start:].to(k_ring.dtype))
            v_ring[slot].index_copy_(0, write_pos, v_new[src_start:].to(v_ring.dtype))
        off += ql
    return out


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
    """Read-only causal SWA-512 verify over ``[B, D, H, HD]`` without mutating ``k_ring``/``v_ring``."""
    b, steps, hq, d = q.shape
    hkv = k.shape[2]
    gqa = hq // hkv
    inv_sqrt_d = (d ** -0.5) if scale is None else float(scale)
    out = torch.empty_like(q)
    device = q.device
    slots_list = slot_ids.tolist()
    starts_list = pos_ids.tolist()
    for bi in range(b):
        slot = int(slots_list[bi])
        sp = int(starts_list[bi])
        q_row = q[bi]  # [D, Hq, HD]
        k_new = k[bi]  # [D, Hkv, HD]
        v_new = v[bi]
        hist_start = max(0, sp - (window - 1))
        hist_len = sp - hist_start
        if hist_len > 0 and slot > 0:
            hist_pos = torch.arange(hist_start, sp, dtype=torch.int64, device=device) % window
            k_all = torch.cat((k_ring[slot].index_select(0, hist_pos).to(q.dtype), k_new), dim=0)
            v_all = torch.cat((v_ring[slot].index_select(0, hist_pos).to(q.dtype), v_new), dim=0)
        else:
            k_all, v_all, hist_len = k_new, v_new, 0
        q_t = q_row.transpose(0, 1).float()
        k_t = k_all.transpose(0, 1).float()
        v_t = v_all.transpose(0, 1).float()
        if gqa > 1:
            k_t = k_t.repeat_interleave(gqa, dim=0)
            v_t = v_t.repeat_interleave(gqa, dim=0)
        q_pos = torch.arange(sp, sp + steps, device=device).unsqueeze(1)
        k_pos = torch.arange(sp - hist_len, sp + steps, device=device).unsqueeze(0)
        delta = q_pos - k_pos
        valid = (delta >= 0) & (delta < window)
        scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * inv_sqrt_d
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[bi] = torch.matmul(probs, v_t).transpose(0, 1).to(q.dtype)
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
    """Commit accepted verify tokens ``0..commit_steps[b]`` (inclusive) into ``k_ring``/``v_ring``."""
    b = commit_steps.shape[0]
    slots_l = slot_ids[:b].tolist()
    starts_l = pos_ids[:b].tolist()
    steps_l = commit_steps.tolist()
    for bi in range(b):
        slot = int(slots_l[bi])
        n_acc = int(steps_l[bi]) + 1
        if slot <= 0 or n_acc <= 0:
            continue
        sp = int(starts_l[bi])
        write_pos = torch.arange(sp, sp + n_acc, dtype=torch.int64, device=k_ring.device) % window
        k_ring[slot].index_copy_(0, write_pos, verify_k[bi, :n_acc].to(k_ring.dtype))
        v_ring[slot].index_copy_(0, write_pos, verify_v[bi, :n_acc].to(v_ring.dtype))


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
    """Reference: apply FP32 k_norm + NeoX RoPE and store ``0..accepts[b]-1`` into DSpark context rings."""
    b, d_steps, _, hd = k_raw.shape
    ring_cap = k_ring.shape[1]
    rope_cap = cos_table.shape[0]
    half = hd // 2
    rows_l = rows1[:b].tolist()
    starts_l = starts[:b].tolist()
    acc_l = accepts[:b].tolist()
    for bi in range(b):
        r1 = int(rows_l[bi])
        n = min(max(int(acc_l[bi]), 0), d_steps)
        if r1 <= 0 or n <= 0:
            continue
        sp = int(starts_l[bi])
        pos = torch.arange(sp, sp + n, dtype=torch.int64, device=k_raw.device)
        pos_c = pos.clamp(0, rope_cap - 1)
        kf = k_raw[bi, :n].float()
        rrms = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
        kn = kf * rrms * k_norm_w.float()
        cos = cos_table.index_select(0, pos_c).unsqueeze(1)
        sin = sin_table.index_select(0, pos_c).unsqueeze(1)
        k1, k2 = kn[..., :half], kn[..., half:]
        k_rot = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1).to(k_ring.dtype)
        w_idx = pos % ring_cap
        k_ring[r1].index_copy_(0, w_idx, k_rot)
        v_ring[r1].index_copy_(0, w_idx, v_raw[bi, :n].to(v_ring.dtype))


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
    """Reference: DSpark block attention over context ring ``[ctx_start..ctx_end)`` + ``k_blk/v_blk``."""
    b, ql, _, d = q.shape
    ring_cap = k_ring.shape[1]
    inv_sqrt_d = (d ** -0.5) if scale is None else float(scale)
    out = torch.empty_like(q)
    rows_l = rows1[:b].tolist()
    cs_l = ctx_starts[:b].tolist()
    ce_l = ctx_ends[:b].tolist()
    for bi in range(b):
        r1 = int(rows_l[bi])
        cstart = int(cs_l[bi])
        cend = int(ce_l[bi])
        hist_start = max(cstart, cend - ring_cap) if cstart >= 0 else cend
        hist_len = max(0, cend - hist_start)
        if r1 > 0 and hist_len > 0:
            h_idx = torch.arange(hist_start, cend, dtype=torch.int64, device=q.device) % ring_cap
            ka = torch.cat((k_ring[r1].index_select(0, h_idx).to(q.dtype), k_blk[bi]), dim=0)
            va = torch.cat((v_ring[r1].index_select(0, h_idx).to(q.dtype), v_blk[bi]), dim=0)
        else:
            ka, va, hist_len = k_blk[bi], v_blk[bi], 0
        attn_mask = None
        if causal:
            q_i = torch.arange(ql, device=q.device)[:, None]
            k_i = torch.arange(hist_len + ql, device=q.device)[None, :]
            attn_mask = (k_i <= (hist_len + q_i)).unsqueeze(0).unsqueeze(0)
        ao = F.scaled_dot_product_attention(
            q[bi].transpose(0, 1).unsqueeze(0),
            ka.transpose(0, 1).unsqueeze(0),
            va.transpose(0, 1).unsqueeze(0),
            attn_mask=attn_mask,
            is_causal=False,
            scale=inv_sqrt_d,
            enable_gqa=True,
        )
        out[bi] = ao.squeeze(0).transpose(0, 1)
    return out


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
    """Reference: apply FP32 k_norm + NeoX RoPE and scatter ``0..accepts[b]-1`` into Radix-cached paged KV pool."""
    b, d_steps, hkv, hd = k_raw.shape
    rope_cap = cos_table.shape[0]
    half = hd // 2
    kf_pool = k_pool.view(-1, hkv, hd)
    vf_pool = v_pool.view(-1, hkv, hd)
    rows_l = rows1[:b].tolist()
    starts_l = starts[:b].tolist()
    acc_l = accepts[:b].tolist()
    for bi in range(b):
        r1 = int(rows_l[bi])
        n = min(max(int(acc_l[bi]), 0), d_steps)
        if r1 <= 0 or n <= 0:
            continue
        sp = int(starts_l[bi])
        pos = torch.arange(sp, sp + n, dtype=torch.int64, device=k_raw.device)
        pos_c = pos.clamp(0, rope_cap - 1)
        slots = req_to_token[r1, pos].to(torch.int64)
        kf = k_raw[bi, :n].float()
        rrms = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
        kn = kf * rrms * k_norm_w.float()
        cos = cos_table.index_select(0, pos_c).unsqueeze(1)
        sin = sin_table.index_select(0, pos_c).unsqueeze(1)
        k1, k2 = kn[..., :half], kn[..., half:]
        k_rot = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1).to(kf_pool.dtype)
        kf_pool.index_copy_(0, slots, k_rot)
        vf_pool.index_copy_(0, slots, v_raw[bi, :n].to(vf_pool.dtype))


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
    """Reference: single-call batched prefill k_norm + NeoX RoPE + paged KV scatter across all DSpark layers."""
    del ptrs
    tot_tok = int(all_kv.shape[0])
    num_layers = len(k_pools)
    if tot_tok == 0 or num_layers == 0:
        return
    valid = tok_row1 > 0
    if not bool(valid.any()):
        return
    r1_v = tok_row1[valid].to(torch.int64)
    pos_v = tok_pos[valid].to(torch.int64)
    pos_c = pos_v.clamp(0, cos_table.shape[0] - 1)
    slots = req_to_token[r1_v, pos_v].to(torch.int64)
    cos = cos_table.index_select(0, pos_c).unsqueeze(1)
    sin = sin_table.index_select(0, pos_c).unsqueeze(1)
    half = hd // 2
    kv_size = hkv * hd
    kv_v = all_kv[valid]
    for li in range(num_layers):
        kf_pool = k_pools[li].view(-1, hkv, hd)
        vf_pool = v_pools[li].view(-1, hkv, hd)
        kv_i = kv_v[:, li, :]
        kf = kv_i[:, :kv_size].view(-1, hkv, hd).float()
        rrms = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
        kn = kf * rrms * k_norm_w_all[li].float()
        k1, k2 = kn[..., :half], kn[..., half:]
        k_rot = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1).to(kf_pool.dtype)
        kf_pool.index_copy_(0, slots, k_rot)
        vf_pool.index_copy_(0, slots, kv_i[:, kv_size:].view(-1, hkv, hd).to(vf_pool.dtype))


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
) -> torch.Tensor:
    """Reference: DSpark block attention over Radix-cached paged KV ``[max(0, end-window)..end)`` + block."""
    _ = (page_size, pack_pages)
    b, ql, _, d = q.shape
    hkv = k_blk.shape[2]
    inv_sqrt_d = (d ** -0.5) if scale is None else float(scale)
    kf_pool = k_pool.view(-1, hkv, d)
    vf_pool = v_pool.view(-1, hkv, d)
    out = torch.empty_like(q)
    rows_l = rows1[:b].tolist()
    ce_l = ctx_ends[:b].tolist()
    for bi in range(b):
        r1 = int(rows_l[bi])
        cend = int(ce_l[bi])
        hist_start = max(0, cend - window)
        hist_len = max(0, cend - hist_start)
        if r1 > 0 and hist_len > 0:
            pos = torch.arange(hist_start, cend, dtype=torch.int64, device=q.device)
            slots = req_to_token[r1, pos].to(torch.int64)
            ka = torch.cat((kf_pool.index_select(0, slots).to(q.dtype), k_blk[bi]), dim=0)
            va = torch.cat((vf_pool.index_select(0, slots).to(q.dtype), v_blk[bi]), dim=0)
        else:
            ka, va, hist_len = k_blk[bi], v_blk[bi], 0
        attn_mask = None
        if causal:
            q_i = torch.arange(ql, device=q.device)[:, None]
            k_i = torch.arange(hist_len + ql, device=q.device)[None, :]
            attn_mask = (k_i <= (hist_len + q_i)).unsqueeze(0).unsqueeze(0)
        ao = F.scaled_dot_product_attention(
            q[bi].transpose(0, 1).unsqueeze(0),
            ka.transpose(0, 1).unsqueeze(0),
            va.transpose(0, 1).unsqueeze(0),
            attn_mask=attn_mask,
            is_causal=False,
            scale=inv_sqrt_d,
            enable_gqa=True,
        )
        out[bi] = ao.squeeze(0).transpose(0, 1)
    return out


def relu2_dense(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    up_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Layer 0 Dense non-gated ``ReLU^2`` MLP: ``down(relu(up(x))^2)``."""
    _ = up_buf
    h = F.linear(x, up_weight)
    h = F.relu(h)
    h = h * h
    y = F.linear(h, down_weight)
    if out is not None:
        out.copy_(y)
        return out
    return y


def dspark_swiglu(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """DSpark SwiGLU FFN: ``down(silu(gate) * up)`` with optional preallocated output buffer."""
    gu = F.linear(x, gate_up_weight)
    inter = int(gu.shape[-1]) // 2
    g_part, u_part = gu.split((inter, inter), dim=-1)
    act = F.silu(g_part) * u_part
    y = F.linear(act, down_weight)
    if out is not None:
        out.copy_(y)
        return out
    return y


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ergo DeepSeek-style sigmoid top-k routing.

    Args:
        x: ``[T, H]`` BF16/FP32
        gate_kernel: ``[H, E]`` BF16 (transposed layout from checkpoint)
        router_bias: ``[E]`` FP32
    Returns:
        ``(topk_idx [T, K] int64, topk_weights [T, K] float32)``
    """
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
    x_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference local EP-sharded MXFP4 MoE with per-expert output RMSNorm before top-k weight multiply.

    Returns FP32 ``[T, H]`` partial sum over experts owned by this rank ``[expert_offset, expert_offset + local_e)``.
    """
    _ = (num_experts, x_quant)
    t, h = x.shape
    local_e = up_proj.shape[0]
    out_f32 = torch.zeros((t, h), dtype=torch.float32, device=x.device)
    if t == 0 or local_e == 0:
        if out is not None:
            out.zero_()
            return out
        return out_f32
    x_bf16 = x.to(torch.bfloat16)
    e_end = expert_offset + local_e
    local_mask = (topk_idx >= expert_offset) & (topk_idx < e_end)
    if not bool(local_mask.any().item()):
        if out is not None:
            out.zero_()
            return out
        return out_f32
    active_global = torch.unique(topk_idx[local_mask]).tolist()
    for ge in active_global:
        le = int(ge) - expert_offset
        tok_idx, k_slot = torch.where(topk_idx == ge)
        x_sel = x_bf16.index_select(0, tok_idx)  # [m, H]
        w_up = formats.dequant_mxfp4(up_proj[le], up_proj_scale[le], dtype=torch.bfloat16)  # [I, H]
        mid = F.relu(F.linear(x_sel, w_up))
        mid = mid * mid
        w_down = formats.dequant_mxfp4(down_proj[le], down_proj_scale[le], dtype=torch.bfloat16)  # [H, I]
        y = F.linear(mid, w_down)
        y_norm = rms_norm(y, expert_output_norm[le], eps=eps, out_dtype=torch.float32)
        w_sel = topk_weights[tok_idx, k_slot].unsqueeze(-1)  # [m, 1] FP32
        out_f32.index_add_(0, tok_idx, y_norm * w_sel)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Reference fused sandwich + pre-FFN RMSNorm (optional MXFP8 outputs are ``None`` on reference)."""
    _ = mega_dest
    new_res, x_next = residual_add_norm(
        residual_f32,
        branch,
        post_norm_weight,
        residual_scale,
        next_norm_weight,
        eps,
        alpha_beta=alpha_beta,
        inplace_res=inplace_res,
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
) -> torch.Tensor:
    """Reference fused QKV -> QK-norm + Interleaved RoPE + candidate KV write + SWA-512 verify."""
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
    out4 = swa_ring_verify(q4, k4, v, k_ring, v_ring, slot_ids, pos_ids, window, scale)
    return out4.reshape(b * d_steps, q_dim)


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
    force_ragged: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Reference fallback for SM103 FA4 SWA-512 fused prefill (returns ``None`` on CPU)."""
    _ = (
        qkv, q_norm_weight, k_norm_weight, cos, sin, k_ring, v_ring,
        slot_ids, q_offs, q_lens, start_positions, max_ql, hq, hkv, hd, window, scale, eps, force_ragged, out,
    )
    return None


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
    pack_pages: bool = True,
) -> torch.Tensor:
    """Reference fused QKV -> QK-norm + paged KV scatter + causal Global NoPE verify."""
    _ = (page_size, pack_pages)
    b = int(rows1.shape[0])
    q_dim, kv_dim = hq * hd, hkv * hd
    inv_sqrt_d = (hd ** -0.5) if scale is None else float(scale)
    qf, kf, vf = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_n = rms_norm(qf.view(b, d_steps, hq, hd), q_norm_weight, eps=eps, out_dtype=qkv.dtype)
    k_n = rms_norm(kf.view(b, d_steps, hkv, hd), k_norm_weight, eps=eps, out_dtype=qkv.dtype)
    v_n = vf.contiguous().view(b, d_steps, hkv, hd)
    kp = k_pool.view(-1, hkv, hd)
    vp = v_pool.view(-1, hkv, hd)
    out = torch.zeros((b, d_steps, hq, hd), dtype=qkv.dtype, device=qkv.device)
    rows_l = rows1.tolist()
    starts_l = pos_ids.tolist()
    for bi in range(b):
        r1 = int(rows_l[bi])
        if r1 <= 0:
            continue
        sp = int(starts_l[bi])
        for s in range(d_steps):
            sl = int(req_to_token[r1, sp + s].item())
            kp[sl].copy_(k_n[bi, s].to(kp.dtype))
            vp[sl].copy_(v_n[bi, s].to(vp.dtype))
        length = sp + d_steps
        slots = req_to_token[r1, :length].to(torch.int64)
        ka = kp.index_select(0, slots).to(qkv.dtype)
        va = vp.index_select(0, slots).to(qkv.dtype)
        q_pos = torch.arange(sp, sp + d_steps, device=qkv.device).unsqueeze(1)
        k_pos = torch.arange(0, length, device=qkv.device).unsqueeze(0)
        mask = k_pos <= q_pos
        ao = F.scaled_dot_product_attention(
            q_n[bi].transpose(0, 1).unsqueeze(0),
            ka.transpose(0, 1).unsqueeze(0),
            va.transpose(0, 1).unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            scale=inv_sqrt_d,
            enable_gqa=True,
        )
        out[bi] = ao.squeeze(0).transpose(0, 1)
    return out.reshape(b * d_steps, q_dim)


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
    track_info: Any = None,
) -> None:
    """Reference batched commit across all local SWA ring layers."""
    _ = (ptrs, track_info)
    for kr, vr, vk, vv in zip(k_rings, v_rings, verify_ks, verify_vs, strict=True):
        swa_ring_commit(kr, vr, vk, vv, slot_ids, pos_ids, commit_steps, window)


def dspark_markov_step(
    base_logits: torch.Tensor,
    prev_emb: torch.Tensor | None,
    w2_shard: torch.Tensor,
    lm_head_offset: int,
    *,
    prev_tok: torch.Tensor | None = None,
    w1: torch.Tensor | None = None,
    return_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference single-step Markov local argmax returning ``(local_max_val fp32, global_max_idx int32)``."""
    del return_partials
    if prev_emb is None:
        assert prev_tok is not None and w1 is not None
        prev_emb = F.embedding(prev_tok, w1)
    bias = F.linear(prev_emb, w2_shard)
    vals, idx = (base_logits + bias).max(dim=-1)
    return vals.float(), (idx + int(lm_head_offset)).to(torch.int32)


def megamoe_init(*args: Any, **kwargs: Any) -> Any:
    """Reference no-op MegaMoE initializer (returns ``None`` when SM103 MegaMoE is unavailable)."""
    _ = (args, kwargs)
    return None


def global_prefill_trtllm(*args: Any, **kwargs: Any) -> Any:
    """Reference fallback for Blackwell TRT-LLM Gen paged prefill (returns ``None`` to fall back to ``layers.attn``)."""
    _ = (args, kwargs)
    return None


def norms_cuda_init(*args: Any, **kwargs: Any) -> bool:
    """Reference no-op CUDA norms initializer."""
    _ = (args, kwargs)
    return False


def nvls_init(*args: Any, **kwargs: Any) -> Any:
    """Reference no-op NVLS hardware multicast runtime initializer (returns ``None``)."""
    _ = (args, kwargs)
    return None


def lt_init(*args: Any, **kwargs: Any) -> Any:
    """Reference no-op cuBLASLt runtime initializer (returns ``None``)."""
    _ = (args, kwargs)
    return None


def bf16_mm(x: torch.Tensor, weight: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Reference BF16 linear ``x @ weight.T`` with optional direct ``out`` write."""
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
) -> torch.Tensor:
    """Reference per-row FP8-E4M3 linear -> BF16."""
    xf = x_fp8.float() * scale_x.float().unsqueeze(-1)
    wf = w_fp8.float() * scale_w.float().unsqueeze(-1)
    y = F.linear(xf, wf).to(torch.bfloat16)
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
) -> torch.Tensor:
    """Reference fused per-row E4M3 quantization + FP8 linear -> BF16."""
    _ = out_sfd
    xq, sx = quant_fp8_rowwise(x_bf16)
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
) -> torch.Tensor:
    """Reference per-row FP8 ReLU^2 dense FFN -> BF16."""
    del sms
    if scale_x is not None and x_bf16.dtype == torch.float8_e4m3fn:
        xq, sx = x_bf16, scale_x
    else:
        xq, sx = quant_fp8_rowwise(x_bf16)
    h = fp8_rowwise_mm(xq, w_up_fp8, sx, w_up_scale)
    h = F.relu(h)
    h = h * h
    hq, sh = quant_fp8_rowwise(h)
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
) -> torch.Tensor:
    """Reference per-row FP8 DSpark SwiGLU FFN -> BF16."""
    if scale_x is not None and x_in.dtype == torch.float8_e4m3fn:
        xq, sx = x_in, scale_x
    else:
        xq, sx = quant_fp8_rowwise(x_in)
    h = fp8_rowwise_mm(xq, w_gu_fp8, sx, w_gu_scale)
    act = silu_and_mul(h)
    aq, sa = quant_fp8_rowwise(act)
    return fp8_rowwise_mm(aq, w_dn_fp8, sa, w_dn_scale, out=out)


def fp8_fc_mm(
    x_bf16: torch.Tensor,
    w_fc_fp8: torch.Tensor,
    w_fc_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference per-row FP8 DSpark ``fc_shard`` linear -> BF16."""
    xq, sx = quant_fp8_rowwise(x_bf16)
    return fp8_rowwise_mm(xq, w_fc_fp8, sx, w_fc_scale, out=out)


def silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Reference SwiGLU ``silu(gate) * up`` over ``[T, 2 * I]``."""
    inter = int(gate_up.shape[-1]) // 2
    g_part, u_part = gate_up.split((inter, inter), dim=-1)
    return F.silu(g_part) * u_part


def quant_fp8_rowwise(
    x: torch.Tensor,
    *,
    norm_w: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-row dynamic FP8-E4M3 quantization with optional fused RMSNorm."""
    xf = rms_norm(x, norm_w, eps=eps, out_dtype=torch.float32) if norm_w is not None else x.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1e-6)
    scale = amax * (1.0 / 448.0)
    q = (xf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def lm_unpermute(gathered: torch.Tensor) -> torch.Tensor:
    """Reference unpermute of ``[tp_size, M, local_vocab]`` all-gathered logits -> ``[M, tp_size * local_vocab]``."""
    tp_size, m, local_v = gathered.shape
    return gathered.transpose(0, 1).reshape(m, tp_size * local_v)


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
    """Reference 1-call store of accepted DSpark verify K/V tokens across all DSpark layers."""
    _ = ptrs
    b, d_steps = int(all_kv.shape[0]), int(all_kv.shape[1])
    kv_size = hkv * hd
    for li, (kp, vp) in enumerate(zip(k_pools, v_pools, strict=True)):
        kv_i = all_kv[:, :, li, :]
        k_i = kv_i[:, :, :kv_size].view(b, d_steps, hkv, hd)
        v_i = kv_i[:, :, kv_size:].view(b, d_steps, hkv, hd)
        dspark_store_paged_kv(
            k_i, v_i, kp, vp, req_to_token, k_norm_w_all[li], cos_table, sin_table,
            rows1, starts, accepts, eps=eps,
        )


def lm_head_local_argmax(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_offset: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Reference local vocabulary projection + first-index row argmax (returns ``None`` to fall back on CPU)."""
    _ = (x, weight, vocab_offset)
    return None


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
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Reference fallback for SM103 FA4 CuTe fused QK-norm + Global NoPE paged prefill (returns ``None``)."""
    _ = (
        qkv, q_norm_w, k_norm_w, k_pool, v_pool, out_cache_loc,
        qo_indptr_cpu, kv_indptr_cpu, kv_page_indices, kv_last_page_len_cpu,
        page_size, hq, hkv, hd, scale, eps, step_id, out,
    )
    return None
