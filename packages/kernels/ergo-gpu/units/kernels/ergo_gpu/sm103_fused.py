# type: ignore
"""SM103 fused super-ops for Amazon Ergo + Ergo-DSpark:
1. ``residual_add_norm_mxfp8``: single-pass post-attn RMSNorm + ErgoResidual
   + pre-FFN RMSNorm + block-32 UE8M0 MXFP8 quantization (eliminates 63 ``mxfp8_quantize`` launches).
2. ``swa_ring_commit_all``: 1-launch batched commit of accepted verify K/V across all 48 local SWA layers
   (eliminates 48 eager Python-loop launches every decode step).
3. ``dspark_markov_step``: single-pass fused Triton ``argmax_v(base_logits[b, v] + w2[v] @ emb[b])``
   (eliminates full-vocab bias materialization across DSpark's 8 Markov rollout steps).
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _ergo_sandwich_mxfp8_kernel(
    res_ptr,          # [T, H] fp32
    br_ptr,           # [T, H] bf16/fp32
    post_w_ptr,       # [H] fp32
    alpha_ptr,        # [H] fp32
    beta_ptr,         # [H] fp32
    next_w_ptr,       # [H] fp32
    out_res_ptr,      # [T, H] fp32
    out_x_ptr,        # [T, H] bf16
    out_xq_ptr,       # [T, H] float8_e4m3fn
    out_xsf_ptr,      # [T, H // 32] uint8
    stride_r,
    stride_b,
    stride_or,
    stride_ox,
    stride_oq,
    stride_osf,
    EPS: tl.constexpr,
    H: tl.constexpr,
):
    """Single-pass post-attn RMSNorm + ErgoResidual + pre-FFN RMSNorm + block-32 UE8M0 MXFP8 quant."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, H)
    br = tl.load(br_ptr + row * stride_b + col).to(tl.float32)
    post = br * tl.rsqrt(tl.sum(br * br, axis=0) / H + EPS) * tl.load(post_w_ptr + col).to(tl.float32)
    res_in = tl.load(res_ptr + row * stride_r + col).to(tl.float32)
    res = tl.load(beta_ptr + col).to(tl.float32) * post + tl.load(alpha_ptr + col).to(tl.float32) * res_in
    tl.store(out_res_ptr + row * stride_or + col, res)

    x = res * tl.rsqrt(tl.sum(res * res, axis=0) / H + EPS) * tl.load(next_w_ptr + col).to(tl.float32)
    x_bf16 = x.to(tl.bfloat16)
    tl.store(out_x_ptr + row * stride_ox + col, x_bf16)

    # Exact block-32 UE8M0 MXFP8 quantization directly from registers (zero HBM roundtrip)
    blocks = tl.reshape(x_bf16.to(tl.float32), (H // 32, 32))
    amax = tl.max(tl.abs(blocks), axis=1)
    scale_bits = (amax / 448.0).to(tl.uint32, bitcast=True)
    biased_exp = tl.minimum(254, (scale_bits + 0x7FFFFF) >> 23)
    inv = ((254 - biased_exp) << 23).to(tl.float32, bitcast=True)
    inv = tl.where(biased_exp == 254, 5.877471754111438e-39, inv)
    q = tl.minimum(448.0, tl.maximum(-448.0, blocks * inv[:, None]))
    tl.store(out_xq_ptr + row * stride_oq + col, tl.reshape(q, (H,)).to(tl.float8e4nv))
    tl.store(out_xsf_ptr + row * stride_osf + tl.arange(0, H // 32), biased_exp.to(tl.uint8))


@triton.jit
def _ergo_sandwich_mxfp8_mega_kernel(
    res_ptr,          # [T, H] fp32
    br_ptr,           # [T, H] bf16/fp32
    post_w_ptr,       # [H] fp32
    alpha_ptr,        # [H] fp32
    beta_ptr,         # [H] fp32
    next_w_ptr,       # [H] fp32
    out_res_ptr,      # [T, H] fp32
    out_x_ptr,        # [T, H] bf16
    mega_xq_ptr,      # [T_loc, H] float8_e4m3fn
    mega_xsf_ptr,     # [T_loc, H // 32] uint8
    stride_r,
    stride_b,
    stride_or,
    stride_ox,
    stride_mxq,
    stride_mxsf,
    tok_lo,
    tok_hi,
    EPS: tl.constexpr,
    H: tl.constexpr,
):
    """Single-pass sandwich + pre-FFN RMSNorm + rank-sliced zero-copy MXFP8 quant straight into MegaMoE SymmBuffer."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, H)
    br = tl.load(br_ptr + row * stride_b + col).to(tl.float32)
    post = br * tl.rsqrt(tl.sum(br * br, axis=0) / H + EPS) * tl.load(post_w_ptr + col).to(tl.float32)
    res_in = tl.load(res_ptr + row * stride_r + col).to(tl.float32)
    res = tl.load(beta_ptr + col).to(tl.float32) * post + tl.load(alpha_ptr + col).to(tl.float32) * res_in
    tl.store(out_res_ptr + row * stride_or + col, res)

    x = res * tl.rsqrt(tl.sum(res * res, axis=0) / H + EPS) * tl.load(next_w_ptr + col).to(tl.float32)
    x_bf16 = x.to(tl.bfloat16)
    tl.store(out_x_ptr + row * stride_ox + col, x_bf16)

    # Only rank's 1/world slice writes MXFP8 directly into SymmBuffer (7/8ths skip quant & HBM writes!)
    if row >= tok_lo and row < tok_hi:
        loc_r = row - tok_lo
        blocks = tl.reshape(x_bf16.to(tl.float32), (H // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(blocks), axis=1), 1.0e-4)
        scale_bits = (amax / 448.0).to(tl.uint32, bitcast=True)
        biased_exp = tl.maximum(1, tl.minimum(254, (scale_bits + 0x7FFFFF) >> 23))
        inv = ((254 - biased_exp) << 23).to(tl.float32, bitcast=True)
        inv = tl.where(biased_exp == 254, 5.877471754111438e-39, inv)
        q = tl.minimum(448.0, tl.maximum(-448.0, blocks * inv[:, None]))
        tl.store(mega_xq_ptr + loc_r * stride_mxq + col, tl.reshape(q, (H,)).to(tl.float8e4nv))
        tl.store(mega_xsf_ptr + loc_r * stride_mxsf + tl.arange(0, H // 32), biased_exp.to(tl.uint8))


def residual_add_norm_mxfp8(
    residual_f32: torch.Tensor,
    branch: torch.Tensor,
    post_norm_weight: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float = 1e-12,
    *,
    mega_dest: tuple[torch.Tensor, torch.Tensor, int, int] | None = None,
    inplace_res: bool = False,
    norms_rt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused sandwich + pre-FFN RMSNorm + MXFP8 quant returning ``(new_res, x_bf16, x_q_fp8, x_sf_u8)``.

    When ``mega_dest=(mega_xq, mega_xsf_u8, tok_lo, tok_hi)`` is provided, only rows ``[tok_lo, tok_hi)``
    are quantized and written directly into MegaMoE's symmetric buffer (zero ``pre_dispatch``, zero extra allocs).
    """
    orig_shape = residual_f32.shape
    h = orig_shape[-1]
    r2d = residual_f32.contiguous().view(-1, h)
    b2d = branch.contiguous().view(-1, h)
    t = r2d.shape[0]
    dev = r2d.device
    can_ip = inplace_res and r2d.dtype == torch.float32 and r2d.data_ptr() == residual_f32.data_ptr()
    out_res = r2d if can_ip else torch.empty((t, h), dtype=torch.float32, device=dev)
    out_x = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
    cuda_mod = (
        norms_rt.get(dev)
        if (
            norms_rt is not None
            and h == 8192
            and r2d.dtype == torch.float32
            and b2d.dtype == torch.bfloat16
            and post_norm_weight.dtype == torch.float32
            and alpha.dtype == torch.float32
            and beta.dtype == torch.float32
            and next_norm_weight.dtype == torch.float32
        )
        else None
    )
    if mega_dest is not None:
        mxq, mxsf, tok_lo, tok_hi = mega_dest
        if t > 0:
            if (
                cuda_mod is not None
                and mxq.is_contiguous()
                and mxsf.is_contiguous()
                and mxq.stride(0) == 8192
                and mxsf.stride(0) == 256
            ):
                cuda_mod.launch_rn1_mega(
                    r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
                    next_norm_weight.contiguous(), out_res, out_x, mxq, mxsf,
                    int(tok_lo), int(tok_hi), float(eps),
                )
            else:
                warps = 32 if t <= 144 else 8
                _ergo_sandwich_mxfp8_mega_kernel[(t,)](
                    r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
                    next_norm_weight.contiguous(), out_res, out_x, mxq, mxsf,
                    r2d.stride(0), b2d.stride(0), out_res.stride(0), out_x.stride(0),
                    mxq.stride(0), mxsf.stride(0), int(tok_lo), int(tok_hi),
                    EPS=eps, H=h, num_warps=warps, enable_fp_fusion=True,
                )
        return out_res.view(orig_shape), out_x.view(orig_shape), mxq, mxsf
    out_xq = torch.empty((t, h), dtype=torch.float8_e4m3fn, device=dev)
    out_xsf = torch.empty((t, h // 32), dtype=torch.uint8, device=dev)
    if t == 0:
        return out_res.view(orig_shape), out_x.view(orig_shape), out_xq, out_xsf
    if cuda_mod is not None:
        cuda_mod.launch_rn1_full(
            r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
            next_norm_weight.contiguous(), out_res, out_x, out_xq, out_xsf,
            float(eps),
        )
        return out_res.view(orig_shape), out_x.view(orig_shape), out_xq, out_xsf
    warps = 32 if t <= 144 else 8
    _ergo_sandwich_mxfp8_kernel[(t,)](
        r2d, b2d, post_norm_weight.contiguous(), alpha.contiguous(), beta.contiguous(),
        next_norm_weight.contiguous(), out_res, out_x, out_xq, out_xsf,
        r2d.stride(0), b2d.stride(0), out_res.stride(0), out_x.stride(0), out_xq.stride(0), out_xsf.stride(0),
        EPS=eps, H=h, num_warps=warps, enable_fp_fusion=True,
    )
    return out_res.view(orig_shape), out_x.view(orig_shape), out_xq, out_xsf


@triton.jit
def _swa512_commit_all_layers_kernel(
    kr_ptrs,          # [L] int64 device pointers to k_ring [S, W, 1, HD] bf16
    vr_ptrs,          # [L] int64 device pointers to v_ring [S, W, 1, HD] bf16
    vk_ptrs,          # [L] int64 device pointers to verify_k [cap_B, D, 1, HD] bf16
    vv_ptrs,          # [L] int64 device pointers to verify_v [cap_B, D, 1, HD] bf16
    slot_ids_ptr,     # [B] int64
    pos_ids_ptr,      # [B] int64
    steps_ptr,        # [B] int64 (inclusive max accepted step 0..D-1)
    stride_krs,
    stride_krw,
    stride_vkb,
    stride_vks,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Single-launch batched commit of accepted verify K/V across all L local SWA-512 layers."""
    layer_i = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    s = tl.program_id(2).to(tl.int64)

    slot = tl.load(slot_ids_ptr + b).to(tl.int64)
    max_s = tl.load(steps_ptr + b).to(tl.int64)
    if slot <= 0 or s > max_s:
        return

    start_pos = tl.load(pos_ids_ptr + b).to(tl.int64)
    w_idx = (start_pos + s) % WINDOW
    d_offs = tl.arange(0, HEAD_DIM)

    kr = tl.load(kr_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))
    vr = tl.load(vr_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))
    vk = tl.load(vk_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))
    vv = tl.load(vv_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))

    src_off = b * stride_vkb + s * stride_vks + d_offs
    dst_off = slot * stride_krs + w_idx * stride_krw + d_offs
    tl.store(kr + dst_off, tl.load(vk + src_off))
    tl.store(vr + dst_off, tl.load(vv + src_off))


def swa_ring_commit_all(
    kr_ptrs: torch.Tensor,
    vr_ptrs: torch.Tensor,
    vk_ptrs: torch.Tensor,
    vv_ptrs: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    commit_steps: torch.Tensor,
    *,
    num_layers: int,
    d_steps: int,
    stride_krs: int,
    stride_krw: int,
    stride_vkb: int,
    stride_vks: int,
    window: int = 512,
    head_dim: int = 128,
) -> None:
    """Commit accepted verify tokens for all local SWA layers in 1 single Triton launch."""
    b = int(commit_steps.shape[0])
    if b == 0 or d_steps == 0 or num_layers == 0:
        return
    _swa512_commit_all_layers_kernel[(num_layers, b, d_steps)](
        kr_ptrs, vr_ptrs, vk_ptrs, vv_ptrs,
        slot_ids, pos_ids, commit_steps,
        stride_krs, stride_krw, stride_vkb, stride_vks,
        WINDOW=window, HEAD_DIM=head_dim, num_warps=4,
    )


@triton.jit
def _swa512_track_snapshot_all_layers_kernel(
    kr_ptrs,          # [L] int64 device pointers to k_ring [S, W, 1, HD] bf16
    vr_ptrs,          # [L] int64 device pointers to v_ring [S, W, 1, HD] bf16
    vk_ptrs,          # [L] int64 device pointers to verify_k [cap_B, D, 1, HD] bf16
    vv_ptrs,          # [L] int64 device pointers to verify_v [cap_B, D, 1, HD] bf16
    lanes_ptr,        # [P] int64
    src_slots_ptr,    # [P] int64 (1-based)
    dst_slots_ptr,    # [P] int64 (1-based)
    pos_ids_ptr,      # [B] int64
    track_steps_ptr,  # [B] int64 (<0 means no snapshot needed)
    stride_krs,
    stride_krw,
    stride_vkb,
    stride_vks,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CHUNK_W: tl.constexpr,
):
    """Zero-host-sync race-free GPU Radix-Cache decode track snapshot across all L SWA-512 layers."""
    layer_i = tl.program_id(0).to(tl.int64)
    pair_i = tl.program_id(1).to(tl.int64)
    w_blk = tl.program_id(2).to(tl.int64)

    lane = tl.load(lanes_ptr + pair_i).to(tl.int64)
    ts = tl.load(track_steps_ptr + lane).to(tl.int64)
    if ts < 0:
        return

    src_slot = tl.load(src_slots_ptr + pair_i).to(tl.int64)
    dst_slot = tl.load(dst_slots_ptr + pair_i).to(tl.int64)
    if dst_slot <= 0:
        return
    start_pos = tl.load(pos_ids_ptr + lane).to(tl.int64)
    sp_mod = start_pos % WINDOW
    d_offs = tl.arange(0, HEAD_DIM)

    kr = tl.load(kr_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))
    vr = tl.load(vr_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))
    vk = tl.load(vk_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))
    vv = tl.load(vv_ptrs + layer_i).to(tl.pointer_type(tl.bfloat16))

    w0 = w_blk * CHUNK_W
    for wi_off in tl.static_range(CHUNK_W):
        wi = w0 + wi_off
        if wi < WINDOW:
            s_rel = (wi - sp_mod + WINDOW) % WINDOW
            dst_off = dst_slot * stride_krs + wi * stride_krw + d_offs
            if s_rel <= ts:
                src_v_off = lane * stride_vkb + s_rel * stride_vks + d_offs
                tl.store(kr + dst_off, tl.load(vk + src_v_off))
                tl.store(vr + dst_off, tl.load(vv + src_v_off))
            elif src_slot > 0:
                src_r_off = src_slot * stride_krs + wi * stride_krw + d_offs
                tl.store(kr + dst_off, tl.load(kr + src_r_off))
                tl.store(vr + dst_off, tl.load(vr + src_r_off))


def swa_ring_track_snapshot_all(
    kr_ptrs: torch.Tensor,
    vr_ptrs: torch.Tensor,
    vk_ptrs: torch.Tensor,
    vv_ptrs: torch.Tensor,
    lanes: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    pos_ids: torch.Tensor,
    track_steps: torch.Tensor,
    *,
    num_layers: int,
    stride_krs: int,
    stride_krw: int,
    stride_vkb: int,
    stride_vks: int,
    window: int = 512,
    head_dim: int = 128,
) -> None:
    """Single-launch zero-host-sync decode track snapshot across all local SWA layers."""
    n_pairs = int(lanes.shape[0])
    if n_pairs == 0 or num_layers == 0:
        return
    chunk_w = 32
    _swa512_track_snapshot_all_layers_kernel[(num_layers, n_pairs, triton.cdiv(window, chunk_w))](
        kr_ptrs, vr_ptrs, vk_ptrs, vv_ptrs,
        lanes, src_slots, dst_slots, pos_ids, track_steps,
        stride_krs, stride_krw, stride_vkb, stride_vks,
        WINDOW=window, HEAD_DIM=head_dim, CHUNK_W=chunk_w, num_warps=4,
    )


@triton.jit
def _dspark_markov_block_max_kernel(
    base_ptr,         # [B, V] bf16
    emb_ptr,          # [B, R] bf16
    w2_ptr,           # [V, R] bf16
    part_val_ptr,     # [B, NUM_VBLKS] fp32
    part_idx_ptr,     # [B, NUM_VBLKS] int32
    stride_bb,
    stride_eb,
    stride_w2v,
    V: tl.constexpr,
    R: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_VBLKS: tl.constexpr,
):
    """Fused single-pass vocab tile dot + base_logits add + argmax (zero [B, V] bias write)."""
    b = tl.program_id(0).to(tl.int64)
    vb = tl.program_id(1).to(tl.int64)
    v_offs = vb * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < V

    acc = tl.load(base_ptr + b * stride_bb + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
    for r0 in tl.static_range(0, R, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        e = tl.load(emb_ptr + b * stride_eb + r_offs).to(tl.float32)
        w = tl.load(w2_ptr + v_offs[:, None] * stride_w2v + r_offs[None, :], mask=v_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(w * e[None, :], axis=1)

    acc = tl.where(v_mask, acc, -float("inf"))
    best_val, best_local = tl.max(acc, axis=0, return_indices=True)
    tl.store(part_val_ptr + b * NUM_VBLKS + vb, best_val)
    tl.store(part_idx_ptr + b * NUM_VBLKS + vb, (vb * BLOCK_V + best_local).to(tl.int32))


@triton.jit
def _dspark_markov_tc_block_max_kernel(
    base_ptr,         # [B, V] bf16
    emb_ptr,          # [B, R] bf16
    w2_ptr,           # [V, R] bf16
    part_val_ptr,     # [B, NUM_VBLKS] fp32
    part_idx_ptr,     # [B, NUM_VBLKS] int32
    stride_bb,
    stride_eb,
    stride_w2v,
    B,
    V: tl.constexpr,
    R: tl.constexpr,
    B_PAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_VBLKS: tl.constexpr,
):
    """Tensor-Core shared-W2 Markov block max: loads w2_shard ONCE per B_PAD tile (up to 64x less HBM!)."""
    vb = tl.program_id(0).to(tl.int64)
    bb = tl.program_id(1).to(tl.int64)
    v_offs = vb * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < V
    b_offs = bb * B_PAD + tl.arange(0, B_PAD)
    b_mask = b_offs < B

    acc = tl.load(
        base_ptr + b_offs[None, :].to(tl.int64) * stride_bb + v_offs[:, None],
        mask=v_mask[:, None] & b_mask[None, :],
        other=-float("inf"),
    ).to(tl.float32)

    for r0 in tl.static_range(0, R, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        w = tl.load(
            w2_ptr + v_offs[:, None] * stride_w2v + r_offs[None, :],
            mask=v_mask[:, None],
            other=0.0,
        )
        e = tl.load(
            emb_ptr + b_offs[None, :].to(tl.int64) * stride_eb + r_offs[:, None],
            mask=b_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(w, e, acc)

    acc = tl.where(v_mask[:, None], acc, -float("inf"))
    best_vals, best_locals = tl.max(acc, axis=0, return_indices=True)
    tl.store(part_val_ptr + b_offs.to(tl.int64) * NUM_VBLKS + vb, best_vals, mask=b_mask)
    tl.store(part_idx_ptr + b_offs.to(tl.int64) * NUM_VBLKS + vb, (vb * BLOCK_V + best_locals).to(tl.int32), mask=b_mask)


@triton.jit
def _dspark_markov_reduce_max_kernel(
    part_val_ptr,     # [B, NUM_VBLKS] fp32
    part_idx_ptr,     # [B, NUM_VBLKS] int32
    out_val_ptr,      # [B] fp32
    out_idx_ptr,      # [B] int32
    lm_offset,
    NUM_VBLKS: tl.constexpr,
    N_PAD: tl.constexpr,
):
    """Single-warp reduction of vocab tile maxima -> (max_val fp32, global_max_idx int32)."""
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_PAD)
    mask = offs < NUM_VBLKS
    vals = tl.load(part_val_ptr + b * NUM_VBLKS + offs, mask=mask, other=-float("inf"))
    best_val, best_pos = tl.max(vals, axis=0, return_indices=True)
    best_idx = tl.load(part_idx_ptr + b * NUM_VBLKS + best_pos)
    tl.store(out_val_ptr + b, best_val)
    tl.store(out_idx_ptr + b, best_idx + lm_offset)


class DSparkMarkovScratch:
    """Per-instance scratch buffers for CUDA-Graph-safe fused DSpark Markov argmax."""

    def __init__(self) -> None:
        self._bufs: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get(
        self, device: torch.device, b: int, num_vblks: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, num_vblks)
        cached = self._bufs.get(key)
        if cached is not None and int(cached[0].shape[0]) >= b:
            pv, pi, ov, oi = cached
            return pv[:b], pi[:b], ov[:b], oi[:b]
        with torch.inference_mode(False):
            pv = torch.empty((b, num_vblks), dtype=torch.float32, device=device)
            pi = torch.empty((b, num_vblks), dtype=torch.int32, device=device)
            ov = torch.empty((b,), dtype=torch.float32, device=device)
            oi = torch.empty((b,), dtype=torch.int32, device=device)
        self._bufs[key] = (pv, pi, ov, oi)
        return pv, pi, ov, oi

    def clear(self) -> None:
        self._bufs.clear()


_DEFAULT_MARKOV_SCRATCH = DSparkMarkovScratch()

try:
    from triton.experimental import gluon as _gluon
    from triton.experimental.gluon import language as _gl
    from triton.experimental.gluon.language._layouts import BlockedLayout as _BlockedLayout
    from triton.experimental.gluon.language._layouts import SliceLayout as _SliceLayout
    from triton.language.extra.cuda import gdc_launch_dependents as _mk_gdc_launch
    from triton.language.extra.cuda import gdc_wait as _mk_gdc_wait
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor

    _HAS_SM103_MARKOV_V2 = True
except Exception:
    _HAS_SM103_MARKOV_V2 = False

if _HAS_SM103_MARKOV_V2:

    @_gluon.jit
    def _dspark_markov_gemv_sm103(
        base,
        emb,
        weight,
        pv,
        pi,
        SW: _gl.constexpr,
        WK: _gl.constexpr,
        EK: _gl.constexpr,
        N: _gl.constexpr,
    ):
        """Gluon BlockedLayout B=1 Markov GEMV + argmax with PDL."""
        layout: _gl.constexpr = _BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
        tile = _gl.program_id(0)
        v = tile * N + _gl.arange(0, N, layout=_gl.constexpr(_SliceLayout(1, layout)))
        k = _gl.arange(0, 256, layout=_gl.constexpr(_SliceLayout(0, layout)))
        w = _gl.load(weight + v[:, None] * SW + k[None, :] * WK)
        e = _gl.load(emb + k * EK)
        _gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; mov.u32 $0, 0;",
            constraints="=r",
            args=[],
            dtype=_gl.int32,
            is_pure=False,
            pack=1,
        )
        scores = _gl.sum(w.to(_gl.float32) * e[None, :].to(_gl.float32), 1)
        scores += _gl.load(base + v).to(_gl.float32)
        value = _gl.max(scores, 0)
        index = _gl.min(_gl.where(scores == value, v, 32768), 0)
        _gl.store(pv + tile, value)
        _gl.store(pi + tile, index)

    @_gluon.jit
    def _dspark_markov_gemv_embed_sm103(
        base,
        prev_tok,
        w1,
        weight,
        pv,
        pi,
        SW1: _gl.constexpr,
        SW: _gl.constexpr,
        WK: _gl.constexpr,
        N: _gl.constexpr,
    ):
        """Gluon BlockedLayout B=1 Markov GEMV + fused w1[prev_tok] lookup + argmax with PDL."""
        layout: _gl.constexpr = _BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
        tile = _gl.program_id(0)
        v = tile * N + _gl.arange(0, N, layout=_gl.constexpr(_SliceLayout(1, layout)))
        k = _gl.arange(0, 256, layout=_gl.constexpr(_SliceLayout(0, layout)))
        tok = _gl.load(prev_tok).to(_gl.int64)
        w = _gl.load(weight + v[:, None] * SW + k[None, :] * WK)
        e = _gl.load(w1 + tok * SW1 + k)
        _gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; mov.u32 $0, 0;",
            constraints="=r",
            args=[],
            dtype=_gl.int32,
            is_pure=False,
            pack=1,
        )
        scores = _gl.sum(w.to(_gl.float32) * e[None, :].to(_gl.float32), 1)
        scores += _gl.load(base + v).to(_gl.float32)
        value = _gl.max(scores, 0)
        index = _gl.min(_gl.where(scores == value, v, 32768), 0)
        _gl.store(pv + tile, value)
        _gl.store(pi + tile, index)

    @triton.jit
    def _dspark_markov_load_tile(
        src,
        row,
        col,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
        HEIGHT,
        SPEC: tl.constexpr,
    ):
        if SPEC[0]:
            return src.load([row, col])
        else:
            r = row + tl.arange(0, ROWS)
            c = col + tl.arange(0, COLS)
            return tl.load(
                src + r[:, None].to(tl.int64) * SPEC[1] + c[None, :] * SPEC[2],
                mask=r[:, None] < HEIGHT,
                other=0,
            )

    @triton.jit
    def _dspark_markov_tc_sm103(
        base,
        emb,
        weight,
        pv,
        pi,
        B,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BL: tl.constexpr,
        E: tl.constexpr,
        W: tl.constexpr,
        BIAS_FIRST: tl.constexpr,
        TILE_MAJOR: tl.constexpr,
        PDL: tl.constexpr,
    ):
        """TMA + Tensor Core fused Markov step + argmax with PDL."""
        tile = tl.program_id(0)
        group = tl.program_id(1)
        if BIAS_FIRST:
            scores = _dspark_markov_load_tile(base, group * M, tile * N, M, N, B, BL).to(tl.float32)
        else:
            scores = tl.full((M, N), 0, tl.float32)
        for off in tl.static_range(0, 256, K):
            w = _dspark_markov_load_tile(weight, tile * N, off, N, K, 32768, W)
            e = _dspark_markov_load_tile(emb, group * M, off, M, K, B, E)
            scores = tl.dot(e, tl.trans(w), scores)
        if PDL:
            _mk_gdc_launch()
        if not BIAS_FIRST:
            scores += _dspark_markov_load_tile(base, group * M, tile * N, M, N, B, BL).to(tl.float32)
        value = tl.max(scores, 1)
        v = tile * N + tl.arange(0, N)
        index = tl.min(tl.where(scores == value[:, None], v[None, :], 32768), 1)
        if TILE_MAJOR:
            out = (group * (32768 // N) + tile) * M + tl.arange(0, M)
        else:
            out = (group * M + tl.arange(0, M)) * (32768 // N) + tile
        mask = group * M + tl.arange(0, M) < B
        tl.store(pv + out, value, mask=mask)
        tl.store(pi + out, index, mask=mask)

    @triton.jit
    def _dspark_markov_tc_embed_sm103(
        base,
        prev_tok,
        w1,
        weight,
        pv,
        pi,
        B,
        SW1,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BL: tl.constexpr,
        W: tl.constexpr,
        BIAS_FIRST: tl.constexpr,
        TILE_MAJOR: tl.constexpr,
        PDL: tl.constexpr,
    ):
        """Zero-spill SM103 TMA + Tensor Core Markov step + fused w1[prev_tok] lookup + argmax with PDL."""
        tile = tl.program_id(0)
        group = tl.program_id(1)
        row_ids = group * M + tl.arange(0, M)
        row_mask = row_ids < B
        toks = tl.load(prev_tok + row_ids, mask=row_mask, other=0).to(tl.int64)
        if BIAS_FIRST:
            scores = _dspark_markov_load_tile(base, group * M, tile * N, M, N, B, BL).to(tl.float32)
        else:
            scores = tl.full((M, N), 0, tl.float32)
        for off in tl.static_range(0, 256, K):
            w = _dspark_markov_load_tile(weight, tile * N, off, N, K, 32768, W)
            k_ids = off + tl.arange(0, K)
            e = tl.load(w1 + toks[:, None] * SW1 + k_ids[None, :], mask=row_mask[:, None], other=0)
            scores = tl.dot(e, tl.trans(w), scores)
        if PDL:
            _mk_gdc_launch()
        if not BIAS_FIRST:
            scores += _dspark_markov_load_tile(base, group * M, tile * N, M, N, B, BL).to(tl.float32)
        value = tl.max(scores, 1)
        v = tile * N + tl.arange(0, N)
        index = tl.min(tl.where(scores == value[:, None], v[None, :], 32768), 1)
        if TILE_MAJOR:
            out = (group * (32768 // N) + tile) * M + tl.arange(0, M)
        else:
            out = row_ids * (32768 // N) + tile
        tl.store(pv + out, value, mask=row_mask)
        tl.store(pi + out, index, mask=row_mask)

    @triton.jit
    def _dspark_markov_finish_sm103(
        pv,
        pi,
        ov,
        oi,
        offset,
        TILES: tl.constexpr,
        M: tl.constexpr,
        ROWS: tl.constexpr,
        TILE_MAJOR: tl.constexpr,
        PDL: tl.constexpr,
    ):
        b = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        tile = tl.arange(0, TILES)
        if TILE_MAJOR:
            t = ((b // M)[:, None] * TILES + tile[None, :]) * M + (b % M)[:, None]
        else:
            t = b[:, None] * TILES + tile[None, :]
        if PDL:
            _mk_gdc_wait()
        vals = tl.load(pv + t)
        idx = tl.load(pi + t)
        best = tl.max(vals, 1)
        first = tl.min(tl.where(vals == best[:, None], idx, 32768), 1)
        tl.store(ov + b, best)
        tl.store(oi + b, first + offset)


def _markov_operand(tensor: torch.Tensor, rows: int, cols: int, use_tma: bool = True) -> tuple[Any, tuple[bool, int, int]]:
    sr, sc = int(tensor.stride(0)), int(tensor.stride(1))
    aligned = bool(use_tma and (tensor.data_ptr() & 15) == 0 and (sr & 7) == 0 and sc == 1)
    source: Any = (
        _TensorDescriptor(tensor, list(tensor.shape), list(tensor.stride()), [rows, cols])
        if aligned
        else tensor
    )
    return source, (aligned, sr, sc)


def dspark_markov_local_max(
    base_logits: torch.Tensor,
    prev_emb: torch.Tensor | None,
    w2_shard: torch.Tensor,
    lm_head_offset: int,
    *,
    scratch: DSparkMarkovScratch | None = None,
    prev_tok: torch.Tensor | None = None,
    w1: torch.Tensor | None = None,
    return_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass ``argmax_v(base_logits[b, v] + w2_shard[v] @ prev_emb[b])`` -> ``(vals fp32, global_idx int32)``."""
    b, v = base_logits.shape
    r = int(w2_shard.shape[1]) if prev_emb is None else int(prev_emb.shape[1])
    sc = _DEFAULT_MARKOV_SCRATCH if scratch is None else scratch
    bl_c = base_logits if base_logits.stride(1) == 1 else base_logits.contiguous()
    w2_c = w2_shard if w2_shard.stride(1) == 1 else w2_shard.contiguous()

    # SM103 Gluon B=1 GEMV (with fused w1 lookup) + TMA/TC + Blackwell PDL
    if (
        _HAS_SM103_MARKOV_V2
        and v == 32768
        and r == 256
        and b >= 1
        and bl_c.is_cuda
        and torch.cuda.get_device_capability(bl_c.device)[0] >= 10
        and os.environ.get("RSINFER_DISABLE_SM103_MARKOV_V2", "0") != "1"
    ):
        tile_major = False
        pdl = True
        if b == 1:
            m, n = 1, 128
            tiles = v // n
            pv, pi, ov, oi = sc.get(bl_c.device, b, tiles)
            if prev_tok is not None and w1 is not None and w1.stride(1) == 1:
                _dspark_markov_gemv_embed_sm103[(tiles,)](
                    bl_c,
                    prev_tok,
                    w1,
                    w2_c,
                    pv,
                    pi,
                    w1.stride(0),
                    w2_c.stride(0),
                    w2_c.stride(1),
                    n,
                    num_warps=8,
                )
            else:
                if prev_emb is None:
                    assert prev_tok is not None and w1 is not None
                    prev_emb = torch.nn.functional.embedding(prev_tok, w1)
                eb_c = prev_emb if prev_emb.stride(1) == 1 else prev_emb.contiguous()
                _dspark_markov_gemv_sm103[(tiles,)](
                    bl_c,
                    eb_c,
                    w2_c,
                    pv,
                    pi,
                    w2_c.stride(0),
                    w2_c.stride(1),
                    eb_c.stride(1),
                    n,
                    num_warps=8,
                )
        else:
            # Zero-spill pipelined SM103 tiling (empirically 2.4x faster: 75 -> 31 us at B=64/128/256):
            # B>=256: (M=128, N=128, K=128, warps=8, stages=2); B<256: (M<=64, N=128, K=256, warps=4, stages=2).
            if b >= 256:
                m, n, k, nw = 128, 128, 128, 8
            else:
                m = min(64, max(16, triton.next_power_of_2(b)))
                n, k, nw = 128, 256, 4
            tiles = v // n
            pv, pi, ov, oi = sc.get(bl_c.device, b, tiles)
            base_op, base_spec = _markov_operand(bl_c, m, n, use_tma=(b != 16))
            w_op, w_spec = _markov_operand(w2_c, n, k)
            if prev_emb is None and prev_tok is not None and w1 is not None and prev_tok.is_contiguous() and w1.stride(1) == 1:
                _dspark_markov_tc_embed_sm103[(tiles, triton.cdiv(b, m))](
                    base_op,
                    prev_tok,
                    w1,
                    w_op,
                    pv,
                    pi,
                    b,
                    w1.stride(0),
                    m,
                    n,
                    k,
                    base_spec,
                    w_spec,
                    True,
                    tile_major,
                    pdl,
                    num_warps=nw,
                    num_stages=2,
                )
            else:
                if prev_emb is None:
                    assert prev_tok is not None and w1 is not None
                    prev_emb = torch.nn.functional.embedding(prev_tok, w1)
                eb_c = prev_emb if prev_emb.stride(1) == 1 else prev_emb.contiguous()
                emb_op, emb_spec = _markov_operand(eb_c, m, k)
                _dspark_markov_tc_sm103[(tiles, triton.cdiv(b, m))](
                    base_op,
                    emb_op,
                    w_op,
                    pv,
                    pi,
                    b,
                    m,
                    n,
                    k,
                    base_spec,
                    emb_spec,
                    w_spec,
                    True,
                    tile_major,
                    pdl,
                    num_warps=nw,
                    num_stages=2,
                )
        if return_partials:
            return pv, pi
        rows = 4 if tile_major else 1
        _dspark_markov_finish_sm103[(b // rows,)](
            pv,
            pi,
            ov,
            oi,
            int(lm_head_offset),
            tiles,
            m,
            rows,
            tile_major,
            pdl,
            num_warps=4,
            launch_pdl=pdl,
        )
        return ov, oi

    if prev_emb is None:
        assert prev_tok is not None and w1 is not None
        prev_emb = torch.nn.functional.embedding(prev_tok, w1)
    eb_c = prev_emb if prev_emb.stride(1) == 1 else prev_emb.contiguous()

    block_v = 256
    block_r = 64 if r % 64 == 0 else 32
    num_vblks = triton.cdiv(v, block_v)
    n_pad = triton.next_power_of_2(num_vblks)
    pv, pi, ov, oi = sc.get(bl_c.device, b, num_vblks)
    if b >= 2 and r % 64 == 0:
        b_pad = 64 if b > 64 else max(16, triton.next_power_of_2(b))
        _dspark_markov_tc_block_max_kernel[(num_vblks, triton.cdiv(b, b_pad))](
            bl_c, eb_c, w2_c, pv, pi,
            bl_c.stride(0), eb_c.stride(0), w2_c.stride(0),
            b, V=v, R=r, B_PAD=b_pad, BLOCK_V=block_v, BLOCK_R=64, NUM_VBLKS=num_vblks,
            num_warps=4, num_stages=2,
        )
    else:
        _dspark_markov_block_max_kernel[(b, num_vblks)](
            bl_c, eb_c, w2_c, pv, pi,
            bl_c.stride(0), eb_c.stride(0), w2_c.stride(0),
            V=v, R=r, BLOCK_V=block_v, BLOCK_R=block_r, NUM_VBLKS=num_vblks,
            num_warps=4,
        )
    _dspark_markov_reduce_max_kernel[(b,)](
        pv, pi, ov, oi, int(lm_head_offset),
        NUM_VBLKS=num_vblks, N_PAD=n_pad, num_warps=1,
    )
    return ov, oi


@triton.jit
def _moe_router_gemm_splitk_kernel(
    x_ptr,            # [T, H] bf16
    g_ptr,            # [H, E] bf16
    out_ptr,          # [SPLIT_K, T, E] fp32
    T,
    H: tl.constexpr,
    E: tl.constexpr,
    stride_xm,
    stride_gk,
    stride_ok,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """BF16 Tensor Core router GEMM accumulating directly to FP32 (zero FP32 cast of x/gate_kernel)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)

    k_chunk: tl.constexpr = H // SPLIT_K
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < T
    n_mask = n_offs < E

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_start = pid_k * k_chunk
    for k_rel in range(0, k_chunk, BLOCK_K):
        k_offs = k_start + k_rel + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(g_ptr + k_offs[:, None] * stride_gk + n_offs[None, :], mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32)

    tl.store(
        out_ptr + pid_k * stride_ok + m_offs[:, None] * stride_om + n_offs[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _ergo_moe_route_topk_kernel(
    part_ptr,         # [SPLIT_K, T, E] fp32
    bias_ptr,         # [E] fp32
    out_idx_ptr,      # [T, TOP_K] int64
    out_w_ptr,        # [T, TOP_K] fp32
    stride_pk,
    stride_pt,
    stride_oi,
    stride_ow,
    valid_t,
    scale,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Fused Split-K reduce + FP32 sigmoid + bias + 1-warp gather Top-K + renorm * scale (1 CTA/token)."""
    t = tl.program_id(0).to(tl.int64)
    k_offs = tl.arange(0, TOP_K)
    if t >= valid_t:
        tl.store(out_idx_ptr + t * stride_oi + k_offs, tl.full((TOP_K,), -1, dtype=tl.int64))
        tl.store(out_w_ptr + t * stride_ow + k_offs, tl.zeros((TOP_K,), dtype=tl.float32))
        return
    e_offs = tl.arange(0, E_PAD)
    e_mask = e_offs < E

    logits = tl.zeros((E_PAD,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        logits += tl.load(part_ptr + sk * stride_pk + t * stride_pt + e_offs, mask=e_mask, other=0.0)

    scores = tl.sigmoid(logits)
    bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
    work = tl.where(e_mask, scores + bias, -float("inf"))

    ids = tl.zeros((TOP_K,), dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        _, best_e = tl.max(work, axis=0, return_indices=True)
        ids = tl.where(k_offs == k, best_e, ids)
        work = tl.where(e_offs == best_e, -float("inf"), work)

    picked = tl.gather(scores, ids, axis=0)
    weights = (picked / (tl.sum(picked, axis=0) + 1e-20)) * scale
    tl.store(out_idx_ptr + t * stride_oi + k_offs, ids.to(tl.int64))
    tl.store(out_w_ptr + t * stride_ow + k_offs, weights)


def moe_route_triton(
    x: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    *,
    out_idx: torch.Tensor | None = None,
    out_w: torch.Tensor | None = None,
    pad_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16->FP32 Tensor Core router GEMM + deterministic 1-warp sigmoid/bias Top-K routing."""
    t, h = x.shape
    e = int(gate_kernel.shape[1])
    dev = x.device
    total_rows = int(pad_rows) if pad_rows is not None else t
    oi = out_idx if out_idx is not None else torch.empty((total_rows, top_k), dtype=torch.int64, device=dev)
    ow = out_w if out_w is not None else torch.empty((total_rows, top_k), dtype=torch.float32, device=dev)
    if total_rows == 0:
        return oi, ow
    if t == 0:
        oi[:total_rows].fill_(-1)
        ow[:total_rows].zero_()
        return oi, ow
    xc = x.contiguous()
    gc = gate_kernel.contiguous()
    bc = router_bias.contiguous()
    if h == 8192 and e == 256 and t >= 256:
        split_k = 1
        part = torch.mm(xc, gc, out_dtype=torch.float32).unsqueeze(0)
    else:
        if t <= 5 and h == 8192 and e == 256:
            split_k, block_m, block_n, block_k, warps_g = 16, 16, 32, 128, 4
        elif t <= 512 and h % 1024 == 0:
            split_k, block_m, block_n, block_k, warps_g = 8, 16, 64, 128, 4
        elif t >= 2048:
            split_k, block_m, block_n, block_k, warps_g = 1, 128, 64, 64, 8
        else:
            split_k, block_m, block_n, block_k, warps_g = 1, 64, 64, 64, 4
        part = torch.empty((split_k, t, e), dtype=torch.float32, device=dev)
        _moe_router_gemm_splitk_kernel[(triton.cdiv(t, block_m), triton.cdiv(e, block_n), split_k)](
            xc, gc, part,
            t, h, e,
            xc.stride(0), gc.stride(0), part.stride(0), part.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
            num_warps=warps_g, num_stages=3,
        )
    e_pad = triton.next_power_of_2(e)
    _ergo_moe_route_topk_kernel[(total_rows,)](
        part, bc, oi, ow,
        part.stride(0), part.stride(1), oi.stride(0), ow.stride(0),
        t, float(routed_scaling_factor),
        E=e, E_PAD=e_pad, TOP_K=top_k, SPLIT_K=split_k,
        num_warps=1 if e_pad <= 256 else 4,
    )
    return oi, ow


@triton.jit
def _relu2_inplace_kernel(
    x_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Single-pass in-place ``relu(x)^2`` activation (halves intermediate HBM traffic)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(v, 0.0)
    tl.store(x_ptr + offs, (r * r).to(x_ptr.dtype.element_ty), mask=mask)


def relu2_inplace(x: torch.Tensor) -> torch.Tensor:
    """In-place ``relu(x)^2`` on a contiguous CUDA tensor."""
    n = x.numel()
    if n > 0:
        _relu2_inplace_kernel[(triton.cdiv(n, 1024),)](x, n, BLOCK=1024, num_warps=4)
    return x


@triton.jit
def _lm_unpermute_kernel(
    src_ptr,
    dst_ptr,
    t_rows,
    tp_size,
    V_LOC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Coalesced 128B-aligned transpose of ``[tp, M, V_loc]`` -> ``[M, tp * V_loc]``."""
    row = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    blk = tl.program_id(2).to(tl.int64)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    src_off = (r * t_rows + row) * V_LOC + cols
    dst_off = (row * tp_size + r) * V_LOC + cols
    tl.store(dst_ptr + dst_off, tl.load(src_ptr + src_off))


def lm_unpermute_triton(gathered: torch.Tensor) -> torch.Tensor:
    """Coalesced Triton unpermute ``[tp, M, V_loc]`` -> ``[M, tp * V_loc]`` (2.7x faster than PyTorch transpose)."""
    tp_size, m, local_v = gathered.shape
    if m == 0 or tp_size <= 1:
        return gathered.reshape(m, tp_size * local_v)
    src = gathered.contiguous()
    if (local_v % 1024) != 0:
        return src.transpose(0, 1).reshape(m, tp_size * local_v)
    dst = torch.empty((m, tp_size * local_v), dtype=src.dtype, device=src.device)
    _lm_unpermute_kernel[(m, tp_size, local_v // 1024)](
        src, dst, m, tp_size, V_LOC=local_v, BLOCK=1024, num_warps=8
    )
    return dst
