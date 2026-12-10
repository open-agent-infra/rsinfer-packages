# type: ignore
"""SM103 Adaptive Split-K Global NoPE Verify + Blackwell TRT-LLM Gen Global Prefill.

- Verify: Fuses QK-norm, paged KV scatter into ``state.kv.paged@1``, and SM-saturating coalesced Split-K
  causal verify attention across all 16 Global NoPE layers (``Hq=8, Hkv=1, HD=128``), 100% CUDA-Graph safe.
- Prefill: Uses FlashInfer Blackwell ``trtllm-gen`` paged prefill over native ``page_size=16`` pages
  (~3.7-4.0x faster than Ampere ``fa2`` on SM103, with single-plan-per-step reuse across all 16 Global layers).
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

_LOG2E = 1.4426950408889634
_TRTLLM_WORKSPACE_BYTES = 384 * 1024 * 1024

_flashinfer: Any = None
try:
    _flashinfer = importlib.import_module("flashinfer")
except Exception:
    _flashinfer = None


@triton.jit
def _global_prepare_qkv_kernel(
    qkv_ptr,          # [B*D, 1280] bf16 (strided Q/K/V)
    stride_qkv,
    qw_ptr,           # [128] fp32
    kw_ptr,           # [128] fp32
    r2t_ptr,          # [R+1, MAX_CTX] int32
    stride_r2t,
    rows1_ptr,        # [B] int64 (1-based; 0 = padding lane)
    starts_ptr,       # [B] int64
    kp_ptr,           # [NUM_SLOTS, 128] bf16
    vp_ptr,           # [NUM_SLOTS, 128] bf16
    qn_ptr,           # [B*D, 8, 128] bf16
    D_STEPS: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fused strided QKV -> FP32 QK-norm + paged KV scatter for Global NoPE verify (zero host sync)."""
    t = tl.program_id(0).to(tl.int64)
    b = t // D_STEPS
    s = t % D_STEPS
    h = tl.arange(0, 8)
    c = tl.arange(0, 128)

    q_base = qkv_ptr + t * stride_qkv + h[:, None] * 128 + c[None, :]
    q = tl.load(q_base).to(tl.float32)
    qw = tl.load(qw_ptr + c).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1) / 128.0 + EPS)[:, None]
    q = (q * qw[None, :]).to(tl.bfloat16)
    tl.store(qn_ptr + t * 1024 + h[:, None] * 128 + c[None, :], q)

    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    if row1 > 0:
        sp = tl.load(starts_ptr + b).to(tl.int64)
        slot = tl.load(r2t_ptr + row1 * stride_r2t + (sp + s)).to(tl.int64)
        k = tl.load(qkv_ptr + t * stride_qkv + 1024 + c).to(tl.float32)
        kw = tl.load(kw_ptr + c).to(tl.float32)
        k = (k * tl.rsqrt(tl.sum(k * k, axis=0) / 128.0 + EPS) * kw).to(tl.bfloat16)
        v = tl.load(qkv_ptr + t * stride_qkv + 1152 + c)
        tl.store(kp_ptr + slot * 128 + c, k)
        tl.store(vp_ptr + slot * 128 + c, v)


@triton.jit
def _global_attend_splitk_kernel(
    qn_ptr,           # [B*D, 8, 128] bf16
    kp_ptr,           # [NUM_SLOTS, 128] bf16
    vp_ptr,           # [NUM_SLOTS, 128] bf16
    r2t_ptr,          # [R+1, MAX_CTX] int32
    stride_r2t,
    rows1_ptr,        # [B] int64
    starts_ptr,       # [B] int64
    part_ptr,         # [B, SPLITS, D*8, 128] fp32
    lse_ptr,          # [B, SPLITS, D*8] fp32
    scale_log2,
    D_STEPS: tl.constexpr,
    SPLITS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """SM-saturating coalesced Split-K causal Global NoPE verify (page-aligned bulk loop + 1-tile causal tail)."""
    b = tl.program_id(0).to(tl.int64)
    sp_id = tl.program_id(1).to(tl.int64)
    r = tl.arange(0, M)
    c = tl.arange(0, 128)
    j = tl.arange(0, N)

    row1 = tl.load(rows1_ptr + b).to(tl.int64)
    sp = tl.load(starts_ptr + b).to(tl.int64)
    length = tl.where(row1 > 0, sp + D_STEPS, 0).to(tl.int32)

    q = tl.load(qn_ptr + (b * D_STEPS * 8 + r[:, None]) * 128 + c[None, :], mask=r[:, None] < D_STEPS * 8, other=0.0)
    m = tl.full((M,), -float("inf"), tl.float32)
    l = tl.zeros((M,), tl.float32)
    a = tl.zeros((M, 128), tl.float32)

    if length > 0:
        raw_chunk = (length + SPLITS - 1) // SPLITS
        chunk = ((raw_chunk + N - 1) // N) * N
        s_lo = (sp_id * chunk).to(tl.int32)
        s_hi = tl.minimum(s_lo + chunk, length)
        r2t_row = r2t_ptr + row1 * stride_r2t

        # Fast unmasked bulk history loop: every token < min(s_hi, sp) is unconditionally valid & causal!
        sp_i32 = sp.to(tl.int32)
        fast_hi = tl.minimum(s_hi, sp_i32)
        fast_end = s_lo + ((tl.maximum(fast_hi - s_lo, 0) // N) * N)

        if PAGE_SIZE == 16:
            p_idx = tl.arange(0, N // 16)
            p_off = tl.arange(0, 16)
            for start in tl.range(s_lo, fast_end, N, num_stages=3):
                # 16x fewer req_to_token loads: each page_size=16 block is contiguous in k_pool/v_pool!
                base_slots = tl.load(r2t_row + (start + p_idx * 16).to(tl.int64)).to(tl.int64)
                slots = tl.reshape(base_slots[:, None] + p_off[None, :], (N,))
                k = tl.load(kp_ptr + slots[:, None] * 128 + c[None, :])
                v = tl.load(vp_ptr + slots[:, None] * 128 + c[None, :])
                score = tl.dot(q, tl.trans(k)) * scale_log2
                nm = tl.maximum(m, tl.max(score, axis=1))
                alpha = tl.exp2(m - nm)
                p = tl.exp2(score - nm[:, None])
                a = a * alpha[:, None]
                a = tl.dot(p.to(tl.bfloat16), v, a)
                l = l * alpha + tl.sum(p, axis=1)
                m = nm
        else:
            for start in tl.range(s_lo, fast_end, N):
                pos = start + j
                slots = tl.load(r2t_row + pos.to(tl.int64)).to(tl.int64)
                # Coalesced [N, 128] loads (256B contiguous per token slot)
                k = tl.load(kp_ptr + slots[:, None] * 128 + c[None, :])
                v = tl.load(vp_ptr + slots[:, None] * 128 + c[None, :])
                score = tl.dot(q, tl.trans(k)) * scale_log2
                nm = tl.maximum(m, tl.max(score, axis=1))
                alpha = tl.exp2(m - nm)
                p = tl.exp2(score - nm[:, None])
                a = a * alpha[:, None]
                a = tl.dot(p.to(tl.bfloat16), v, a)
                l = l * alpha + tl.sum(p, axis=1)
                m = nm

        # Tail masked/causal loop (at most 1-2 tiles)
        q_causal_lim = (sp + (r // 8) + 1).to(tl.int32)
        for start in tl.range(fast_end, s_hi, N):
            pos = start + j
            pos_valid = pos < s_hi
            slots = tl.load(r2t_row + pos.to(tl.int64), mask=pos_valid, other=0).to(tl.int64)
            k = tl.load(kp_ptr + slots[:, None] * 128 + c[None, :], mask=pos_valid[:, None], other=0.0)
            v = tl.load(vp_ptr + slots[:, None] * 128 + c[None, :], mask=pos_valid[:, None], other=0.0)
            score = tl.dot(q, tl.trans(k)) * scale_log2
            causal_ok = pos_valid[None, :] & (pos[None, :] < q_causal_lim[:, None])
            score = tl.where(causal_ok, score, -float("inf"))
            nm = tl.maximum(m, tl.max(score, axis=1))
            nm_safe = tl.where(nm == -float("inf"), 0.0, nm)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - nm_safe))
            p = tl.where(causal_ok, tl.exp2(score - nm_safe[:, None]), 0.0)
            a = a * alpha[:, None]
            a = tl.dot(p.to(tl.bfloat16), v, a)
            l = l * alpha + tl.sum(p, axis=1)
            m = nm

    base = (b * SPLITS + sp_id) * (D_STEPS * 8)
    has_val = l > 0.0
    safe_l = tl.where(has_val, l, 1.0)
    tl.store(
        part_ptr + (base + r[:, None]) * 128 + c[None, :],
        tl.where(has_val[:, None], a / safe_l[:, None], 0.0),
        mask=r[:, None] < D_STEPS * 8,
    )
    tl.store(
        lse_ptr + base + r,
        tl.where(has_val, m + tl.log2(safe_l), -float("inf")),
        mask=r < D_STEPS * 8,
    )


@triton.jit
def _global_combine_splitk_kernel(
    part_ptr,         # [B, SPLITS, D*8, 128] fp32
    lse_ptr,          # [B, SPLITS, D*8] fp32
    out_ptr,          # [B*D, 8, 128] bf16
    D_STEPS: tl.constexpr,
    SPLITS: tl.constexpr,
    S_PAD: tl.constexpr,
    C_BLK: tl.constexpr,
):
    """Single-warp base-2 LSE reduction across Split-K partitions."""
    b = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2).to(tl.int64) * C_BLK + tl.arange(0, C_BLK)
    s = tl.arange(0, S_PAD)
    idx = (b * SPLITS + s) * (D_STEPS * 8) + r
    ls = tl.load(lse_ptr + idx, mask=s < SPLITS, other=-float("inf"))
    m_max = tl.max(ls, axis=0)
    w = tl.where(ls == -float("inf"), 0.0, tl.exp2(ls - m_max))
    w_sum = tl.sum(w, axis=0)
    a = tl.load(part_ptr + idx[:, None] * 128 + c[None, :], mask=s[:, None] < SPLITS, other=0.0)
    v = tl.where(w_sum > 0.0, tl.sum(a * w[:, None], axis=0) / tl.maximum(w_sum, 1.0e-30), 0.0)
    tl.store(out_ptr + (b * D_STEPS * 8 + r) * 128 + c, v.to(tl.bfloat16))


@triton.jit
def _store_paged_kv_prefill_kernel(
    k_ptr,          # [T, Hkv, HD]
    v_ptr,          # [T, Hkv, HD]
    kp_ptr,         # [NUM_SLOTS, Hkv, HD]
    vp_ptr,         # [NUM_SLOTS, Hkv, HD]
    loc_ptr,        # [T] int64
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_kps, stride_kph,
    stride_vps, stride_vph,
    HEAD_DIM: tl.constexpr,
):
    """Single-launch fused K+V paged cache scatter for prefill tokens."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slot = tl.load(loc_ptr + t).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    kv = tl.load(k_ptr + t * stride_kt + h * stride_kh + d)
    vv = tl.load(v_ptr + t * stride_vt + h * stride_vh + d)
    tl.store(kp_ptr + slot * stride_kps + h * stride_kph + d, kv)
    tl.store(vp_ptr + slot * stride_vps + h * stride_vph + d, vv)


class GlobalVerifyScratch:
    """Per-instance scratch buffers for CUDA-Graph-safe Packed TRT-LLM, SM103 TMEM, and Split-K Global NoPE verify."""

    def __init__(self) -> None:
        self._bufs: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._tmem_bufs: dict[tuple[Any, ...], tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]] = {}
        self._packed_q: dict[torch.device, torch.Tensor] = {}
        self._packed_pages: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._packed_ws: dict[torch.device, torch.Tensor] = {}
        self._packed_counters: dict[torch.device, torch.Tensor] = {}
        self._single_pdl: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._native_mod: Any = None
        self._native_handles: dict[torch.device, tuple[int, int]] = {}
        self._native_tried: bool = False

    def get_native_fmha(self, device: torch.device) -> tuple[Any, int, int] | None:
        """Return ``(mod, handle, sm_count)`` for direct C++/TVM-FFI TllmGenFmhaRunner."""
        cached = self._native_handles.get(device)
        if cached is not None and self._native_mod is not None:
            return self._native_mod, cached[0], cached[1]
        if not self._native_tried:
            self._native_tried = True
            from kernels.ergo_gpu import sm103_global_tmem

            with torch.cuda.device(device):
                self._native_mod = sm103_global_tmem.load_native_fmha_launcher()
        if self._native_mod is None:
            return None
        with torch.cuda.device(device):
            hdl = int(self._native_mod.create_runner())
            sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self._native_handles[device] = (hdl, sm)
        return self._native_mod, hdl, sm

    def get(
        self, device: torch.device, b: int, d_steps: int, splits: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, b, d_steps, splits)
        cached = self._bufs.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            qn = torch.empty((b * d_steps, 8, 128), dtype=torch.bfloat16, device=device)
            part = torch.empty((b, splits, d_steps * 8, 128), dtype=torch.float32, device=device)
            lse = torch.empty((b, splits, d_steps * 8), dtype=torch.float32, device=device)
        self._bufs[key] = (qn, part, lse)
        return qn, part, lse

    def get_tmem(
        self, device: torch.device, b: int, d_steps: int, splits: int, fused: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        key = (device, b, d_steps, splits, fused)
        cached = self._tmem_bufs.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            q = None if fused else torch.empty((b * d_steps * 8, 128), dtype=torch.bfloat16, device=device)
            if splits > 1:
                part = torch.empty((b, splits, d_steps * 8, 128), dtype=torch.float32, device=device)
                stats = torch.empty((b, splits, d_steps * 8, 2), dtype=torch.float32, device=device)
            else:
                assert q is not None
                part = stats = q
        self._tmem_bufs[key] = (q, part, stats)
        return q, part, stats

    def get_packed(
        self, device: torch.device, b: int, d_steps: int, pages: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from kernels.ergo_gpu import sm103_global_tmem

        need_q = b * d_steps * 8
        q_buf = self._packed_q.get(device)
        if q_buf is None or int(q_buf.shape[0]) < need_q:
            with torch.inference_mode(False):
                q_buf = torch.empty((need_q, 128), dtype=torch.bfloat16, device=device)
            self._packed_q[device] = q_buf
        p_key = (device, pages)
        pl = self._packed_pages.get(p_key)
        if pl is None or int(pl[0].shape[0]) < b:
            with torch.inference_mode(False):
                pl = (
                    torch.empty((b, pages), dtype=torch.int32, device=device),
                    torch.empty((b,), dtype=torch.int32, device=device),
                )
            self._packed_pages[p_key] = pl
        ws = self._packed_ws.get(device)
        if ws is None:
            with torch.inference_mode(False):
                ws = torch.zeros(128 << 20, dtype=torch.uint8, device=device)
            self._packed_ws[device] = ws
        nbytes = sm103_global_tmem.packed_decode_counter_bytes(device, b)
        cb = self._packed_counters.get(device)
        if cb is None or int(cb.numel()) < nbytes:
            with torch.inference_mode(False):
                cb = torch.zeros(nbytes, dtype=torch.uint8, device=device)
            self._packed_counters[device] = cb
        return q_buf[:need_q], pl[0][:b], pl[1][:b], ws, cb[:nbytes]

    def get_single_pdl(
        self, device: torch.device, d_steps: int, splits: int = 296
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device, d_steps, splits)
        cached = self._single_pdl.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            part = torch.empty((d_steps * 8, splits, 128), dtype=torch.bfloat16, device=device)
            stats = torch.empty((d_steps * 8, splits, 2), dtype=torch.float32, device=device)
        self._single_pdl[key] = (part, stats)
        return part, stats

    def clear(self) -> None:
        self._bufs.clear()
        self._tmem_bufs.clear()
        self._packed_q.clear()
        self._packed_pages.clear()
        self._packed_ws.clear()
        self._packed_counters.clear()
        self._single_pdl.clear()
        if self._native_mod is not None:
            for hdl, _sm in self._native_handles.values():
                try:
                    self._native_mod.free_runner(hdl)
                except Exception:
                    pass
        self._native_handles.clear()
        self._native_mod = None
        self._native_tried = False


class GlobalPrefillTRTLLMRuntime:
    """Per-instance FlashInfer Blackwell ``trtllm-gen`` paged prefill runtime (plans once per step across all 16 layers)."""

    def __init__(self) -> None:
        self._workspaces: dict[torch.device, torch.Tensor] = {}
        self._wrappers: dict[torch.device, Any] = {}
        self._planned_key: tuple[Any, ...] | None = None
        self._supported: dict[torch.device, bool] = {}

    def available(self, device: torch.device) -> bool:
        if os.environ.get("RSINFER_DISABLE_ERGO_TRTLLM_PREFILL", "0") == "1":
            return False
        if _flashinfer is None or device.type != "cuda":
            return False
        cached = self._supported.get(device)
        if cached is not None:
            return cached
        ok = False
        try:
            major, _ = torch.cuda.get_device_capability(device)
            ok = major >= 10 and hasattr(_flashinfer, "BatchPrefillWithPagedKVCacheWrapper")
        except Exception:
            ok = False
        self._supported[device] = ok
        return ok

    def _get_wrapper(self, device: torch.device) -> Any:
        w = self._wrappers.get(device)
        if w is None:
            ws = self._workspaces.get(device)
            if ws is None:
                ws = torch.empty(_TRTLLM_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
                self._workspaces[device] = ws
            w = _flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="trtllm-gen")
            self._wrappers[device] = w
        return w

    def run(
        self,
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
    ) -> torch.Tensor | None:
        dev = q.device
        if (
            not self.available(dev)
            or q.dtype != torch.bfloat16
            or k_pool.dtype != torch.bfloat16
            or page_size not in (16, 32, 64)
            or hd != 128
            or (k_pool.shape[0] % page_size) != 0
        ):
            return None

        t_tok = int(q.shape[0])
        if t_tok == 0:
            return torch.empty((0, hq * hd), dtype=q.dtype, device=dev)

        k_flat = k.view(t_tok, hkv, hd)
        v_flat = v.view(t_tok, hkv, hd)
        kp_tok = k_pool.view(-1, hkv, hd)
        vp_tok = v_pool.view(-1, hkv, hd)
        _store_paged_kv_prefill_kernel[(t_tok, hkv)](
            k_flat, v_flat, kp_tok, vp_tok, out_cache_loc,
            k_flat.stride(0), k_flat.stride(1),
            v_flat.stride(0), v_flat.stride(1),
            kp_tok.stride(0), kp_tok.stride(1),
            vp_tok.stride(0), vp_tok.stride(1),
            HEAD_DIM=hd,
            num_warps=4,
        )

        wrapper = self._get_wrapper(dev)
        plan_key = (dev, step_id, hq, hkv, hd, page_size, scale)
        if self._planned_key != plan_key:
            wrapper.plan(
                qo_indptr_cpu,
                kv_indptr_cpu,
                kv_page_indices,
                kv_last_page_len_cpu,
                hq,
                hkv,
                hd,
                page_size,
                causal=True,
                sm_scale=float(scale),
                q_data_type=q.dtype,
                kv_data_type=k_pool.dtype,
                non_blocking=True,
            )
            self._planned_key = plan_key

        kp_paged = k_pool.view(-1, page_size, hkv, hd)
        vp_paged = v_pool.view(-1, page_size, hkv, hd)
        out = wrapper.run(q.contiguous().view(t_tok, hq, hd), (kp_paged, vp_paged))
        return out.reshape(t_tok, hq * hd)


_DEFAULT_SCRATCH = GlobalVerifyScratch()
_DEFAULT_PREFILL_RT = GlobalPrefillTRTLLMRuntime()


def _choose_verify_cfg(b: int) -> tuple[int, int, int]:
    """Return ``(splits, block_n, num_warps)`` tuned on Blackwell SM103 across B=1..256 & ctx=1K..64K."""
    if b <= 4:
        return (32, 64, 4)
    if b <= 8:
        return (16, 64, 4)
    if b <= 16:
        return (8, 128, 8)
    if b <= 64:
        return (16, 128, 8)
    return (8, 128, 8)


def can_use_global_nope_verify(
    qkv: torch.Tensor,
    k_pool: torch.Tensor,
    d_steps: int,
    hq: int,
    hkv: int,
    hd: int,
) -> bool:
    return (
        qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and k_pool.dtype == torch.bfloat16
        and hq == 8
        and hkv == 1
        and hd == 128
        and 1 <= d_steps <= 16
    )


def global_nope_verify_sm103(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    pos_ids: torch.Tensor,
    d_steps: int,
    *,
    scale: float = 128.0 ** -0.5,
    eps: float = 1e-12,
    page_size: int = 1,
    scratch: GlobalVerifyScratch | None = None,
    pack_pages: bool = True,
) -> torch.Tensor:
    """Fused QK-norm + paged KV scatter + SM103 2D-TMA/TMEM & Split-K Global NoPE verify -> ``[B*D, 1024]``."""
    b = int(rows1.shape[0])
    out_attn = torch.empty((b * d_steps, 1024), dtype=torch.bfloat16, device=qkv.device)
    if b == 0 or d_steps == 0:
        return out_attn
    qkv_c = qkv if qkv.stride(1) == 1 else qkv.contiguous()
    kp = k_pool.view(-1, 128)
    vp = v_pool.view(-1, 128)
    sc = _DEFAULT_SCRATCH if scratch is None else scratch

    # Blackwell SM103 tuned fast paths:
    # - B == 1 & page_size == 16: 2-launch 296-split BF16-partial PDL verify (2.00x at 48K ctx!).
    # - B >= 2 & page_size == 16: interleaved GROUP=16 prepare + Blackwell trtllm-gen + PDL pad.
    # - B <= 4 (non-page16 fallback): 2-launch fused QK-norm + KV scatter + Split-K.
    if os.environ.get("RSINFER_DISABLE_GLOBAL_TMEM", "0") != "1" and d_steps <= 16:
        from kernels.ergo_gpu import sm103_global_tmem

        if b == 1 and page_size == 16 and sm103_global_tmem.packed_decode_available(qkv.device):
            cap = int(req_to_token.shape[1])
            if cap <= 8192:
                sp_1 = min(17, triton.cdiv(cap, 64) + 1)
                part_1, stats_1 = sc.get_single_pdl(qkv.device, d_steps, sp_1)
                return sm103_global_tmem.run_single_pdl(
                    qkv_c, q_norm_w, k_norm_w, kp, vp, req_to_token, rows1, pos_ids, part_1, stats_1, out_attn,
                    d_steps=d_steps, scale=float(scale), eps=float(eps),
                    splits=sp_1, block_m=16, block_n=64, channels=64, reduce_warps=1,
                )
            part_1, stats_1 = sc.get_single_pdl(qkv.device, d_steps, 296)
            return sm103_global_tmem.run_single_pdl(
                qkv_c, q_norm_w, k_norm_w, kp, vp, req_to_token, rows1, pos_ids, part_1, stats_1, out_attn,
                d_steps=d_steps, scale=float(scale), eps=float(eps), splits=296, block_n=64, channels=16,
            )
        if (
            b >= 2
            and page_size == 16
            and (kp.shape[0] % 16) == 0
            and os.environ.get("RSINFER_DISABLE_GLOBAL_PACKED_DECODE", "0") != "1"
            and sm103_global_tmem.packed_decode_available(qkv.device)
        ):
            pages = triton.cdiv(int(req_to_token.shape[1]), 16)
            q_buf, page_table, lengths, ws, cb = sc.get_packed(qkv.device, b, d_steps, pages)
            native = sc.get_native_fmha(qkv.device)
            if native is not None:
                n_mod, n_hdl, n_sm = native
                return sm103_global_tmem.run_native_packed_decode(
                    n_mod, n_hdl, n_sm,
                    qkv_c, q_norm_w, k_norm_w, kp, vp, req_to_token, rows1, pos_ids,
                    q_buf, page_table, lengths, ws, cb, out_attn,
                    d_steps=d_steps, scale=float(scale), eps=float(eps), pack_pages=pack_pages,
                )
            return sm103_global_tmem.run_packed_decode(
                qkv_c, q_norm_w, k_norm_w, kp, vp, req_to_token, rows1, pos_ids,
                q_buf, page_table, lengths, ws, cb, out_attn,
                d_steps=d_steps, scale=float(scale), eps=float(eps), pack_pages=pack_pages,
            )
        if b <= 4:
            _, part_s, stats_s = sc.get_tmem(qkv.device, b, d_steps, 48, True)
            return sm103_global_tmem.run_small_fused(
                qkv_c, q_norm_w, k_norm_w, kp, vp, req_to_token, rows1, pos_ids, part_s, stats_s, out_attn,
                scale=float(scale), eps=float(eps), d_steps=d_steps, splits=48,
                block_m=16, block_n=64, page_size=page_size, warps=4,
            )
        if b >= 64 and not (96 <= b < 192) and page_size == 16 and sm103_global_tmem.tmem_available(qkv.device):
            t_splits = 4 if b < 192 else 1
            qn_t, part_t, stats_t = sc.get_tmem(qkv.device, b, d_steps, t_splits, False)
            assert qn_t is not None
            _global_prepare_qkv_kernel[(b * d_steps,)](
                qkv_c, qkv_c.stride(0), q_norm_w.contiguous(), k_norm_w.contiguous(),
                req_to_token, req_to_token.stride(0), rows1, pos_ids, kp, vp, qn_t,
                D_STEPS=d_steps, EPS=eps, enable_fp_fusion=False,
            )
            return sm103_global_tmem.run_tmem_attend(
                qn_t, kp, vp, req_to_token, rows1, pos_ids, part_t, stats_t, out_attn,
                scale=float(scale), d_steps=d_steps, splits=t_splits, block_n=64, warps=4, stages=2,
            )

    splits, block_n, warps = _choose_verify_cfg(b)
    qn, part, lse = sc.get(qkv.device, b, d_steps, splits)

    _global_prepare_qkv_kernel[(b * d_steps,)](
        qkv_c, qkv_c.stride(0), q_norm_w.contiguous(), k_norm_w.contiguous(),
        req_to_token, req_to_token.stride(0), rows1, pos_ids, kp, vp, qn,
        D_STEPS=d_steps, EPS=eps, enable_fp_fusion=False,
    )
    m_pad = max(16, triton.next_power_of_2(d_steps * 8))
    ps_mode = 16 if (page_size == 16 and (block_n % 16) == 0) else 1
    _global_attend_splitk_kernel[(b, splits)](
        qn, kp, vp, req_to_token, req_to_token.stride(0), rows1, pos_ids, part, lse,
        float(scale) * _LOG2E,
        D_STEPS=d_steps, SPLITS=splits, M=m_pad, N=block_n, PAGE_SIZE=ps_mode,
        num_warps=warps, num_stages=3,
    )
    s_pad = triton.next_power_of_2(splits)
    c_blk = min(128, max(16, 2048 // s_pad))
    _global_combine_splitk_kernel[(b, d_steps * 8, 128 // c_blk)](
        part, lse, out_attn,
        D_STEPS=d_steps, SPLITS=splits, S_PAD=s_pad, C_BLK=c_blk, num_warps=1,
    )
    return out_attn


def global_prefill_trtllm_sm103(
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
    runtime: GlobalPrefillTRTLLMRuntime | None = None,
) -> torch.Tensor | None:
    """Blackwell SM100/SM103 FlashInfer ``trtllm-gen`` paged prefill over native ``page_size=16`` pages."""
    rt = _DEFAULT_PREFILL_RT if runtime is None else runtime
    return rt.run(
        q, k, v, k_pool, v_pool, out_cache_loc,
        qo_indptr_cpu, kv_indptr_cpu, kv_page_indices, kv_last_page_len_cpu,
        page_size, hq, hkv, hd, scale, step_id,
    )
