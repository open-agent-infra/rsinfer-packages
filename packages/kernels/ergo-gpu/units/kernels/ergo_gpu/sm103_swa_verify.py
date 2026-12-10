# type: ignore
"""SM103 Blackwell Gluon TMA+MMA fused QK-Norm + Interleaved RoPE + SWA-512 Verify.

Fuses 5 per-layer operations across all 48 local SWA-512 layers into 1 single ~14 us kernel:
  qkv_strided_read -> FP32 QK-Norm (eps=1e-12) -> Interleaved RoPE -> (out_cand_k, out_cand_v) write
  -> causal candidate MMA + physical-ring TMA-pipelined history MMA -> out_attn [B*D, 1024].

Zero host sync, 100% CUDA-Graph capturable, zero mutation of k_ring/v_ring (commit happens post-accept).
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false
# pyright: reportOptionalCall=false

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl

_HAS_GDC = False
try:
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_launch_dependents
    from triton.language.extra.cuda import gdc_wait as _gdc_wait

    _HAS_GDC = True
except Exception:
    _gdc_launch_dependents = None
    _gdc_wait = None


if _HAS_GDC:

    @triton.jit
    def _v2_pdl_launch() -> None:
        _gdc_launch_dependents()

    @triton.jit
    def _v2_pdl_wait() -> None:
        _gdc_wait()

else:

    @triton.jit
    def _v2_pdl_launch() -> None:
        tl.inline_asm_elementwise(
            "{ griddepcontrol.launch_dependents; mov.u32 $0, 0; }",
            constraints="=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _v2_pdl_wait() -> None:
        tl.inline_asm_elementwise(
            "{ griddepcontrol.wait; mov.u32 $0, 0; }",
            constraints="=r",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _v2_rotate(X, W, C, S):
    f = X.to(tl.float32)
    norm = tl.rsqrt(tl.sum(f * f, 1) * (1.0 / 128.0) + 1.0e-12)
    f = (f * norm[:, None] * W[None, :]).to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(f, (X.shape[0], 64, 2)))
    return tl.reshape(tl.join(even * C - odd * S, even * S + odd * C), (X.shape[0], 128)).to(tl.bfloat16)


@triton.jit
def _v2_history(
    Q,
    K,
    V,
    m,
    z,
    a,
    pos,
    step,
    blk,
    KT: tl.constexpr,
    VT: tl.constexpr,
    N: tl.constexpr,
    FULL: tl.constexpr,
):
    age = (blk + 1) * N - tl.arange(0, N)
    n = (pos.to(tl.int32) - age) & 511
    d = tl.arange(0, 128)
    hk = tl.load(K + n[:, None] * KT + d[None, :])
    hv = tl.load(V + n[:, None] * VT + d[None, :])
    logits = tl.dot(Q, tl.trans(hk)) * 0.12751743082459868
    if not FULL:
        exists = (age <= pos) & (age < 512)
        live = exists[None, :] & (age[None, :] + step[:, None] < 512)
        logits = tl.where(live, logits, -float("inf"))
        hv = tl.where(exists[:, None], hv, 0.0)
    peak = tl.maximum(tl.maximum(m, tl.max(logits, 1)), -1.0e30)
    alpha = tl.exp2(m - peak)
    weights = tl.exp2(logits - peak[:, None])
    z = z * alpha + tl.sum(weights, 1)
    a = tl.dot(weights.to(tl.bfloat16), hv, a * alpha[:, None])
    return peak, z, a


@triton.jit
def _swa_verify_v2_kernel(
    QKV,
    QW,
    KW,
    Cos,
    Sin,
    KR,
    VR,
    Slots,
    Pos,
    CK,
    CV,
    Out,
    Tmp,
    Stats,
    max_pos,
    LD: tl.constexpr,
    KS: tl.constexpr,
    KT: tl.constexpr,
    VS: tl.constexpr,
    VT: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Fused QK-Norm + Interleaved RoPE + SWA-512 verify (Split-KV for B<=32, Q64 for B>32)."""
    group = tl.program_id(0)
    part = tl.program_id(1)
    b = tl.program_id(2)
    pos = tl.load(Pos + b)
    slot = tl.load(Slots + b)
    if PDL:
        _v2_pdl_launch()
    rows = group * M + tl.arange(0, M)
    step = rows // 8
    d = tl.arange(0, 128)
    pair = tl.arange(0, 64)
    tok = b * D + step
    p = tl.minimum(tl.maximum(pos + step, 0), max_pos - 1)
    co = tl.load(Cos + p[:, None] * 64 + pair[None, :])
    si = tl.load(Sin + p[:, None] * 64 + pair[None, :])
    x = tl.load(
        QKV + tok[:, None] * LD + (rows % 8)[:, None] * 128 + d[None, :],
        step[:, None] < D,
        0,
    )
    q = _v2_rotate(x, tl.load(QW + d), co, si)
    m = tl.full((M,), -float("inf"), tl.float32)
    z = tl.full((M,), 0.0, tl.float32)
    a = tl.full((M, 128), 0.0, tl.float32)
    if (not SPLIT) or (part == 512 // N):
        j = tl.arange(0, max(16, triton.next_power_of_2(D)))
        kp = tl.minimum(tl.maximum(pos + j, 0), max_pos - 1)
        ck = tl.load(Cos + kp[:, None] * 64 + pair[None, :])
        sk = tl.load(Sin + kp[:, None] * 64 + pair[None, :])
        base = QKV + (b * D + j[:, None]) * LD + d[None, :]
        k = _v2_rotate(tl.load(base + 1024, j[:, None] < D, 0), tl.load(KW + d), ck, sk)
        v = tl.load(base + 1152, j[:, None] < D, 0)
        if group == 0:
            offs = (b * D + j[:, None]) * 128 + d[None, :]
            tl.store(CK + offs, k, j[:, None] < D)
            tl.store(CV + offs, v, j[:, None] < D)
        valid = (j[None, :] <= step[:, None]) & (j[None, :] < D) & (step[:, None] - j[None, :] < 512)
        scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        scores = tl.where(valid, scores, -float("inf"))
        m = tl.max(scores, 1)
        prob = tl.exp2(scores - m[:, None])
        z = tl.sum(prob, 1)
        a = tl.dot(prob.to(tl.bfloat16), v)

    if slot > 0 and pos > part * N and ((not SPLIT) or (part < 512 // N)):
        kbase = KR + slot * KS
        vbase = VR + slot * VS
        if SPLIT:
            m, z, a = _v2_history(q, kbase, vbase, m, z, a, pos, step, part, KT, VT, N, False)
        else:
            full_blocks = tl.minimum(pos, max(0, 512 - D)).to(tl.int32) // N
            for blk in range(full_blocks):
                m, z, a = _v2_history(q, kbase, vbase, m, z, a, pos, step, blk, KT, VT, N, True)
            if D <= N:
                if full_blocks * N < tl.minimum(pos, 511):
                    m, z, a = _v2_history(q, kbase, vbase, m, z, a, pos, step, full_blocks, KT, VT, N, False)
            else:
                for blk in range(full_blocks, tl.cdiv(tl.minimum(pos, 511).to(tl.int32), N)):
                    m, z, a = _v2_history(q, kbase, vbase, m, z, a, pos, step, blk, KT, VT, N, False)

    if SPLIT:
        off = (b * D * 8 + rows) * (512 // N + 1) + part
        tl.store(Tmp + off[:, None] * 128 + d[None, :], a, step[:, None] < D)
        tl.store(Stats + 2 * off, m, step < D)
        tl.store(Stats + 2 * off + 1, z, step < D)
    else:
        off = (b * D * 8 + rows[:, None]) * 128 + d[None, :]
        tl.store(Out + off, a / z[:, None], step[:, None] < D)


@triton.jit
def _swa_verify_v2_merge_kernel(
    Tmp,
    Stats,
    Out,
    D: tl.constexpr,
    PARTS: tl.constexpr,
    PDL: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.program_id(1)
    part = tl.arange(0, triton.next_power_of_2(PARTS))
    d = tl.arange(0, 128)
    off = (b * D * 8 + row) * PARTS + part
    if PDL:
        _v2_pdl_wait()
    m = tl.load(Stats + 2 * off, part < PARTS, -float("inf"))
    z = tl.load(Stats + 2 * off + 1, part < PARTS, 0.0)
    a = tl.load(Tmp + off[:, None] * 128 + d[None, :], part[:, None] < PARTS, 0.0)
    w = tl.exp2(m - tl.max(m, 0))
    out = tl.sum(a * w[:, None], 0) / tl.sum(z * w, 0)
    tl.store(Out + (b * D * 8 + row) * 128 + d, out)


class SwaVerifyScratch:
    """Instance-scoped Split-KV workspace for SM103 SWA-512 verify (zero globals)."""

    def __init__(self) -> None:
        self._bufs: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._bufs.get(device)
        if pair is None:
            with torch.inference_mode(False):
                # Supports up to B=32, D<=16 (128 Q rows/req), 9 splits (or B=1, 17 splits).
                cap = 32 * 9 * 128
                tmp = torch.empty((cap, 128), dtype=torch.float32, device=device)
                stats = torch.empty((cap, 2), dtype=torch.float32, device=device)
            pair = (tmp, stats)
            self._bufs[device] = pair
        return pair

    def close(self) -> None:
        self._bufs.clear()

_GLUON_OK = False
_g: Any = None
_gl: Any = None
_mma_v2: Any = None
_tma: Any = None
_mbarrier: Any = None
_TensorMemoryLayout: Any = None
_allocate_tensor_memory: Any = None
_tcgen05_mma: Any = None
_fence_async_shared: Any = None
_TensorDescriptor: Any = None

try:
    from triton.experimental import gluon as _g
    from triton.experimental.gluon import language as _gl
    from triton.experimental.gluon.language.nvidia.ampere import mma_v2 as _mma_v2
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout as _TensorMemoryLayout,
        allocate_tensor_memory as _allocate_tensor_memory,
        fence_async_shared as _fence_async_shared,
        mbarrier as _mbarrier,
        tcgen05_mma as _tcgen05_mma,
        tma as _tma,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as _TensorDescriptor

    _GLUON_OK = hasattr(_tma, "async_load")
except Exception:
    _GLUON_OK = False


def available(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda:0")
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 10


if _GLUON_OK:
    @_g.jit
    def _norm_rope_qkv(
        QKV,
        stride_qkv,
        col_off: _gl.constexpr,
        W,
        C,
        S,
        max_pos,
        tok_idx,
        head_idx,
        positions,
        valid,
        x,
        R: _gl.constexpr,
    ):
        base = tok_idx[:, None] * stride_qkv + (col_off + head_idx[:, None] * 128) + x[None, :]
        z = _gl.load(QKV + base, valid[:, None], 0).to(_gl.float32)
        z = (z * _gl.rsqrt(_gl.sum(z * z, 1)[:, None] / 128.0 + 1.0e-12) * _gl.load(W + x)[None, :]).to(
            _gl.bfloat16
        ).to(_gl.float32)
        pos_c = _gl.minimum(_gl.maximum(positions, 0), max_pos - 1)
        co = _gl.load(C + pos_c[:, None] * 64 + x[None, :] // 2, valid[:, None], 0)
        si = _gl.load(S + pos_c[:, None] * 64 + x[None, :] // 2, valid[:, None], 0)
        other = _gl.gather(z, tok_idx[:, None] * 0 + (x ^ 1)[None, :], 1)
        return (z * co + _gl.where(x[None, :] % 2 == 0, -other, other) * si).to(_gl.bfloat16)

    @_g.jit
    def _verify_mma_qkv(
        QKV,
        stride_qkv,
        QW,
        KW,
        C,
        S,
        max_pos,
        KR,
        VR,
        Slots,
        Starts,
        O,
        CK,
        CV,
        D: _gl.constexpr,
        M: _gl.constexpr,
        N: _gl.constexpr,
        W: _gl.constexpr,
        PIPE: _gl.constexpr,
        WM_OVERRIDE: _gl.constexpr = 0,
    ):
        b = _gl.program_id(0)
        tile = _gl.program_id(1)
        L: _gl.constexpr = _gl.BlockedLayout([1, 4], [4, 8], [W, 1], [1, 0])
        WM: _gl.constexpr = WM_OVERRIDE if WM_OVERRIDE else min(M // 16, W)
        ML: _gl.constexpr = _gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, W // WM], instr_shape=[16, 8])
        DA: _gl.constexpr = _gl.DotOperandLayout(0, ML, 2)
        DB: _gl.constexpr = _gl.DotOperandLayout(1, ML, 2)
        sp = _gl.load(Starts + b).to(_gl.int32)
        slot = _gl.load(Slots + b).to(_gl.int32)
        has_hist = (slot > 0) & (sp > 0)
        hist_lim = _gl.where(has_hist, _gl.minimum(sp, 512), 0)

        kb = _gl.allocate_shared_memory(_gl.bfloat16, [PIPE, 1, N, 128], _gl.NVMMASharedLayout(128, 16, rank=3))
        vb = _gl.allocate_shared_memory(_gl.bfloat16, [PIPE, 1, N, 128], _gl.NVMMASharedLayout(128, 16, rank=3))
        bars = _gl.allocate_shared_memory(_gl.int64, [PIPE, 1], _gl.SwizzledSharedLayout(1, 1, 1, [0]))
        for i in _gl.static_range(PIPE):
            _mbarrier.init(bars.index(i), count=1)
        if has_hist:
            _mbarrier.expect(bars.index(0), N * 128 * 4)
            _tma.async_load(KR, [slot, 0, 0], bars.index(0), kb.index(0))
            _tma.async_load(VR, [slot, 0, 0], bars.index(0), vb.index(0))

        r = tile * M + _gl.arange(0, M, layout=_gl.SliceLayout(1, L))
        x = _gl.arange(0, 128, layout=_gl.SliceLayout(0, L))
        q = _norm_rope_qkv(
            QKV, stride_qkv, 0, QW, C, S, max_pos,
            b * D + (r // 8), r % 8, sp + (r // 8), r < D * 8, x, M,
        )
        cd = _gl.arange(0, 16, layout=_gl.SliceLayout(1, L))
        zeros_cd = cd * 0
        k = _norm_rope_qkv(
            QKV, stride_qkv, 1024, KW, C, S, max_pos,
            b * D + cd, zeros_cd, sp + cd, cd < D, x, 16,
        )
        v = _gl.load(QKV + (b * D + cd[:, None]) * stride_qkv + 1152 + x[None, :], cd[:, None] < D, 0)
        if tile == 0:
            _gl.store(CK + (b * D + cd[:, None]) * 128 + x[None, :], k, cd[:, None] < D)
            _gl.store(CV + (b * D + cd[:, None]) * 128 + x[None, :], v, cd[:, None] < D)

        q = _gl.convert_layout(q, DA)
        k = _gl.convert_layout(k.permute((1, 0)), DB)
        v = _gl.convert_layout(v, DB)
        r = tile * M + _gl.arange(0, M, layout=_gl.SliceLayout(1, ML))
        cd = _gl.arange(0, 16, layout=_gl.SliceLayout(0, ML))
        scores = _mma_v2(q, k, _gl.full((M, 16), 0, _gl.float32, ML)) * 0.08838834764831845
        scores = _gl.where((cd[None, :] <= r[:, None] // 8) & (cd[None, :] < D), scores, -float("inf"))
        mx = _gl.max(scores, 1)
        p = _gl.exp(scores - mx[:, None])
        den = _gl.sum(p, 1)
        acc = _mma_v2(_gl.convert_layout(p.to(_gl.bfloat16), DA), v, _gl.full((M, 128), 0, _gl.float32, ML))

        ix = _gl.arange(0, N, layout=_gl.SliceLayout(0, ML))
        for off in range(0, hist_lim, N):
            buf = (off // N) % PIPE
            phase = (off // N // PIPE) & 1
            _mbarrier.wait(bars.index(buf), phase)
            if PIPE == 2:
                if off + N < hist_lim:
                    nb = buf ^ 1
                    _mbarrier.expect(bars.index(nb), N * 128 * 4)
                    _tma.async_load(KR, [slot, off + N, 0], bars.index(nb), kb.index(nb))
                    _tma.async_load(VR, [slot, off + N, 0], bars.index(nb), vb.index(nb))
            hk = kb.index(buf).reshape((N, 128)).permute((1, 0)).load(DB)
            hs = _mma_v2(q, hk, _gl.full((M, N), 0, _gl.float32, ML)) * 0.08838834764831845
            absolute = sp - 1 - ((sp - 1 - (off + ix)) & 511)
            hs = _gl.where(
                (absolute[None, :] >= 0) & (absolute[None, :] >= sp + r[:, None] // 8 - 511),
                hs,
                -float("inf"),
            )
            nm = _gl.maximum(mx, _gl.max(hs, 1))
            alpha = _gl.exp(mx - nm)
            hp = _gl.exp(hs - nm[:, None])
            hv = vb.index(buf).reshape((N, 128)).load(DB)
            acc = _mma_v2(_gl.convert_layout(hp.to(_gl.bfloat16), DA), hv, acc * alpha[:, None])
            den = den * alpha + _gl.sum(hp, 1)
            mx = nm
            if PIPE == 1:
                if off + N < hist_lim:
                    _mbarrier.expect(bars.index(0), N * 128 * 4)
                    _tma.async_load(KR, [slot, off + N, 0], bars.index(0), kb.index(0))
                    _tma.async_load(VR, [slot, off + N, 0], bars.index(0), vb.index(0))
        for i in _gl.static_range(PIPE):
            _mbarrier.invalidate(bars.index(i))
        ax = _gl.arange(0, 128, layout=_gl.SliceLayout(0, ML))
        _gl.store(O + (b * D * 8 + r[:, None]) * 128 + ax[None, :], (acc / den[:, None]).to(_gl.bfloat16), r[:, None] < D * 8)

    @_g.jit
    def _verify_tma_qkv(
        QKV,
        stride_qkv,
        QW,
        KW,
        C,
        S,
        max_pos,
        KR,
        VR,
        Slots,
        Starts,
        O,
        CK,
        CV,
        D: _gl.constexpr,
        M: _gl.constexpr,
        N: _gl.constexpr,
        TILE: _gl.constexpr,
        W: _gl.constexpr,
        PIPE: _gl.constexpr = 2,
        TMACC: _gl.constexpr = True,
    ):
        b = _gl.program_id(0)
        tile = _gl.program_id(1)
        L: _gl.constexpr = _gl.BlockedLayout([1, 4], [4, 8], [W, 1], [1, 0])
        SL: _gl.constexpr = _gl.NVMMASharedLayout(128, 16)
        sp = _gl.load(Starts + b).to(_gl.int32)
        slot = _gl.load(Slots + b).to(_gl.int32)
        has_hist = (slot > 0) & (sp > 0)
        hist_lim = _gl.where(has_hist, _gl.minimum(sp, 512), 0)

        kbuf = _gl.allocate_shared_memory(_gl.bfloat16, [PIPE, 1, N, 128], _gl.NVMMASharedLayout(128, 16, rank=3))
        vbuf = _gl.allocate_shared_memory(_gl.bfloat16, [PIPE, 1, N, 128], _gl.NVMMASharedLayout(128, 16, rank=3))
        bars = _gl.allocate_shared_memory(_gl.int64, [PIPE, 1], _gl.SwizzledSharedLayout(1, 1, 1, [0]))
        for i in _gl.static_range(PIPE):
            _mbarrier.init(bars.index(i), count=1)
        if has_hist:
            _mbarrier.expect(bars.index(0), 2 * N * 128 * 2)
            _tma.async_load(KR, [slot, 0, 0], bars.index(0), kbuf.index(0))
            _tma.async_load(VR, [slot, 0, 0], bars.index(0), vbuf.index(0))

        rr = _gl.arange(0, M, layout=_gl.SliceLayout(1, L))
        r = tile * TILE + rr
        x = _gl.arange(0, 128, layout=_gl.SliceLayout(0, L))
        q = _norm_rope_qkv(
            QKV, stride_qkv, 0, QW, C, S, max_pos,
            b * D + (r // 8), r % 8, sp + (r // 8), (r < D * 8) & (rr < TILE), x, M,
        )
        cd = _gl.arange(0, 16, layout=_gl.SliceLayout(1, L))
        zeros_cd = cd * 0
        k = _norm_rope_qkv(
            QKV, stride_qkv, 1024, KW, C, S, max_pos,
            b * D + cd, zeros_cd, sp + cd, cd < D, x, 16,
        )
        v = _gl.load(QKV + (b * D + cd[:, None]) * stride_qkv + 1152 + x[None, :], cd[:, None] < D, 0)
        if tile == 0:
            _gl.store(CK + (b * D + cd[:, None]) * 128 + x[None, :], k, cd[:, None] < D)
            _gl.store(CV + (b * D + cd[:, None]) * 128 + x[None, :], v, cd[:, None] < D)

        qs = _gl.allocate_shared_memory(_gl.bfloat16, [M, 128], SL, q)
        ks = _gl.allocate_shared_memory(_gl.bfloat16, [16, 128], SL, k)
        vs = _gl.allocate_shared_memory(_gl.bfloat16, [16, 128], SL, v)
        st = _allocate_tensor_memory(_gl.float32, [M, N], _TensorMemoryLayout([M, N], col_stride=1))
        cst = st.slice(0, 16)
        ot = _allocate_tensor_memory(_gl.float32, [M, 128], _TensorMemoryLayout([M, 128], col_stride=1))
        AL: _gl.constexpr = ot.get_reg_layout()
        ar = _gl.arange(0, M, layout=_gl.SliceLayout(1, AL))
        r = tile * TILE + ar
        ax = _gl.arange(0, 128, layout=_gl.SliceLayout(0, AL))
        mma_bar = _gl.allocate_shared_memory(_gl.int64, [1], _gl.SwizzledSharedLayout(1, 1, 1, [0]))
        _mbarrier.init(mma_bar, count=1)
        _fence_async_shared()
        _tcgen05_mma(qs, ks.permute((1, 0)), cst, use_acc=False, mbarriers=[mma_bar])
        _mbarrier.wait(mma_bar, 0)
        scores = _gl.convert_layout(cst.load(), AL) * 0.12751743082459868
        ccol = _gl.arange(0, 16, layout=_gl.SliceLayout(0, AL))
        scores = _gl.where((ccol[None, :] <= r[:, None] // 8) & (ccol[None, :] < D), scores, -float("inf"))
        mx = _gl.max(scores, 1)
        prob = _gl.exp2(scores - mx[:, None])
        den = _gl.sum(prob, 1)
        cps = _gl.allocate_shared_memory(_gl.bfloat16, [M, 16], _gl.NVMMASharedLayout(32, 16), prob.to(_gl.bfloat16))
        _fence_async_shared()
        _tcgen05_mma(cps, vs, ot, use_acc=False, mbarriers=[mma_bar])
        _mbarrier.wait(mma_bar, 1)
        ps = _allocate_tensor_memory(_gl.bfloat16, [M, N], _TensorMemoryLayout([M, N], col_stride=1))
        PR: _gl.constexpr = ps.get_reg_layout()
        idx = _gl.arange(0, N, layout=_gl.SliceLayout(0, AL))
        for off in range(0, hist_lim, N):
            buf = (off // N) % PIPE
            phase = (off // N // PIPE) & 1
            _mbarrier.wait(bars.index(buf), phase)
            if PIPE == 2:
                if off + N < hist_lim:
                    nb = buf ^ 1
                    _mbarrier.expect(bars.index(nb), 2 * N * 128 * 2)
                    _tma.async_load(KR, [slot, off + N, 0], bars.index(nb), kbuf.index(nb))
                    _tma.async_load(VR, [slot, off + N, 0], bars.index(nb), vbuf.index(nb))
            _tcgen05_mma(qs, kbuf.index(buf).reshape((N, 128)).permute((1, 0)), st, use_acc=False, mbarriers=[mma_bar])
            _mbarrier.wait(mma_bar, 0)
            hs = _gl.convert_layout(st.load(), AL) * 0.12751743082459868
            if (sp < 512) or (((sp - off) & 511) < N) or (((sp + D - 1 - off) & 511) < N):
                age = (sp - 1 - off - idx) & 511
                hs = _gl.where(
                    (age[None, :] < sp) & (age[None, :] < 511 - r[:, None] // 8),
                    hs,
                    -float("inf"),
                )
            nm = _gl.maximum(mx, _gl.max(hs, 1))
            alpha = _gl.exp2(mx - nm)
            hp = _gl.exp2(hs - nm[:, None])
            ps.store(_gl.convert_layout(hp.to(_gl.bfloat16), PR))
            ot.store(ot.load() * alpha[:, None])
            _tcgen05_mma(ps, vbuf.index(buf).reshape((N, 128)), ot, use_acc=True, mbarriers=[mma_bar])
            den = den * alpha + _gl.sum(hp, 1)
            mx = nm
            _mbarrier.wait(mma_bar, 1)
        for i in _gl.static_range(PIPE):
            _mbarrier.invalidate(bars.index(i))
        _mbarrier.invalidate(mma_bar)
        acc = ot.load()
        _gl.store(
            O + (b * D * 8 + r[:, None]) * 128 + ax[None, :],
            (acc / den[:, None]).to(_gl.bfloat16),
            (r[:, None] < D * 8) & (ar[:, None] < TILE),
        )

    @_g.jit
    def _verify_pair_ring_qkv(
        QKV,
        stride_qkv,
        QW,
        KW,
        C,
        S,
        max_pos,
        KR,
        VR,
        Slots,
        Starts,
        O,
        CK,
        CV,
        D: _gl.constexpr,
        M: _gl.constexpr,
        N: _gl.constexpr,
        TILE: _gl.constexpr,
        W: _gl.constexpr,
        PIPE: _gl.constexpr = 2,
        MASK_FAST: _gl.constexpr = True,
    ):
        """Paired-tile TMEM-resident P -> tcgen05_mma + boundary-only masking."""
        b = _gl.program_id(0)
        tile = _gl.program_id(1)
        L: _gl.constexpr = _gl.BlockedLayout([1, 4], [4, 8], [W, 1], [1, 0])
        SL: _gl.constexpr = _gl.NVMMASharedLayout(128, 16)
        sp = _gl.load(Starts + b).to(_gl.int32)
        slot = _gl.load(Slots + b).to(_gl.int32)
        has_hist = (slot > 0) & (sp > 0)
        hist_lim = _gl.where(has_hist, _gl.minimum(sp, 512), 0)

        kbuf = _gl.allocate_shared_memory(_gl.bfloat16, [PIPE, 1, N, 128], _gl.NVMMASharedLayout(128, 16, rank=3))
        vbuf = _gl.allocate_shared_memory(_gl.bfloat16, [PIPE, 1, N, 128], _gl.NVMMASharedLayout(128, 16, rank=3))
        bars = _gl.allocate_shared_memory(_gl.int64, [PIPE, 1], _gl.SwizzledSharedLayout(1, 1, 1, [0]))
        for i in _gl.static_range(PIPE):
            _mbarrier.init(bars.index(i), count=1)
        for i in _gl.static_range(PIPE):
            if i * N < hist_lim:
                _mbarrier.expect(bars.index(i), N * 512)
                _tma.async_load(KR, [slot, i * N, 0], bars.index(i), kbuf.index(i))
                _tma.async_load(VR, [slot, i * N, 0], bars.index(i), vbuf.index(i))

        rr = _gl.arange(0, M, layout=_gl.SliceLayout(1, L))
        r = tile * TILE + rr
        x = _gl.arange(0, 128, layout=_gl.SliceLayout(0, L))
        q = _norm_rope_qkv(
            QKV, stride_qkv, 0, QW, C, S, max_pos,
            b * D + (r // 8), r % 8, sp + (r // 8), (r < D * 8) & (rr < TILE), x, M,
        )
        cd = _gl.arange(0, 16, layout=_gl.SliceLayout(1, L))
        zeros_cd = cd * 0
        k = _norm_rope_qkv(
            QKV, stride_qkv, 1024, KW, C, S, max_pos,
            b * D + cd, zeros_cd, sp + cd, cd < D, x, 16,
        )
        v = _gl.load(QKV + (b * D + cd[:, None]) * stride_qkv + 1152 + x[None, :], cd[:, None] < D, 0)
        if tile == 0:
            _gl.store(CK + (b * D + cd[:, None]) * 128 + x[None, :], k, cd[:, None] < D)
            _gl.store(CV + (b * D + cd[:, None]) * 128 + x[None, :], v, cd[:, None] < D)

        qs = _gl.allocate_shared_memory(_gl.bfloat16, [M, 128], SL, q)
        ks = _gl.allocate_shared_memory(_gl.bfloat16, [16, 128], SL, k)
        vs = _gl.allocate_shared_memory(_gl.bfloat16, [16, 128], SL, v)
        STL: _gl.constexpr = _TensorMemoryLayout([M, N], col_stride=1)
        st0 = _allocate_tensor_memory(_gl.float32, [M, N], STL)
        st1 = _allocate_tensor_memory(_gl.float32, [M, N], STL)
        cst = st0.slice(0, 16)
        ot = _allocate_tensor_memory(_gl.float32, [M, 128], _TensorMemoryLayout([M, 128], col_stride=1))
        AL: _gl.constexpr = ot.get_reg_layout()
        ar = _gl.arange(0, M, layout=_gl.SliceLayout(1, AL))
        r_al = tile * TILE + ar
        ax = _gl.arange(0, 128, layout=_gl.SliceLayout(0, AL))
        ccol = _gl.arange(0, 16, layout=_gl.SliceLayout(0, AL))

        mma_bar = _gl.allocate_shared_memory(_gl.int64, [1], _gl.SwizzledSharedLayout(1, 1, 1, [0]))
        _mbarrier.init(mma_bar, count=1)
        _fence_async_shared()
        _tcgen05_mma(qs, ks.permute((1, 0)), cst, use_acc=False, mbarriers=[mma_bar])
        _mbarrier.wait(mma_bar, 0)
        scores = _gl.convert_layout(cst.load(), AL) * 0.12751743082459868
        scores = _gl.where((ccol[None, :] <= r_al[:, None] // 8) & (ccol[None, :] < D), scores, -float("inf"))
        mx = _gl.max(scores, 1)
        prob = _gl.exp2(scores - mx[:, None])
        den = _gl.sum(prob, 1)

        cps = _gl.allocate_shared_memory(_gl.bfloat16, [M, 16], _gl.NVMMASharedLayout(32, 16), prob.to(_gl.bfloat16))
        _fence_async_shared()
        _tcgen05_mma(cps, vs, ot, use_acc=False, mbarriers=[mma_bar])
        _mbarrier.wait(mma_bar, 1)

        PT: _gl.constexpr = _TensorMemoryLayout([M, N], col_stride=1)
        ps0 = _allocate_tensor_memory(_gl.bfloat16, [M, N], PT)
        ps1 = _allocate_tensor_memory(_gl.bfloat16, [M, N], PT)
        PR: _gl.constexpr = ps0.get_reg_layout()
        idx = _gl.arange(0, N, layout=_gl.SliceLayout(0, AL))
        for pair in _gl.static_range(512 // (2 * N)):
            off = pair * 2 * N
            buf = (2 * pair) % PIPE
            phase = ((2 * pair) // PIPE) & 1
            if off < hist_lim:
                _mbarrier.wait(bars.index(buf), phase)
                if off + N < hist_lim:
                    _tcgen05_mma(qs, kbuf.index(buf).reshape((N, 128)).permute((1, 0)), st0, use_acc=False)
                    _mbarrier.wait(bars.index(buf + 1), phase)
                    _tcgen05_mma(
                        qs, kbuf.index(buf + 1).reshape((N, 128)).permute((1, 0)), st1,
                        use_acc=False, mbarriers=[mma_bar],
                    )
                else:
                    _tcgen05_mma(
                        qs, kbuf.index(buf).reshape((N, 128)).permute((1, 0)), st0,
                        use_acc=False, mbarriers=[mma_bar],
                    )
                _mbarrier.wait(mma_bar, 0)
                age0 = (sp - 1 - off - idx) & 511
                age1 = (sp - 1 - off - N - idx) & 511
                h0 = _gl.convert_layout(st0.load(), AL) * 0.12751743082459868
                if not MASK_FAST or (sp < 512) or (((sp - off) & 511) < N) or (((sp + D - 1 - off) & 511) < N):
                    h0 = _gl.where(
                        (age0[None, :] < sp) & (age0[None, :] < 511 - r_al[:, None] // 8), h0, -float("inf")
                    )
                if off + N < hist_lim:
                    h1 = _gl.convert_layout(st1.load(), AL) * 0.12751743082459868
                    if not MASK_FAST or (sp < 512) or (((sp - off - N) & 511) < N) or (((sp + D - 1 - off - N) & 511) < N):
                        h1 = _gl.where(
                            (age1[None, :] < sp) & (age1[None, :] < 511 - r_al[:, None] // 8), h1, -float("inf")
                        )
                else:
                    h1 = _gl.full((M, N), -float("inf"), _gl.float32, AL)
                nm = _gl.maximum(mx, _gl.max(_gl.maximum(h0, h1), 1))
                alpha = _gl.exp2(mx - nm)
                p0 = _gl.exp2(h0 - nm[:, None])
                p1 = _gl.exp2(h1 - nm[:, None])
                ps0.store(_gl.convert_layout(p0.to(_gl.bfloat16), PR))
                ps1.store(_gl.convert_layout(p1.to(_gl.bfloat16), PR))
                _fence_async_shared()
                ot.store(ot.load() * alpha[:, None])
                if off + N < hist_lim:
                    _tcgen05_mma(ps0, vbuf.index(buf).reshape((N, 128)), ot, use_acc=True)
                    _tcgen05_mma(
                        ps1, vbuf.index(buf + 1).reshape((N, 128)), ot,
                        use_acc=True, mbarriers=[mma_bar],
                    )
                else:
                    _tcgen05_mma(
                        ps0, vbuf.index(buf).reshape((N, 128)), ot,
                        use_acc=True, mbarriers=[mma_bar],
                    )
                den = den * alpha + _gl.sum(p0 + p1, 1)
                mx = nm
                _mbarrier.wait(mma_bar, 1)
                for j in _gl.static_range(2):
                    if off + (PIPE + j) * N < hist_lim:
                        _mbarrier.expect(bars.index(buf + j), N * 512)
                        _tma.async_load(KR, [slot, off + (PIPE + j) * N, 0], bars.index(buf + j), kbuf.index(buf + j))
                        _tma.async_load(VR, [slot, off + (PIPE + j) * N, 0], bars.index(buf + j), vbuf.index(buf + j))
        for i in _gl.static_range(PIPE):
            _mbarrier.invalidate(bars.index(i))
        _mbarrier.invalidate(mma_bar)
        acc = ot.load()
        _gl.store(
            O + (b * D * 8 + r_al[:, None]) * 128 + ax[None, :],
            (acc / den[:, None]).to(_gl.bfloat16),
            (r_al[:, None] < D * 8) & (ar[:, None] < TILE),
        )


def _descriptors(kr_3d: torch.Tensor, vr_3d: torch.Tensor, n: int) -> tuple[Any, Any]:
    shape = [int(kr_3d.shape[0]), 512, 128]
    strides = [65536, 128, 1]
    layout = _gl.NVMMASharedLayout(128, 16, rank=3)
    return (
        _TensorDescriptor(kr_3d, shape, strides, [1, n, 128], layout),
        _TensorDescriptor(vr_3d, shape, strides, [1, n, 128], layout),
    )


def can_use_sm103_swa_verify(
    qkv: torch.Tensor,
    k_ring: torch.Tensor,
    d_steps: int,
    hq: int,
    hkv: int,
    hd: int,
    window: int,
    scale: float,
    eps: float,
) -> bool:
    return (
        qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and k_ring.dtype == torch.bfloat16
        and hq == 8
        and hkv == 1
        and hd == 128
        and window == 512
        and 1 <= d_steps <= 16
        and abs(scale - (128.0 ** -0.5)) < 1e-6
        and abs(eps - 1e-12) < 1e-15
        and available(qkv.device)
    )


def swa_qkv_verify_sm103(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    out_cand_k: torch.Tensor,
    out_cand_v: torch.Tensor,
    d_steps: int,
    *,
    scratch: SwaVerifyScratch | None = None,
) -> torch.Tensor:
    """Fused SM103 Blackwell QKV -> QK-norm + RoPE + SWA-512 verify -> ``out_attn [B*D, 1024]``."""
    b = int(slot_ids.shape[0])
    out_attn = torch.empty((b * d_steps, 1024), dtype=torch.bfloat16, device=qkv.device)
    if b == 0 or d_steps == 0:
        return out_attn
    qkv_c = qkv if qkv.stride(1) == 1 else qkv.contiguous()
    qw_c = q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()
    kw_c = k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()
    cos_c = cos_table if cos_table.is_contiguous() else cos_table.contiguous()
    sin_c = sin_table if sin_table.is_contiguous() else sin_table.contiguous()
    max_pos = int(cos_c.shape[0])
    ck_view = out_cand_k[:b].view(b * d_steps, 128)
    cv_view = out_cand_v[:b].view(b * d_steps, 128)

    # Hybrid optimal SM103 envelope (calibrated on Blackwell SM103 for both D=8 and DSpark gamma=8 -> D=9):
    # - B <= 4 (C=1): Split-KV Triton = 4.6-4.8us vs Gluon 6.7us (1.38x-1.47x faster)
    # - B > 80 & D <= 8: Q64 Triton = 12.5us / 18.9us vs Gluon 16.6us / 30.6us (1.33x-1.62x faster)
    # - All other shapes (including B >= 16 at D=9 where Gluon TMEM avoids m=128 register spills): Gluon TMA+TMEM
    use_v2 = (
        os.environ.get("RSINFER_USE_GLUON_SWA_VERIFY", "0") != "1"
        and ((not _GLUON_OK) or (b <= 4 and scratch is not None) or (b > 80 and d_steps <= 8))
    )
    if use_v2:
        split = (b <= 32) and (d_steps <= 16) and (scratch is not None)
        pdl = split and (b == 1) and _HAS_GDC
        if split:
            assert scratch is not None
            tmp, stats = scratch.get(qkv.device)
            m, n, warps, stages = 16, (32 if b == 1 else 64), 4, 3
        else:
            tmp, stats = out_attn, out_attn
            m = 64 if (d_steps * 8) <= 64 else 128
            n, warps, stages = (128, 8, 2) if (b <= 148 and m == 64) else (64, 4, 3)
        parts = (512 // n + 1) if split else 1
        _swa_verify_v2_kernel[(triton.cdiv(d_steps * 8, m), parts, b)](
            qkv_c,
            qw_c,
            kw_c,
            cos_c,
            sin_c,
            k_ring,
            v_ring,
            slot_ids,
            pos_ids,
            ck_view,
            cv_view,
            out_attn,
            tmp,
            stats,
            max_pos,
            qkv_c.stride(0),
            k_ring.stride(0),
            k_ring.stride(1),
            v_ring.stride(0),
            v_ring.stride(1),
            d_steps,
            m,
            n,
            split,
            pdl,
            num_warps=warps,
            num_stages=stages,
        )
        if split:
            if pdl:
                _swa_verify_v2_merge_kernel[(d_steps * 8, b)](
                    tmp, stats, out_attn, d_steps, parts, pdl, launch_pdl=True
                )
            else:
                _swa_verify_v2_merge_kernel[(d_steps * 8, b)](
                    tmp, stats, out_attn, d_steps, parts, False
                )
        return out_attn

    assert _GLUON_OK, "Gluon SWA verify fallback requested but triton.experimental.gluon is unavailable"
    kr_3d = k_ring.view(-1, 512, 128)
    vr_3d = v_ring.view(-1, 512, 128)
    if b > 128:
        # 2-stage TMA-overlapped TMEM-P kernel (M=128, N=64, W=4, PIPE=2 -> ~88KB SMEM = 2 CTAs/SM,
        # fits B=256 in 1 single wave vs 2 waves for M=128 N=128 pair_ring).
        kd, vd = _descriptors(kr_3d, vr_3d, 64)
        _verify_tma_qkv[(b, triton.cdiv(d_steps * 8, 128))](
            qkv_c, qkv_c.stride(0), qw_c, kw_c,
            cos_c, sin_c, max_pos,
            kd, vd, slot_ids, pos_ids, out_attn, ck_view, cv_view,
            d_steps, 128, 64, 128, 4, 2,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
        return out_attn
    if b > 4:
        m, tile = (64, 40) if b <= 64 else (128, 128)
        kd, vd = _descriptors(kr_3d, vr_3d, 128)
        _verify_pair_ring_qkv[(b, triton.cdiv(d_steps * 8, tile))](
            qkv_c, qkv_c.stride(0), qw_c, kw_c,
            cos_c, sin_c, max_pos,
            kd, vd, slot_ids, pos_ids, out_attn, ck_view, cv_view,
            d_steps, m, 128, tile, 8, 2,
            num_warps=8, num_stages=1, enable_fp_fusion=False,
        )
        return out_attn
    m, warps = (16, 4) if b <= 16 else (32, 4)
    n = 128
    pipe = 2
    kd, vd = _descriptors(kr_3d, vr_3d, n)
    _verify_mma_qkv[(b, triton.cdiv(d_steps * 8, m))](
        qkv_c, qkv_c.stride(0), qw_c, kw_c,
        cos_c, sin_c, max_pos,
        kd, vd, slot_ids, pos_ids, out_attn, ck_view, cv_view,
        d_steps, m, n, warps, pipe, WM_OVERRIDE=1,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
    return out_attn
