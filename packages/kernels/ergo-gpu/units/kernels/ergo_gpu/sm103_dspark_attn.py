# type: ignore
"""SM103 Blackwell DSpark Paged Block Cross+Self Attention.

Accelerates all 5 DSpark draft layers across ``B=1..256`` and ``ctx=1K..32K+``:
  1. Direct TVM-FFI ``TllmGenFmhaRunner`` launcher (compiled once in ``warmup()`` against installed
     FlashInfer ``fmhaRunner.cuh`` + ``fmhaReduction.cu``) with multi-segment KV splitting
     (``segments=16`` for ``B<=8``, ``8`` for ``B<=32``, ``2`` for ``B<=74``, ``1`` for ``B>74``),
     8-req/CTA ``_pack_rows`` fast path, and PDL-overlapped ``_finish`` (with early draft softmax
     at ``B>=192`` and unaligned sliding-window fringe handling).
  2. ``B <= 4`` & ``cap <= 8192``: 16-split PDL ``_block_parts`` + ``_sum_parts`` (``4.6 us`` at B=1).
  3. ``4 < B <= 16`` & ``cap <= 8192``: 8-split ``_dspark_partials`` + ``_reduce_dense`` (``7.9 us`` at B=16).
  4. Automatic fallback to Python ``flashinfer.decode.trtllm_batch_decode_with_kv_cache`` or Split-K
     Triton if the direct TVM-FFI launcher is unavailable.

100% CUDA-Graph capturable (zero host syncs, zero allocations during replay via 5-slot cyclic output
buffer), instance-scoped on ``DSparkPagedAttnScratch`` (zero module-level mutable globals), cleanly
released in ``close()``.
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from weakref import finalize

import torch
import triton
import triton.language as tl

try:
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache as _trtllm_decode
except Exception:
    _trtllm_decode = None

_LOG2E = 1.4426950408889634

_NATIVE_RUNNER_SOURCE = r"""
#include <climits>
#include <cstdint>
#include <flashinfer/trtllm/fmha/fmhaRunner.cuh>
#include <tvm/ffi/function.h>
#include "tvm_ffi_utils.h"

namespace flashinfer {

int64_t create_runner() {
    auto bf16 = Data_type::DATA_TYPE_BF16;
    return reinterpret_cast<int64_t>(new TllmGenFmhaRunner(bf16, bf16, bf16, bf16, 0, 0, 0, 0));
}

void destroy_runner(int64_t handle) {
    delete reinterpret_cast<TllmGenFmhaRunner*>(handle);
}

void dspark_decode(int64_t handle, TensorView q, TensorView k, TensorView v,
                   TensorView pages, TensorView lengths, TensorView out, TensorView md,
                   TensorView scratch, TensorView counter, int64_t max_len,
                   double scale, int64_t sms, int64_t stream) {
    TllmGenFmhaRunnerParams p{};
    p.qPtr = q.data_ptr();
    p.kPtr = k.data_ptr();
    p.vPtr = v.data_ptr();
    p.oPtr = out.data_ptr();
    p.softmaxStatsPtr = reinterpret_cast<float2*>(md.data_ptr());
    p.kvPageIdxPtr = static_cast<int32_t*>(pages.data_ptr());
    p.seqLensKvPtr = static_cast<int32_t*>(lengths.data_ptr());
    p.multiCtasKvScratchPtr = scratch.data_ptr();
    p.multiCtasKvCounterPtr = static_cast<int32_t*>(counter.data_ptr());
    p.mHeadDimQk = p.mHeadDimV = 128;
    p.mNumHeadsQ = p.mNumHeadsQPerKv = 64;
    p.mNumHeadsKv = 1;
    p.mBatchSize = p.mSumOfSeqLensQ = q.size(0);
    p.mMaxSeqLenQ = 1;
    p.mMaxSeqLenKv = max_len;
    p.mMaxNumPagesPerSeqKv = pages.size(1);
    p.mNumTokensPerPage = 16;
    p.mNumPagesInMemPool = k.size(0) / 16;
    p.mMultiProcessorCount = sms;
    p.qStrideTokens = 8192;
    p.qStrideHeads = 128;
    p.kStrideKeysValues = p.vStrideKeysValues = 128;
    p.kStrideHeads = p.vStrideHeads = 2048;
    p.kStrideBatch = p.vStrideBatch = 2048;
    p.outputScale = p.mScaleSfKv = 1.0f;
    p.scaleSoftmaxLog2 = scale * 1.4426950408889634;
    p.mAttentionWindowSize = p.mChunkedAttentionSize = INT_MAX;
    p.mUsesSharedPagedKvIdx = true;
    p.mQkvLayout = QkvLayout::PagedKv;
    p.mMaskType = TrtllmGenAttentionMaskType::Causal;
    p.mKernelType = FmhaKernelType::Generation;
    p.mTileScheduler = TileScheduler::Static;
    p.mMultiCtasKvMode = true;
    p.mSparseMlaType = TrtllmGenSparseMlaType::None;
    p.mSparseMlaTopK = 0;
    p.enable_pdl = true;
    p.stream = reinterpret_cast<cudaStream_t>(stream);
    reinterpret_cast<TllmGenFmhaRunner*>(handle)->run(p);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(create_runner, create_runner);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(destroy_runner, destroy_runner);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dspark_decode, dspark_decode);
}  // namespace flashinfer
"""


def _load_native_runner() -> Any | None:
    """Build or load the small BF16 generation launcher against installed FlashInfer kernels."""
    if os.environ.get("RSINFER_DISABLE_DSPARK_NATIVE_FMHA", "0") == "1":
        return None
    try:
        from flashinfer.decode import get_trtllm_gen_fmha_module
        from flashinfer.jit import env as fi_env
        from flashinfer.jit.attention import gen_trtllm_gen_fmha_module
        from flashinfer.jit.core import gen_jit_spec

        base = gen_trtllm_gen_fmha_module()
        get_trtllm_gen_fmha_module()
        name = "dspark_paged_bf16_" + sha256(_NATIVE_RUNNER_SOURCE.encode()).hexdigest()[:16]
        directory = Path(fi_env.FLASHINFER_JIT_DIR) / name
        path = directory / "launcher.cu"
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as stage:
                staged = Path(stage) / path.name
                staged.write_text(_NATIVE_RUNNER_SOURCE, encoding="utf-8")
                staged.replace(path)
        spec = gen_jit_spec(
            name,
            [path, fi_env.FLASHINFER_CSRC_DIR / "fmhaReduction.cu"],
            extra_include_paths=[*base.extra_include_dirs, fi_env.FLASHINFER_CSRC_DIR],
            extra_cuda_cflags=[f for f in base.extra_cuda_cflags if f.startswith("-DTLLM_")],
            extra_ldflags=[str(base.get_library_path())],
        )
        return spec.build_and_load()
    except Exception:
        return None


@triton.jit
def _dspark_tile(
    q,
    K,
    V,
    Table,
    row,
    start,
    end,
    pos,
    d,
    TR: tl.constexpr,
    TC: tl.constexpr,
    KS: tl.constexpr,
    KD: tl.constexpr,
    VS: tl.constexpr,
    VD: tl.constexpr,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    MASK_TAIL: tl.constexpr,
):
    pages = pos + 16 * tl.arange(0, N // 16)
    base = tl.load(Table + row * TR + pages * TC, pages < end, 0)
    slots = tl.reshape(tl.multiple_of(base, 16)[:, None] + tl.arange(0, 16)[None, :], (N,))
    ix = pos + tl.arange(0, N)
    offsets = slots.to(tl.int64)[:, None]
    if MASK_TAIL:
        kt = tl.load(K + offsets * KS + d[None, :] * KD, ix[:, None] < end, 0)
        vt = tl.load(V + offsets * VS + d[None, :] * VD, ix[:, None] < end, 0)
    else:
        kt = tl.load(K + offsets * KS + d[None, :] * KD)
        vt = tl.load(V + offsets * VS + d[None, :] * VD)
    x = tl.dot(q, tl.trans(kt)) * SCALE
    return tl.where(((ix >= start) & (ix < end))[None, :], x, -float("inf")), vt


@triton.jit
def _dspark_partials(
    Q,
    KB,
    VB,
    K,
    V,
    Table,
    Rows,
    Ends,
    Part,
    Stats,
    QB: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KBB: tl.constexpr,
    KBT: tl.constexpr,
    KBD: tl.constexpr,
    VBB: tl.constexpr,
    VBT: tl.constexpr,
    VBD: tl.constexpr,
    KS: tl.constexpr,
    KD: tl.constexpr,
    VS: tl.constexpr,
    VD: tl.constexpr,
    TR: tl.constexpr,
    TC: tl.constexpr,
    RS: tl.constexpr,
    ES: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    CAUSAL: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    SPARSE: tl.constexpr,
    MASK_TAIL: tl.constexpr,
):
    split = tl.program_id(0)
    b = tl.program_id(1)
    m = tl.program_id(2) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    row = tl.load(Rows + b * RS)
    end = tl.where(row > 0, tl.load(Ends + b * ES).to(tl.int32), 0)
    start = tl.maximum(0, end - WINDOW)
    first = start // 16 * 16
    ntiles = tl.where(end > start, tl.cdiv(end - first, N), 0)
    if SPARSE:
        if split < S and split >= ntiles:
            return
    q = tl.load(Q + b * QB + ((m // 8) * QT + (m % 8) * QH)[:, None] + d[None, :] * QD)
    if split == S:
        j = tl.arange(0, 16)
        kb = tl.load(KB + b * KBB + j[:, None] * KBT + d[None, :] * KBD, j[:, None] < 8, 0)
        vb = tl.load(VB + b * VBB + j[:, None] * VBT + d[None, :] * VBD, j[:, None] < 8, 0)
        self_scores = tl.dot(q, tl.trans(kb)) * SCALE
        valid = j[None, :] < 8
        if CAUSAL:
            valid = valid & (j[None, :] <= m[:, None] // 8)
        self_scores = tl.where(valid, self_scores, -float("inf"))
        mx = tl.max(self_scores, 1)
        self_p = tl.exp2(self_scores - mx[:, None])
        den = tl.sum(self_p, 1)
        acc = tl.dot(self_p.to(vb.dtype), vb)
    else:
        if SPARSE:
            x, vt = _dspark_tile(
                q, K, V, Table, row, start, end, first + split * N, d, TR, TC,
                KS, KD, VS, VD, SCALE, N, MASK_TAIL,
            )
            mx = tl.max(x, 1)
            p = tl.exp2(x - mx[:, None])
            den = tl.sum(p, 1)
            acc = tl.dot(p.to(vt.dtype), vt)
            lo, hi, step = split + S, ntiles, S
        else:
            mx = tl.full((M,), -float("inf"), tl.float32)
            den = tl.full((M,), 0, tl.float32)
            acc = tl.full((M, 128), 0, tl.float32)
            lo, hi, step = ntiles * split // S, ntiles * (split + 1) // S, 1
        for tile in range(lo, hi, step):
            x, vt = _dspark_tile(
                q, K, V, Table, row, start, end, first + tile * N, d, TR, TC,
                KS, KD, VS, VD, SCALE, N, MASK_TAIL,
            )
            new_mx = tl.max(x, 1)
            new_mx = tl.maximum(mx, new_mx)
            p = tl.exp2(x - new_mx[:, None])
            adj = tl.exp2(mx - new_mx)
            den = den * adj + tl.sum(p, 1)
            acc = acc * adj[:, None] + tl.dot(p.to(vt.dtype), vt)
            mx = new_mx
    safe_den = tl.where(den > 0, den, 1.0)
    if SPARSE:
        base = b * (S + 1) * 64
        off = base + tl.where(split == S, S * 64 + m, m * S + split)
    else:
        off = (b * (S + 1) + split) * 64 + m
    tl.store(Stats + off, mx + tl.log2(safe_den))
    tl.store(Part + off[:, None] * 128 + d[None, :], acc / safe_den[:, None])


@triton.jit
def _reduce_dense(Part, Lse, Out, S: tl.constexpr):
    b = tl.program_id(1)
    m = tl.program_id(0) * 2 + tl.arange(0, 2)
    d = tl.arange(0, 128)
    base = b * (S + 1) * 64 + m
    draft = tl.load(Lse + base + S * 64)
    ls = tl.load(Lse + base[None, :] + 64 * tl.arange(0, S)[:, None])
    mx = tl.maximum(draft, tl.max(ls, 0))
    den = tl.exp2(draft - mx)
    acc = tl.load(Part + (base + S * 64)[:, None] * 128 + d[None, :]).to(tl.float32) * den[:, None]
    for s in tl.static_range(S):
        ix = base + s * 64
        weight = tl.exp2(tl.load(Lse + ix) - mx)
        den += weight
        acc += tl.load(Part + ix[:, None] * 128 + d[None, :]).to(tl.float32) * weight[:, None]
    tl.store(Out + (b * 64 + m[:, None]) * 128 + d[None, :], acc / den[:, None])


@triton.jit
def _block_parts(
    Q,
    KB,
    VB,
    K,
    V,
    Table,
    Rows,
    Ends,
    Parts,
    Maxima,
    Norms,
    QB: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KBB: tl.constexpr,
    KBT: tl.constexpr,
    KBD: tl.constexpr,
    VBB: tl.constexpr,
    VBT: tl.constexpr,
    VBD: tl.constexpr,
    KS: tl.constexpr,
    KD: tl.constexpr,
    VS: tl.constexpr,
    VD: tl.constexpr,
    TR: tl.constexpr,
    TC: tl.constexpr,
    RS: tl.constexpr,
    ES: tl.constexpr,
    SCALE: tl.constexpr,
    W: tl.constexpr,
    CAUSAL: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PDL: tl.constexpr,
    MASK_TAIL: tl.constexpr,
):
    split = tl.program_id(0)
    b = tl.program_id(1)
    m = tl.program_id(2) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.load(Rows + b * RS)
    end = tl.where(row > 0, tl.load(Ends + b * ES).to(tl.int32), 0)
    start = tl.maximum(0, end - W)
    pos = start // 16 * 16 + split * N
    if split < S and (pos >= end or start >= end):
        return
    q = tl.load(Q + b * QB + (m // 8 * QT + m % 8 * QH)[:, None] + d[None, :] * QD)
    if split == S:
        j = tl.arange(0, 16)
        k = tl.load(KB + b * KBB + j[:, None] * KBT + d[None, :] * KBD, j[:, None] < 8, 0)
        draft_v = tl.load(VB + b * VBB + j[:, None] * VBT + d[None, :] * VBD, j[:, None] < 8, 0)
        draft_x = tl.dot(q, tl.trans(k)) * SCALE
        valid = j[None, :] < 8
        if CAUSAL:
            valid = valid & (j[None, :] <= m[:, None] // 8)
        draft_x = tl.where(valid, draft_x, -float("inf"))
        mx = tl.max(draft_x, 1)
        draft_p = tl.exp2(draft_x - mx[:, None])
        den = tl.sum(draft_p, 1)
        acc = tl.dot(draft_p.to(draft_v.dtype), draft_v)
    else:
        x, v = _dspark_tile(
            q, K, V, Table, row, start, end, pos, d,
            TR, TC, KS, KD, VS, VD, SCALE, N, MASK_TAIL,
        )
        mx = tl.max(x, 1)
        p = tl.exp2(x - mx[:, None])
        den = tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v)
        for i in range(pos + S * N, end, S * N):
            x, v = _dspark_tile(
                q, K, V, Table, row, start, end, i, d,
                TR, TC, KS, KD, VS, VD, SCALE, N, MASK_TAIL,
            )
            new_mx = tl.maximum(tl.max(x, 1), mx)
            adj = tl.exp2(mx - new_mx)
            p = tl.exp2(x - new_mx[:, None])
            den = den * adj + tl.sum(p, 1)
            acc = tl.dot(p.to(v.dtype), v) + acc * adj[:, None]
            mx = new_mx
    ix = (b * (S + 1) + split) * 64 + m
    tl.store(Maxima + ix, mx)
    tl.store(Norms + ix, den)
    tl.store(Parts + ix[:, None] * 128 + d[None, :], acc)


@triton.jit
def _sum_parts(
    Parts,
    Maxima,
    Norms,
    Rows,
    Ends,
    Out,
    RS: tl.constexpr,
    ES: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
):
    b = tl.program_id(1)
    m = tl.program_id(0) + tl.arange(0, 1)
    d = tl.program_id(2) * 64 + tl.arange(0, 64)
    s = tl.arange(0, S)
    end = tl.where(tl.load(Rows + b * RS) > 0, tl.load(Ends + b * ES).to(tl.int32), 0)
    start = tl.maximum(0, end - W)
    tiles = tl.where(end > start, tl.cdiv(end - start // 16 * 16, N), 0)
    base = b * (S + 1) * 64 + m
    di = base + S * 64
    tl.extra.cuda.gdc_wait()
    mx = tl.load(Maxima + base[None, :] + 64 * s[:, None], s[:, None] < tiles, -float("inf"))
    dm = tl.load(Maxima + di)
    maximum = tl.maximum(tl.max(mx, 0), dm)
    dw = tl.exp2(dm - maximum)
    norm = dw * tl.load(Norms + di)
    val = dw[:, None] * tl.load(Parts + di[:, None] * 128 + d[None, :])
    for i in tl.static_range(S):
        ix = base + i * 64
        peak = tl.load(Maxima + ix, i < tiles, -float("inf"))
        weight = tl.exp2(peak - maximum)
        norm += weight * tl.load(Norms + ix, i < tiles, 0)
        val += weight[:, None] * tl.load(Parts + ix[:, None] * 128 + d[None, :], i < tiles, 0)
    tl.store(Out + (b * 64 + m[:, None]) * 128 + d[None, :], val / norm[:, None])


@triton.jit
def _pack_rows(
    Table,
    Rows,
    Ends,
    Pages,
    Lengths,
    B: tl.constexpr,
    TR: tl.constexpr,
    TC: tl.constexpr,
    RS: tl.constexpr,
    ES: tl.constexpr,
    NP: tl.constexpr,
):
    tile = tl.program_id(0)
    b = tl.program_id(1) * 8 + tl.arange(0, 8)
    tl.extra.cuda.gdc_launch_dependents()
    row = tl.load(Rows + b * RS, b < B, 0)
    end = tl.where(row > 0, tl.load(Ends + b * ES, b < B, 0).to(tl.int32), 0)
    length = tl.maximum(1, end)
    if tile == 0:
        tl.store(Lengths + b, length, b < B)
    if tile * 8192 < tl.max(length, 0):
        p = tile * 512 + tl.arange(0, 512)
        slot = tl.load(
            Table + row[:, None] * TR + p[None, :] * 16 * TC,
            p[None, :] * 16 < end[:, None],
            0,
        )
        tl.store(
            Pages + b[:, None] * NP + p[None, :],
            slot // 16,
            (p[None, :] * 16 < length[:, None]) & (b[:, None] < B),
        )


@triton.jit
def _pack(
    Q,
    Table,
    Rows,
    Ends,
    Query,
    Pages,
    Length,
    TR: tl.constexpr,
    TC: tl.constexpr,
    RS: tl.constexpr,
    ES: tl.constexpr,
    NP: tl.constexpr,
    S: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
    QB: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    PACK_Q: tl.constexpr,
    COPY: tl.constexpr,
):
    tile = tl.program_id(0)
    req = tl.program_id(1)
    b, seg = req // S, req % S
    tl.extra.cuda.gdc_launch_dependents()
    if tile * T < NP:
        row = tl.load(Rows + b * RS)
        end = tl.where(row > 0, tl.load(Ends + b * ES).to(tl.int32), 0)
        # Leave an unaligned first page for the draft finish kernel.
        first = tl.cdiv(tl.maximum(end - W, 0), 16)
        count = tl.cdiv(end, 16) - first
        lo = first + count * seg // S
        hi = first + count * (seg + 1) // S
        if tile == 0:
            tl.store(Length + req, tl.maximum(1, tl.minimum(end, hi * 16) - lo * 16))
        p = tile * T + tl.arange(0, T)
        if tile * T < tl.maximum(hi - lo, 1):
            slot = tl.load(Table + row * TR + (lo + p) * 16 * TC, p < hi - lo, 0)
            tl.store(Pages + req * NP + p, slot // 16, p < tl.maximum(hi - lo, 1))
    if PACK_Q:
        if tile < 8192 // COPY:
            i = tile * COPY + tl.arange(0, COPY)
            q = tl.load(Q + b * QB + i // 1024 * QT + i // 128 % 8 * QH + i % 128 * QD)
            tl.store(Query + req * 8192 + i, q)


@triton.jit
def _pack_q_only(
    Q,
    Query,
    S: tl.constexpr,
    QB: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    COPY: tl.constexpr,
):
    tile = tl.program_id(0)
    req = tl.program_id(1)
    b = req // S
    tl.extra.cuda.gdc_launch_dependents()
    i = tile * COPY + tl.arange(0, COPY)
    q = tl.load(Q + b * QB + i // 1024 * QT + i // 128 % 8 * QH + i % 128 * QD)
    tl.store(Query + req * 8192 + i, q)


@triton.jit
def _finish_native(
    Q,
    KB,
    VB,
    K,
    V,
    Table,
    Rows,
    Ends,
    Ctx,
    Stats,
    Out,
    QB: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KBB: tl.constexpr,
    KBT: tl.constexpr,
    KBD: tl.constexpr,
    VBB: tl.constexpr,
    VBT: tl.constexpr,
    VBD: tl.constexpr,
    TR: tl.constexpr,
    TC: tl.constexpr,
    RS: tl.constexpr,
    ES: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    SLIDE: tl.constexpr,
    M: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    EARLY: tl.constexpr,
):
    b = tl.program_id(1)
    m = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    j = tl.arange(0, 16)
    q = tl.load(Q + b * QB + (m // 8 * QT + m % 8 * QH)[:, None] + d[None, :] * QD)
    kb = tl.load(KB + b * KBB + j[:, None] * KBT + d[None, :] * KBD, j[:, None] < 8, 0)
    vb = tl.load(VB + b * VBB + j[:, None] * VBT + d[None, :] * VBD, j[:, None] < 8, 0)
    x = tl.dot(q, tl.trans(kb)) * SCALE
    valid = j[None, :] < 8
    if CAUSAL:
        valid = valid & (j[None, :] <= m[:, None] // 8)
    x = tl.where(valid, x, -float("inf"))
    row = tl.load(Rows + b * RS)
    end = tl.where(row > 0, tl.load(Ends + b * ES).to(tl.int32), 0)
    start = tl.maximum(0, end - W)
    first = tl.cdiv(start, 16)
    count = tl.cdiv(end, 16) - first
    if SLIDE:
        fringe = start % 16 != 0
        y = tl.full((M, 16), -float("inf"), tl.float32)
        v = tl.full((16, 128), 0, tl.bfloat16)
        if fringe:
            pos = start // 16 * 16 + j
            offsets = tl.load(Table + row * TR + pos * TC, (pos >= start) & (pos < end), 0)
            k = tl.load(K + offsets.to(tl.int64)[:, None] * 128 + d[None, :])
            v = tl.load(V + offsets.to(tl.int64)[:, None] * 128 + d[None, :])
            y = tl.where(
                ((pos >= start) & (pos < end))[None, :],
                tl.dot(q, tl.trans(k)) * SCALE,
                -float("inf"),
            )
    if EARLY:
        draft_max = tl.max(x, 1)
        if SLIDE:
            if fringe:
                draft_max = tl.maximum(draft_max, tl.max(y, 1))
        dp = tl.exp2(x - draft_max[:, None])
        draft_acc = tl.dot(dp.to(vb.dtype), vb)
        draft_den = tl.sum(dp, 1)
        if SLIDE:
            if fringe:
                fp = tl.exp2(y - draft_max[:, None])
                draft_acc += tl.dot(fp.to(v.dtype), v)
                draft_den += tl.sum(fp, 1)
    tl.extra.cuda.gdc_wait()
    s = tl.arange(0, S_PAD)
    active = (s < S) & ((s + 1) * count // S > s * count // S)
    ix = (b * S + s[:, None]) * 64 + m[None, :]
    # Native FMHA emits (max_ln, sum_exp) float2 per context segment.
    peak = tl.load(Stats + 2 * ix, active[:, None], -float("inf")) * 1.4426950408889634
    mass = tl.load(Stats + 2 * ix + 1, active[:, None], 0)
    ctx = tl.load(Ctx + ix[:, :, None] * 128 + d[None, None, :], active[:, None, None], 0)
    if EARLY:
        mx = tl.maximum(tl.max(peak, 0), draft_max)
        w = mass * tl.exp2(peak - mx[None, :])
        dw = tl.exp2(draft_max - mx)
        acc = tl.sum(ctx.to(tl.float32) * w[:, :, None], 0) + draft_acc * dw[:, None]
        den = tl.sum(w, 0) + draft_den * dw
    else:
        mx = tl.maximum(tl.max(peak, 0), tl.max(x, 1))
        if SLIDE:
            if fringe:
                mx = tl.maximum(mx, tl.max(y, 1))
        p = tl.exp2(x - mx[:, None])
        w = mass * tl.exp2(peak - mx[None, :])
        acc = tl.sum(ctx.to(tl.float32) * w[:, :, None], 0) + tl.dot(p.to(vb.dtype), vb)
        den = tl.sum(p, 1) + tl.sum(w, 0)
        if SLIDE:
            if fringe:
                wp = tl.exp2(y - mx[:, None])
                acc += tl.dot(wp.to(v.dtype), v)
                den += tl.sum(wp, 1)
    tl.store(Out + (b * 64 + m[:, None]) * 128 + d[None, :], acc / den[:, None])


@triton.jit
def _finish_lse(
    Q,
    KB,
    VB,
    K,
    V,
    Table,
    Rows,
    Ends,
    Ctx,
    Lse,
    Out,
    QB: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KBB: tl.constexpr,
    KBT: tl.constexpr,
    KBD: tl.constexpr,
    VBB: tl.constexpr,
    VBT: tl.constexpr,
    VBD: tl.constexpr,
    TR: tl.constexpr,
    TC: tl.constexpr,
    RS: tl.constexpr,
    ES: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    SLIDE: tl.constexpr,
    M: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
):
    """Fallback finish kernel for Python ``trtllm_batch_decode_with_kv_cache(..., return_lse=True)``."""
    b = tl.program_id(1)
    m = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    j = tl.arange(0, 16)
    q = tl.load(Q + b * QB + (m // 8 * QT + m % 8 * QH)[:, None] + d[None, :] * QD)
    kb = tl.load(KB + b * KBB + j[:, None] * KBT + d[None, :] * KBD, j[:, None] < 8, 0)
    vb = tl.load(VB + b * VBB + j[:, None] * VBT + d[None, :] * VBD, j[:, None] < 8, 0)
    x = tl.dot(q, tl.trans(kb)) * SCALE
    valid = j[None, :] < 8
    if CAUSAL:
        valid = valid & (j[None, :] <= m[:, None] // 8)
    x = tl.where(valid, x, -float("inf"))
    row = tl.load(Rows + b * RS)
    end = tl.where(row > 0, tl.load(Ends + b * ES).to(tl.int32), 0)
    start = tl.maximum(0, end - W)
    first = tl.cdiv(start, 16)
    count = tl.cdiv(end, 16) - first
    if SLIDE:
        fringe = start % 16 != 0
        y = tl.full((M, 16), -float("inf"), tl.float32)
        v = tl.full((16, 128), 0, tl.bfloat16)
        if fringe:
            pos = start // 16 * 16 + j
            offsets = tl.load(Table + row * TR + pos * TC, (pos >= start) & (pos < end), 0)
            k = tl.load(K + offsets.to(tl.int64)[:, None] * 128 + d[None, :])
            v = tl.load(V + offsets.to(tl.int64)[:, None] * 128 + d[None, :])
            y = tl.where(
                ((pos >= start) & (pos < end))[None, :],
                tl.dot(q, tl.trans(k)) * SCALE,
                -float("inf"),
            )
    tl.extra.cuda.gdc_wait()
    s = tl.arange(0, S_PAD)
    active = (s < S) & ((s + 1) * count // S > s * count // S)
    ix = (b * S + s[:, None]) * 64 + m[None, :]
    lse = tl.load(Lse + ix, active[:, None], -float("inf"))
    ctx = tl.load(Ctx + ix[:, :, None] * 128 + d[None, None, :], active[:, None, None], 0)
    mx = tl.maximum(tl.max(lse, 0), tl.max(x, 1))
    if SLIDE:
        if fringe:
            mx = tl.maximum(mx, tl.max(y, 1))
    w = tl.exp2(lse - mx[None, :])
    p = tl.exp2(x - mx[:, None])
    acc = tl.sum(ctx.to(tl.float32) * w[:, :, None], 0) + tl.dot(p.to(vb.dtype), vb)
    den = tl.sum(w, 0) + tl.sum(p, 1)
    if SLIDE:
        if fringe:
            wp = tl.exp2(y - mx[:, None])
            acc += tl.dot(wp.to(v.dtype), v)
            den += tl.sum(wp, 1)
    tl.store(Out + (b * 64 + m[:, None]) * 128 + d[None, :], acc / den[:, None])


class _DeviceArena:
    """Per-device preallocated workspace, 5-slot cyclic output ring, and native FMHA runner handle."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        with torch.inference_mode(False):
            arena = torch.empty(128 << 20, device=device, dtype=torch.uint8)
            self.arena = arena
            # FlashInfer reserves 256 token slots/req/head for max_q_len=1 + 1 MiB guard.
            self.context_stats = arena[: 33 << 20].view(torch.float32)
            self.ws = arena[33 << 20 :]
            self.counter = torch.zeros(256 * 64, device=device, dtype=torch.int32)
            self.pages = torch.empty(256 * 2050 + 512, device=device, dtype=torch.int32)
            self.length = torch.empty(256, device=device, dtype=torch.int32)
            self.query = torch.empty((256, 64, 128), device=device, dtype=torch.bfloat16)
            self.ctx = torch.empty_like(self.query)
            self.outputs = torch.empty((5, 256, 8, 8, 128), device=device, dtype=torch.bfloat16)
            self.part = torch.empty((768, 64, 128), device=device, dtype=torch.bfloat16)
            self.stats = torch.empty((768, 64), device=device, dtype=torch.float32)
            self.den = torch.empty_like(self.stats)
        self.layer = 0
        self.sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self.native: Any | None = None
        self.runner: int = 0
        self._release: Any = None
        with torch.cuda.device(device):
            native = _load_native_runner()
            if native is not None:
                self.native = native
                self.runner = int(native.create_runner())
                self._release = finalize(self, native.destroy_runner, self.runner)

    def next_out(self, b: int) -> torch.Tensor:
        if b > self.outputs.shape[1]:
            with torch.inference_mode(False):
                return torch.empty((b, 8, 8, 128), device=self.device, dtype=torch.bfloat16)
        out = self.outputs[self.layer, :b]
        self.layer = (self.layer + 1) % 5
        return out

    def split_buffers(
        self, total_parts: int, *, need_den: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return persistent split-K scratch or transient tensors on overflow without mutating arena attrs."""
        if total_parts <= self.part.shape[0]:
            return self.part, self.stats, self.den
        with torch.inference_mode(False):
            part = torch.empty((total_parts, 64, 128), device=self.device, dtype=torch.bfloat16)
            stats = torch.empty((total_parts, 64), device=self.device, dtype=torch.float32)
            den = torch.empty_like(stats) if need_den else self.den
        return part, stats, den

    def decode_buffers(
        self, requests: int, npages: int, *, pack_q: bool, need_ctx: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, bool]:
        """Return persistent decode scratch or transient tensors on overflow without mutating arena attrs.

        The trailing bool is ``True`` when ``pages`` or ``lengths`` is a fresh transient buffer, so
        callers must pack page metadata even when ``pack_pages=False`` was requested across layers.
        """
        need_pages = requests * npages + 512
        pages_overflow = need_pages > self.pages.numel()
        reqs_overflow = requests > self.length.shape[0]
        if not pages_overflow:
            pages = self.pages[: requests * npages].view(requests, npages)
        else:
            with torch.inference_mode(False):
                pages = torch.empty(need_pages, device=self.device, dtype=torch.int32)[
                    : requests * npages
                ].view(requests, npages)
        if not reqs_overflow:
            lengths = self.length[:requests]
            query = self.query[:requests] if pack_q else None
            ctx = self.ctx[:requests] if need_ctx else None
            counter = self.counter
        else:
            with torch.inference_mode(False):
                lengths = torch.empty(requests, device=self.device, dtype=torch.int32)
                query = torch.empty((requests, 64, 128), device=self.device, dtype=torch.bfloat16) if pack_q else None
                ctx = torch.empty((requests, 64, 128), device=self.device, dtype=torch.bfloat16) if need_ctx else None
                counter = torch.zeros(max(256, requests) * 64, device=self.device, dtype=torch.int32)
        return pages, lengths, query, ctx, counter, (pages_overflow or reqs_overflow)

    def trtllm_workspace(self, requests: int) -> torch.Tensor:
        """Return persistent 128 MiB arena or a transient workspace for ``_trtllm_decode`` when
        ``requests`` exceeds the 256-request softmax-stats reservation (32 MiB + 96 MiB scratch)."""
        need = requests * 64 * 256 * 8 + (96 << 20)
        if need <= self.arena.numel():
            return self.arena
        with torch.inference_mode(False):
            return torch.empty(need, device=self.device, dtype=torch.uint8)

    def close(self) -> None:
        if self._release is not None:
            self._release()
            self._release = None
        self.native = None
        self.runner = 0


class DSparkPagedAttnScratch:
    """Instance-scoped scratch, workspace, and native FMHA runner for SM103 DSpark attention."""

    def __init__(self) -> None:
        self._arenas: dict[torch.device, _DeviceArena] = {}

    def get_arena(self, device: torch.device) -> _DeviceArena:
        arena = self._arenas.get(device)
        if arena is None:
            arena = _DeviceArena(device)
            self._arenas[device] = arena
        return arena

    def warmup(self, device: torch.device) -> bool:
        """Build/load native TVM-FFI ``TllmGenFmhaRunner`` and preallocate arena outside graph capture."""
        if device.type != "cuda" or os.environ.get("RSINFER_DISABLE_SM103_DSPARK_ATTN", "0") == "1":
            return False
        major, _ = torch.cuda.get_device_capability(device)
        if major < 10:
            return False
        arena = self.get_arena(device)
        return arena.native is not None or _trtllm_decode is not None

    def clear(self) -> None:
        for arena in self._arenas.values():
            arena.close()
        self._arenas.clear()

    def close(self) -> None:
        self.clear()


def can_use_sm103_dspark_attn(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    k_pool: torch.Tensor,
    page_size: int,
) -> bool:
    if (
        os.environ.get("RSINFER_DISABLE_SM103_DSPARK_ATTN", "0") == "1"
        or page_size != 16
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or k_pool.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[1] != 8
        or q.shape[2] != 8
        or q.shape[3] != 128
        or k_blk.shape[2] != 1
    ):
        return False
    major, _ = torch.cuda.get_device_capability(q.device)
    return major >= 10


def _run_raw(
    st: _DeviceArena,
    q: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    rows: torch.Tensor,
    ends: torch.Tensor,
    window: int,
    scale: float,
    causal: bool,
) -> torch.Tensor:
    b = int(q.shape[0])
    splits, m, n = 16, 16, 64
    part, stats, den = st.split_buffers(b * (splits + 1), need_den=True)
    _block_parts[(splits + 1, b, 64 // m)](
        q,
        kb,
        vb,
        k,
        v,
        table,
        rows,
        ends,
        part,
        stats,
        den,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        kb.stride(0),
        kb.stride(1),
        kb.stride(3),
        vb.stride(0),
        vb.stride(1),
        vb.stride(3),
        k.stride(0),
        k.stride(2),
        v.stride(0),
        v.stride(2),
        table.stride(0),
        table.stride(1),
        rows.stride(0),
        ends.stride(0),
        float(scale) * _LOG2E,
        int(window),
        bool(causal),
        splits,
        m,
        n,
        True,
        k.shape[0] % 16 != 0,
        num_warps=4,
        num_stages=1,
    )
    out = st.next_out(b)
    _sum_parts[(64, b, 2)](
        part,
        stats,
        den,
        rows,
        ends,
        out,
        rows.stride(0),
        ends.stride(0),
        int(window),
        splits,
        n,
        num_warps=1,
        launch_pdl=True,
    )
    return out


def _run_split(
    st: _DeviceArena,
    q: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    rows: torch.Tensor,
    ends: torch.Tensor,
    window: int,
    scale: float,
    causal: bool,
    splits: int,
) -> torch.Tensor:
    b = int(q.shape[0])
    m, n = 32, 128
    part, stats, _ = st.split_buffers(b * (splits + 1))
    _dspark_partials[(splits + 1, b, 64 // m)](
        q,
        kb,
        vb,
        k,
        v,
        table,
        rows,
        ends,
        part,
        stats,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        kb.stride(0),
        kb.stride(1),
        kb.stride(3),
        vb.stride(0),
        vb.stride(1),
        vb.stride(3),
        k.stride(0),
        k.stride(2),
        v.stride(0),
        v.stride(2),
        table.stride(0),
        table.stride(1),
        rows.stride(0),
        ends.stride(0),
        float(scale) * _LOG2E,
        int(window),
        bool(causal),
        splits,
        m,
        n,
        False,
        k.shape[0] % 16 != 0,
        num_warps=4,
        num_stages=3,
    )
    out = st.next_out(b)
    _reduce_dense[(32, b)](part, stats, out, splits, num_warps=1)
    return out


def _run_decode(
    st: _DeviceArena,
    q: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    rows: torch.Tensor,
    ends: torch.Tensor,
    window: int,
    scale: float,
    causal: bool,
    segments: int,
    m: int,
    tile: int,
    early: bool,
    warps: int,
    pack_pages: bool = True,
) -> torch.Tensor:
    b = int(q.shape[0])
    cap = int(table.shape[1])
    requests = b * segments
    npages = max(1, triton.cdiv(triton.cdiv(min(cap, window), 16), segments))
    pack_q = segments > 1 or not q.is_contiguous() or (q.data_ptr() % 16 != 0)
    pages, lengths, query_buf, ctx_buf, counter, transient_meta = st.decode_buffers(
        requests, npages, pack_q=pack_q, need_ctx=(st.native is not None)
    )
    if transient_meta:
        pack_pages = True
    query = query_buf if query_buf is not None else q.view(b, 64, 128)
    if not pack_pages:
        if pack_q:
            copy_width = 2048 if segments >= 4 else 8192
            _pack_q_only[(8192 // copy_width, requests)](
                q,
                query,
                segments,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                copy_width,
            )
    elif not pack_q and window >= cap:
        _pack_rows[(triton.cdiv(npages, 512), triton.cdiv(b, 8))](
            table,
            rows,
            ends,
            pages,
            lengths,
            b,
            table.stride(0),
            table.stride(1),
            rows.stride(0),
            ends.stride(0),
            npages,
            num_warps=2,
        )
    else:
        copy_width = 2048 if segments >= 4 else 8192
        tiles = max(8192 // copy_width if pack_q else 1, triton.cdiv(npages, tile))
        _pack[(tiles, requests)](
            q,
            table,
            rows,
            ends,
            query,
            pages,
            lengths,
            table.stride(0),
            table.stride(1),
            rows.stride(0),
            ends.stride(0),
            npages,
            segments,
            int(window),
            tile,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            pack_q,
            copy_width,
        )
    s_pad = triton.next_power_of_2(segments)
    out = st.next_out(b)
    if st.native is not None:
        assert ctx_buf is not None
        ctx = ctx_buf
        st.native.dspark_decode(
            st.runner,
            query,
            k,
            v,
            pages,
            lengths,
            ctx,
            st.context_stats,
            st.ws,
            counter,
            min(npages * 16, cap) or 1,
            float(scale),
            st.sm_count,
            int(torch.cuda.current_stream(q.device).cuda_stream),
        )
        _finish_native[(64 // m, b)](
            q,
            kb,
            vb,
            k,
            v,
            table,
            rows,
            ends,
            ctx,
            st.context_stats,
            out,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            kb.stride(0),
            kb.stride(1),
            kb.stride(3),
            vb.stride(0),
            vb.stride(1),
            vb.stride(3),
            table.stride(0),
            table.stride(1),
            rows.stride(0),
            ends.stride(0),
            int(window),
            float(scale) * _LOG2E,
            bool(causal),
            window < cap,
            m,
            segments,
            s_pad,
            early,
            num_warps=warps,
            launch_pdl=True,
        )
        return out

    assert _trtllm_decode is not None
    ctx, lse = _trtllm_decode(
        query,
        (k.view(-1, 1, 16, 128), v.view(-1, 1, 16, 128)),
        st.trtllm_workspace(requests),
        pages,
        lengths,
        min(npages * 16, cap) or 1,
        bmm1_scale=float(scale),
        backend="trtllm-gen",
        window_left=-1,
        enable_pdl=True,
        multi_ctas_kv_counter_buffer=counter.view(torch.uint8),
        return_lse=True,
    )
    _finish_lse[(64 // m, b)](
        q,
        kb,
        vb,
        k,
        v,
        table,
        rows,
        ends,
        ctx,
        lse,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        kb.stride(0),
        kb.stride(1),
        kb.stride(3),
        vb.stride(0),
        vb.stride(1),
        vb.stride(3),
        table.stride(0),
        table.stride(1),
        rows.stride(0),
        ends.stride(0),
        int(window),
        float(scale) * _LOG2E,
        bool(causal),
        window < cap,
        m,
        segments,
        s_pad,
        num_warps=warps,
        launch_pdl=True,
    )
    return out


def run_dspark_paged_block_attn_sm103(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    ctx_ends: torch.Tensor,
    window: int,
    scale: float,
    causal: bool,
    *,
    scratch: DSparkPagedAttnScratch,
    pack_pages: bool = True,
) -> torch.Tensor:
    """SM103 Blackwell multi-segment direct ``TllmGenFmhaRunner`` + PDL Split-K DSpark block attention."""
    b = int(q.shape[0])
    if b == 0:
        return torch.empty_like(q)
    st = scratch.get_arena(q.device)
    kp = k_pool.view(-1, 1, 128)
    vp = v_pool.view(-1, 1, 128)
    cap = int(req_to_token.shape[1])

    if b <= 16 and cap <= 8192:
        if b <= 4:
            return _run_raw(st, q, k_blk, v_blk, kp, vp, req_to_token, rows1, ctx_ends, window, scale, causal)
        return _run_split(st, q, k_blk, v_blk, kp, vp, req_to_token, rows1, ctx_ends, window, scale, causal, 8)

    if (
        (st.native is None and _trtllm_decode is None)
        or kp.shape[0] < 16
        or (kp.shape[0] % 16) != 0
        or not kp.is_contiguous()
        or not vp.is_contiguous()
        or (kp.data_ptr() % 16) != 0
        or (vp.data_ptr() % 16) != 0
        or cap <= 0
        or window <= 0
        or min(window, cap) > 32768
    ):
        return _run_split(st, q, k_blk, v_blk, kp, vp, req_to_token, rows1, ctx_ends, window, scale, causal, 2)

    segments = 16 if b <= 8 else (8 if b <= 32 else (2 if b <= 74 else 1))
    return _run_decode(
        st,
        q,
        k_blk,
        v_blk,
        kp,
        vp,
        req_to_token,
        rows1,
        ctx_ends,
        window,
        scale,
        causal,
        segments,
        16,
        128 if segments > 1 else 256,
        b >= 192,
        2 if b >= 192 else 4,
        pack_pages=pack_pages,
    )
