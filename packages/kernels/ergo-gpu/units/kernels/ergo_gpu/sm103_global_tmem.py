# type: ignore
"""SM103 Blackwell Packed TRT-LLM Gen + Gluon 2D-TMA/TMEM Global NoPE Multi-Token Verify.

Provides specialized fast paths over Triton split-K for Ergo's 16 Global NoPE layers
(``Hq=8, Hkv=1, HD=128, page_size=16, D<=16``):
- ``B <= 4``: 2-launch fused QK-norm + draft KV scatter + cyclic unmasked Split-K attention (1.5-1.73x).
- ``B > 4`` (``page_size == 16``): fused QK-norm + KV scatter + on-device page-table packing + Blackwell
  native ``trtllm-gen`` multi-token decode (3.44x at B=64, 3.12x at B=128, 3.52x at B=256, 2.26x at S=8K).
- Fallback: double-buffered 2D-TMA + SM103 ``tcgen05_mma`` TMEM verify when packed decode is unavailable.

Zero module-level mutable state; all scratch buffers are owned per-instance by ``GlobalVerifyScratch``.
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634

_PACKED_DECODE_OK = False
_trtllm_batch_decode: Any = None
_get_multi_ctas_counter_bytes: Any = None

try:
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache as _trtllm_batch_decode
    from flashinfer.utils import (
        get_trtllm_gen_multi_ctas_kv_counter_bytes as _get_multi_ctas_counter_bytes,
    )

    _PACKED_DECODE_OK = True
except Exception:
    _PACKED_DECODE_OK = False

_GLUON_TMEM_OK = False
_gluon: Any = None
_gl: Any = None
_TensorMemoryLayout: Any = None
_allocate_tensor_memory: Any = None
_tcgen05_mma: Any = None
_tcgen05_commit: Any = None
_fence_async_shared: Any = None
_mbarrier: Any = None
_tma: Any = None
_TensorDescriptor: Any = None
_NVMMASharedLayout: Any = None

try:
    from triton.experimental import gluon as _gluon
    from triton.experimental.gluon import language as _gl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout as _TensorMemoryLayout,
        allocate_tensor_memory as _allocate_tensor_memory,
        fence_async_shared as _fence_async_shared,
        mbarrier as _mbarrier,
        tcgen05_commit as _tcgen05_commit,
        tcgen05_mma as _tcgen05_mma,
        tma as _tma,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as _TensorDescriptor

    _NVMMASharedLayout = _gl.NVMMASharedLayout
    _GLUON_TMEM_OK = hasattr(_tma, "async_load")
except Exception:
    _GLUON_TMEM_OK = False


def packed_decode_available(device: torch.device | None = None) -> bool:
    if not _PACKED_DECODE_OK or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda:0")
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 10


def packed_decode_counter_bytes(device: torch.device, batch_size: int) -> int:
    assert _get_multi_ctas_counter_bytes is not None
    sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
    return int(_get_multi_ctas_counter_bytes(batch_size, 8, sm))


def tmem_available(device: torch.device | None = None) -> bool:
    if not _GLUON_TMEM_OK or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda:0")
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 10


# ============================================================================
# Blackwell native trtllm-gen packed multi-token verify
# ============================================================================
@triton.jit
def _packed_pad_kernel(Out, Rows, B: tl.constexpr, D: tl.constexpr, G: tl.constexpr):
    b = tl.program_id(0).to(tl.int64) * G + tl.arange(0, G)
    step = tl.program_id(1).to(tl.int64)
    tl.extra.cuda.gdc_wait()
    pad = tl.load(Rows + b, b < B, other=1) == 0
    if tl.sum(pad.to(tl.int32), 0) > 0:
        offset = (b * D + step)[:, None] * 1024 + tl.arange(0, 1024)[None, :]
        tl.store(Out + offset, 0.0, pad[:, None])


@triton.jit
def _packed_prepare_kernel(
    QKV,
    QW,
    KW,
    K,
    V,
    Table,
    Rows,
    Starts,
    Q,
    Pages,
    Lengths,
    stride,
    row_stride,
    D: tl.constexpr,
    PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    GROUP: tl.constexpr,
    PACK_PAGES: tl.constexpr,
):
    """Fused QKV RMSNorm + KV scatter + optional interleaved GROUP=16 page_table packing (100% CUDA-Graph safe)."""
    t = tl.program_id(0).to(tl.int64)
    b = t // D
    step = t % D
    row = tl.load(Rows + b).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int32)
    table = Table + row * row_stride
    if PACK_PAGES:
        length = tl.where(row > 0, start + D, D)
        x = tl.arange(0, BLOCK)
        p = (x // GROUP * D + step.to(tl.int32)) * GROUP + x % GROUP
        valid_p = (p < PAGES) & (p * 16 < length)
        slots = tl.load(table + (p * 16).to(tl.int64), (row > 0) & valid_p, other=0)
        tl.store(Pages + b * PAGES + p.to(tl.int64), slots // 16, valid_p)
        if step == 0:
            tl.store(Lengths + b, length)
    c = tl.arange(0, 128)
    h = tl.arange(0, 8)
    token = QKV + t * stride
    q = tl.load(token + h[:, None] * 128 + c[None, :]).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) * (1.0 / 128.0) + EPS)[:, None]
    tl.store(Q + (t * 8 + h[:, None]) * 128 + c[None, :], (q * tl.load(QW + c)[None, :]).to(tl.bfloat16))
    if row > 0:
        loc = tl.load(table + (start + step).to(tl.int64)).to(tl.int64)
        k = tl.load(token + 1024 + c).to(tl.float32)
        k = (k * tl.rsqrt(tl.sum(k * k, 0) * (1.0 / 128.0) + EPS) * tl.load(KW + c)).to(tl.bfloat16)
        tl.store(K + loc * 128 + c, k)
        tl.store(V + loc * 128 + c, tl.load(token + 1152 + c))


def run_packed_decode(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    q_buf: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    workspace: torch.Tensor,
    counter_buf: torch.Tensor,
    out: torch.Tensor,
    *,
    d_steps: int,
    scale: float,
    eps: float,
    pack_pages: bool = True,
) -> torch.Tensor:
    assert _trtllm_batch_decode is not None
    b = int(rows1.numel())
    pages = int(page_table.shape[1])
    block = max(16, triton.next_power_of_2(triton.cdiv(pages, d_steps))) if pack_pages else 16
    # Complete metadata preparation before launching trtllm-gen (a captured replay may increase
    # length by thousands of pages); overlap trtllm-gen tail with _packed_pad_kernel via PDL.
    _packed_prepare_kernel[(b * d_steps,)](
        qkv,
        qw.contiguous(),
        kw.contiguous(),
        k_pool,
        v_pool,
        req_to_token,
        rows1,
        starts,
        q_buf,
        page_table,
        lengths,
        qkv.stride(0),
        req_to_token.stride(0),
        D=d_steps,
        PAGES=pages,
        BLOCK=block,
        EPS=eps,
        GROUP=16,
        PACK_PAGES=pack_pages,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _trtllm_batch_decode(
        q_buf.view(-1, 8, 128),
        (k_pool.view(-1, 1, 16, 128), v_pool.view(-1, 1, 16, 128)),
        workspace,
        page_table,
        lengths,
        int(req_to_token.shape[1]),
        bmm1_scale=float(scale),
        bmm2_scale=1.0,
        out=out.view(-1, 8, 128),
        backend="trtllm-gen",
        q_len_per_req=d_steps,
        multi_ctas_kv_counter_buffer=counter_buf,
        enable_pdl=True,
    )
    _packed_pad_kernel[(triton.cdiv(b, 4), d_steps)](out, rows1, B=b, D=d_steps, G=4, num_warps=4, launch_pdl=True)
    return out


# ============================================================================
# Direct C++/TVM-FFI TllmGenFmhaRunner + L2 Cache-Band Page Alignment
# ============================================================================
_NATIVE_FMHA_SRC = r"""
#include "tvm_ffi_utils.h"
#include <flashinfer/trtllm/common.h>
#include <flashinfer/trtllm/fmha/decoder_impl_common.h>
#include <flashinfer/trtllm/fmha/fmhaRunner.cuh>
namespace flashinfer {
namespace trtllm_cubin_loader {
#include <flashinfer/cubin_loader.h>
}

int64_t create_runner() {
  return reinterpret_cast<int64_t>(new TllmGenFmhaRunner(
      DATA_TYPE_BF16, DATA_TYPE_BF16, DATA_TYPE_BF16));
}
void free_runner(int64_t handle) {
  delete reinterpret_cast<TllmGenFmhaRunner*>(handle);
}
void decode(int64_t handle, TensorView q, TensorView k, TensorView v,
            TensorView pages, TensorView lengths, TensorView counters,
            TensorView workspace, TensorView out, int64_t d, int64_t sm,
            double scale, bool multi_cta, bool enable_pdl) {
  TllmGenFmhaRunnerParams p{};
  p.qPtr = q.data_ptr();
  p.kPtr = k.data_ptr();
  p.vPtr = v.data_ptr();
  p.oPtr = out.data_ptr();
  p.kvPageIdxPtr = static_cast<int*>(pages.data_ptr());
  p.seqLensKvPtr = static_cast<int*>(lengths.data_ptr());
  p.mHeadDimQk = p.mHeadDimV = 128;
  p.mNumHeadsQPerKv = p.mNumHeadsQ = 8;
  p.mNumHeadsKv = 1;
  p.mBatchSize = pages.size(0);
  p.mMaxSeqLenQ = d;
  p.mSumOfSeqLensQ = p.mMaxSeqLenQ * p.mBatchSize;
  p.mMaxNumPagesPerSeqKv = pages.size(1);
  p.mNumTokensPerPage = 16;
  p.mMaxSeqLenKv = p.mMaxNumPagesPerSeqKv * 16;
  p.mNumPagesInMemPool = k.size(0) / 16;
  p.qStrideHeads = 128;
  p.qStrideTokens = 128 * p.mNumHeadsQ;
  p.kStrideKeysValues = p.vStrideKeysValues = 128;
  p.kStrideHeads = p.vStrideHeads = 16 * 128;
  p.kStrideBatch = p.vStrideBatch = 16 * 128;
  p.mMultiProcessorCount = sm;
  p.outputScale = p.mScaleSfKv = p.mScaleSfO = 1.f;
  p.scaleSoftmaxLog2 = scale * M_LOG2E;
  p.mChunkedAttentionSize = p.mAttentionWindowSize = INT_MAX;
  p.mQkvLayout = QkvLayout::PagedKv;
  p.mMaskType = TrtllmGenAttentionMaskType::Causal;
  p.mKernelType = FmhaKernelType::Generation;
  p.mTileScheduler = TileScheduler::Static;
  p.mUsesSharedPagedKvIdx = true;
  p.mMultiCtasKvMode = multi_cta;
  p.multiCtasKvCounterPtr = static_cast<int*>(counters.data_ptr());
  p.multiCtasKvScratchPtr = workspace.data_ptr();
  p.enable_pdl = enable_pdl;
  p.stream = get_stream(q.device());
  reinterpret_cast<TllmGenFmhaRunner*>(handle)->run(p);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(create_runner, create_runner);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(free_runner, free_runner);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(decode, decode);
}
"""


def load_native_fmha_launcher() -> Any | None:
    """Build/load the direct C++/TVM-FFI TllmGenFmhaRunner launcher (file-locked by FlashInfer JIT)."""
    if os.environ.get("RSINFER_DISABLE_NATIVE_FMHA_VERIFY", "0") == "1":
        return None
    try:
        from flashinfer.jit import env
        from flashinfer.jit.attention.modules import gen_trtllm_gen_fmha_module
        from flashinfer.jit.core import gen_jit_spec
        from flashinfer.jit.cubin_loader import setup_cubin_loader
        from flashinfer.jit.utils import write_if_different

        upstream = gen_trtllm_gen_fmha_module()
        name = "ergo_verify_" + hashlib.sha256(_NATIVE_FMHA_SRC.encode()).hexdigest()[:16]
        directory = Path(env.FLASHINFER_GEN_SRC_DIR) / name
        directory.mkdir(parents=True, exist_ok=True)
        cu = directory / "verify.cu"
        write_if_different(cu, _NATIVE_FMHA_SRC)
        spec = gen_jit_spec(
            name,
            [cu, env.FLASHINFER_CSRC_DIR / "fmhaReduction.cu"],
            extra_include_paths=[env.FLASHINFER_CSRC_DIR, *upstream.extra_include_dirs],
            extra_cuda_cflags=upstream.extra_cuda_cflags,
        )
        mod = spec.build_and_load()
        setup_cubin_loader(spec.get_library_path())
        return mod
    except Exception:
        return None


@triton.jit
def _align_history_native(
    Table, Rows, Pos, Pages, b, step,
    P: tl.constexpr, D: tl.constexpr, CAP: tl.constexpr, BAND: tl.constexpr, X: tl.constexpr,
):
    row = tl.load(Rows + b)
    pos = tl.where(row > 0, tl.load(Pos + b).to(tl.int32), 0)
    page = tl.arange(0, triton.next_power_of_2(P))
    # Align requests sharing physical pages at the same cache-band offset.
    # Only complete history pages are interchangeable under the NoPE causal mask.
    full = pos // 16
    ids = tl.load(Table + row * CAP + page * 16, page < full, 0) // 16
    anchor = tl.argmin(tl.where(page < full, ids % BAND, 0x7fffffff), 0)
    x = tl.arange(0, X)
    dest = (x // 16 * D + step) * 16 + x % 16
    rotated = (dest + anchor) % tl.maximum(full, 1)
    source = tl.where(dest < full, rotated, dest)
    valid = (row > 0) & (dest * 16 < pos + D)
    packed = tl.load(Table + row * CAP + source * 16, valid, 0) // 16
    tl.store(Pages + b * P + dest, packed, valid)


@triton.jit
def _prepare_native_kernel(
    QKV, QW, KW, K, V, Table, Rows, Pos, Q, Pages, Lengths, Out,
    B: tl.constexpr, D: tl.constexpr, P: tl.constexpr, STRIDE: tl.constexpr,
    CAP: tl.constexpr, QW_STRIDE: tl.constexpr, KW_STRIDE: tl.constexpr,
    EPS: tl.constexpr, G: tl.constexpr, X: tl.constexpr,
    BY_REQUEST: tl.constexpr, ALIGN: tl.constexpr, PACK_PAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    block = tl.program_id(0)
    step = tl.program_id(1)
    if PACK_PAGES and ALIGN:
        _align_history_native(Table, Rows, Pos, Pages, block, step, P, D, CAP, 8192, X)
    elif USE_PDL:
        tl.extra.cuda.gdc_wait()

    lane = tl.arange(0, G)
    head = tl.arange(0, G * 8)
    if BY_REQUEST:
        token = (block * G + lane) * D + step
        q_token = (block * G + head // 8) * D + step
    else:
        token = block * G + lane
        q_token = block * G + head // 8
    b = token // D
    s = token % D
    row = tl.load(Rows + b, b < B, 0)
    pos = tl.load(Pos + b, b < B, 0).to(tl.int32)
    live = row > 0
    if PACK_PAGES:
        length = tl.where(live, pos + D, 0)
        tl.store(Lengths + b, length, (b < B) & (s == 0))
        if not ALIGN:
            x = tl.arange(0, X)
            page = ((x // 8)[None, :] * D + s[:, None]) * 8 + (x % 8)[None, :]
            valid = page * 16 < length[:, None]
            ids = tl.load(Table + row[:, None] * CAP + page * 16, valid, 0) // 16
            tl.store(Pages + b[:, None] * P + page, ids, valid)

    c = tl.arange(0, 128)
    qrow = q_token * 8 + head % 8
    addr = QKV + (q_token * STRIDE + head % 8 * 128)[:, None] + c[None, :]
    q = tl.load(addr, q_token[:, None] < B * D, 0).to(tl.float32)
    q *= tl.rsqrt(tl.sum(q * q, 1) / 128.0 + EPS)[:, None]
    tl.store(Q + qrow[:, None] * 128 + c[None, :],
             q * tl.load(QW + c * QW_STRIDE)[None, :], q_token[:, None] < B * D)

    # FMHA skips rows with zero KV length. Clear their final destinations here.
    padding = tl.load(Rows + q_token // D, q_token < B * D, 1) == 0
    tl.store(Out + qrow[:, None] * 128 + c[None, :], 0.0, padding[:, None])

    addr = QKV + (token * STRIDE + 1024)[:, None] + c[None, :]
    k = tl.load(addr, live[:, None], 0).to(tl.float32)
    k *= tl.rsqrt(tl.sum(k * k, 1) / 128.0 + EPS)[:, None]
    slot = tl.load(Table + row * CAP + pos + s, live, 0).to(tl.int64)
    tl.store(K + slot[:, None] * 128 + c[None, :],
             k * tl.load(KW + c * KW_STRIDE)[None, :], live[:, None])
    tl.store(V + slot[:, None] * 128 + c[None, :],
             tl.load(addr + 128, live[:, None], 0), live[:, None])
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def run_native_packed_decode(
    native_mod: Any,
    native_handle: int,
    sm_count: int,
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    q_buf: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    workspace: torch.Tensor,
    counter_buf: torch.Tensor,
    out: torch.Tensor,
    *,
    d_steps: int,
    scale: float,
    eps: float,
    pack_pages: bool = True,
) -> torch.Tensor:
    b = int(rows1.numel())
    pages = int(page_table.shape[1])
    multi_cta = pages > 512 or b > 128
    align = pages > 512 and b >= 32
    by_request = align or b < 256
    group = 4 if (not align) and pages <= 512 and (b <= 16 or b >= 256) else 1
    if not pack_pages:
        # Without page-table packing, align is inactive and Lengths/Pages are already stable from layer 3.
        align = False
        by_request = b < 256
        group = 4 if pages <= 512 and (b <= 16 or b >= 256) else 1
    # Complete metadata preparation before launching trtllm-gen whenever Lengths/Pages are updated
    # or multi-CTA reduction is active (prevents PDL prologue from reading stale Lengths/Pages).
    use_pdl = (not pack_pages) and (not multi_cta)
    grid = (triton.cdiv(b, group), d_steps) if by_request else (triton.cdiv(b * d_steps, group), 1)
    page_group = 16 if align else 8
    x_pages = (page_group * triton.next_power_of_2(triton.cdiv(pages, d_steps * page_group))) if pack_pages else 8
    _prepare_native_kernel[grid](
        qkv, qw, kw, k_pool, v_pool, req_to_token, rows1, starts,
        q_buf, page_table, lengths, out,
        b, d_steps, pages, qkv.stride(0), req_to_token.stride(0),
        qw.stride(0), kw.stride(0), eps, group, x_pages,
        by_request, align, pack_pages, use_pdl,
        num_warps=8 if align else 4,
        enable_fp_fusion=False,
        launch_pdl=use_pdl,
    )
    native_mod.decode(
        native_handle,
        q_buf,
        k_pool,
        v_pool,
        page_table,
        lengths,
        counter_buf,
        workspace,
        out,
        d_steps,
        sm_count,
        float(scale),
        multi_cta,
        use_pdl,
    )
    return out


# ============================================================================
# B == 1 296-split BF16-partial PDL verify (2.00x at 48K)
# ============================================================================
@triton.jit
def _single_history_tile(q, K, V, table, pos, tile, N: tl.constexpr, SCALE: tl.constexpr):
    first = tile * N
    pages = first + 16 * tl.arange(0, N // 16)
    base = tl.load(table + pages.to(tl.int64), pages < pos, other=0)
    slot = tl.reshape(base[:, None] + tl.arange(0, 16)[None, :], (N,))
    addr = slot.to(tl.int64)[:, None] * 128 + tl.arange(0, 128)[None, :]
    valid = first + tl.arange(0, N) < pos
    k = tl.load(K + addr, valid[:, None], other=0)
    v = tl.load(V + addr, valid[:, None], other=0)
    scores = tl.dot(q, tl.trans(k)) * SCALE
    return tl.where(valid[None, :], scores, -float("inf")), v


@triton.jit
def _single_parts_kernel(
    QKV,
    QW,
    KW,
    K,
    V,
    Table,
    Rows,
    Pos,
    Part,
    Stats,
    STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    row = tl.load(Rows).to(tl.int64)
    pos = tl.load(Pos).to(tl.int32)
    z = tl.program_id(0).to(tl.int32)
    group = tl.program_id(1)
    if (row <= 0) | (z > tl.cdiv(pos, N)):
        return
    r = group * M + tl.arange(0, M)
    c = tl.arange(0, 128)
    table = Table + row * ROW_STRIDE
    x = tl.load(
        QKV + (r // 8).to(tl.int64)[:, None] * STRIDE + (r % 8).to(tl.int64)[:, None] * 128 + c[None, :],
        r[:, None] < D * 8,
        0,
    ).to(tl.float32)
    q = (x * tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 128.0) + EPS)[:, None] * tl.load(QW + c)[None, :]).to(tl.bfloat16)
    if z == 0:
        j = tl.arange(0, 16)
        ptr = QKV + j.to(tl.int64)[:, None] * STRIDE + 1024 + c[None, :]
        k = tl.load(ptr, j[:, None] < D, 0).to(tl.float32)
        k = (k * tl.rsqrt(tl.sum(k * k, 1) * (1.0 / 128.0) + EPS)[:, None] * tl.load(KW + c)[None, :]).to(tl.bfloat16)
        draft_v = tl.load(ptr + 128, j[:, None] < D, 0)
        slots = tl.load(table + (pos + j).to(tl.int64), j < D, 0).to(tl.int64)
        if group == 0:
            tl.store(K + slots[:, None] * 128 + c[None, :], k, j[:, None] < D)
            tl.store(V + slots[:, None] * 128 + c[None, :], draft_v, j[:, None] < D)
        draft_score = tl.dot(q, tl.trans(k)) * SCALE
        draft_score = tl.where((j[None, :] < D) & (j[None, :] <= r[:, None] // 8), draft_score, -float("inf"))
        m = tl.max(draft_score, 1)
        draft_p = tl.exp2(draft_score - m[:, None])
        l = tl.sum(draft_p, 1)
        a = tl.dot(draft_p.to(tl.bfloat16), draft_v)
    else:
        first = z - 1
        score, v = _single_history_tile(q, K, V, table, pos, first, N, SCALE)
        m = tl.max(score, 1)
        p = tl.exp2(score - m[:, None])
        l = tl.sum(p, 1)
        a = tl.dot(p.to(tl.bfloat16), v)
        for tile in range(first + S - 1, tl.cdiv(pos, N), S - 1):
            score, v = _single_history_tile(q, K, V, table, pos, tile, N, SCALE)
            nm = tl.maximum(m, tl.max(score, 1))
            p = tl.exp2(score - nm[:, None])
            w = tl.exp2(m - nm)
            m = nm
            l = l * w + tl.sum(p, 1)
            a = tl.dot(p.to(tl.bfloat16), v, a * w[:, None])
    i = r.to(tl.int64) * S + z
    tl.store(Part + i[:, None] * 128 + c[None, :], a.to(tl.bfloat16), r[:, None] < D * 8)
    tl.store(Stats + i * 2, m, r < D * 8)
    tl.store(Stats + i * 2 + 1, l, r < D * 8)


@triton.jit
def _single_reduce_kernel(
    Part,
    Stats,
    Rows,
    Pos,
    Out,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * C + tl.arange(0, C)
    if tl.load(Rows) > 0:
        pos = tl.load(Pos).to(tl.int32)
        z = tl.arange(0, S_PAD)
        valid = (z < S) & (z <= tl.cdiv(pos, N))
        i = r * S + z.to(tl.int64)
        m = tl.load(Stats + i * 2, valid, -float("inf"))
        l = tl.load(Stats + i * 2 + 1, valid, 0.0)
        w = tl.exp2(m - tl.max(m, 0))
        a = tl.load(Part + i[:, None] * 128 + c[None, :], valid[:, None], 0.0).to(tl.float32)
        val = tl.sum(a * w[:, None], 0) / tl.sum(l * w, 0)
    else:
        val = tl.full((C,), 0.0, tl.float32)
    tl.store(Out + r * 128 + c, val.to(tl.bfloat16))


def run_single_pdl(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    part: torch.Tensor,
    stats: torch.Tensor,
    out: torch.Tensor,
    *,
    d_steps: int,
    scale: float,
    eps: float,
    splits: int = 296,
    block_m: int | None = None,
    block_n: int = 64,
    channels: int = 16,
    reduce_warps: int = 4,
) -> torch.Tensor:
    """2-launch BF16-partial Blackwell PDL verify for B == 1 (17-split compact for <=8K, 296-split for >8K)."""
    m_blk = block_m if block_m is not None else max(16, triton.next_power_of_2(d_steps * 8))
    groups = triton.cdiv(d_steps * 8, m_blk)
    _single_parts_kernel[(splits, groups)](
        qkv,
        qw.contiguous(),
        kw.contiguous(),
        k_pool,
        v_pool,
        req_to_token,
        rows1,
        starts,
        part,
        stats,
        STRIDE=qkv.stride(0),
        ROW_STRIDE=req_to_token.stride(0),
        D=d_steps,
        SCALE=float(scale) * _LOG2E,
        EPS=eps,
        S=splits,
        M=m_blk,
        N=block_n,
        enable_fp_fusion=False,
        num_warps=4,
        num_stages=1,
        launch_pdl=True,
    )
    _single_reduce_kernel[(d_steps * 8, 128 // channels)](
        part,
        stats,
        rows1,
        starts,
        out,
        S=splits,
        S_PAD=triton.next_power_of_2(splits),
        N=block_n,
        C=channels,
        num_warps=reduce_warps,
        launch_pdl=True,
    )
    return out


# ============================================================================
# Small-batch (B <= 4) 2-launch fused QK-norm + KV scatter + Split-K verify
# ============================================================================
@triton.jit
def _small_history_tile(
    q,
    K,
    V,
    table,
    start,
    tile,
    N: tl.constexpr,
    PAGE: tl.constexpr,
    scale: tl.constexpr,
    FULL: tl.constexpr,
):
    j = tile * N + tl.arange(0, N)
    if PAGE == 16:
        pg = tile * N + tl.arange(0, N // 16) * 16
        if FULL:
            base = tl.load(table + pg.to(tl.int64))
        else:
            base = tl.load(table + pg.to(tl.int64), pg < start, other=0)
        slot = tl.reshape(base[:, None] + tl.arange(0, 16)[None, :], (N,))
    else:
        if FULL:
            slot = tl.load(table + j.to(tl.int64))
        else:
            slot = tl.load(table + j.to(tl.int64), j < start, other=0)
    addr = slot.to(tl.int64)[:, None] * 128 + tl.arange(0, 128)[None, :]
    if FULL:
        k = tl.load(K + addr)
        v = tl.load(V + addr)
    else:
        k = tl.load(K + addr, j[:, None] < start, other=0)
        v = tl.load(V + addr, j[:, None] < start, other=0)
    scores = tl.dot(q, tl.trans(k)) * scale
    if not FULL:
        scores = tl.where(j[None, :] < start, scores, -float("inf"))
    return scores, v


@triton.jit
def _small_fused_verify_kernel(
    QKV,
    QW,
    KW,
    K,
    V,
    Table,
    Rows,
    Starts,
    Part,
    Stats,
    stride,
    row_stride,
    scale: tl.constexpr,
    eps: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PAGE: tl.constexpr,
):
    z = tl.program_id(0)
    group = tl.program_id(1)
    b = tl.program_id(2)
    row = tl.load(Rows + b).to(tl.int64)
    start = tl.where(row > 0, tl.load(Starts + b), 0).to(tl.int32)
    tiles = tl.cdiv(start, N)
    if (z == 0) | (z <= tiles):
        r = group * M + tl.arange(0, M)
        c = tl.arange(0, 128)
        qptr = QKV + (b * D + r // 8).to(tl.int64)[:, None] * stride + (r % 8)[:, None] * 128 + c[None, :]
        raw = tl.load(qptr, r[:, None] < D * 8, other=0).to(tl.float32)
        iw = tl.rsqrt(tl.sum(raw * raw, 1) * (1.0 / 128.0) + eps)
        q = (raw * iw[:, None] * tl.load(QW + c)[None, :]).to(tl.bfloat16)
        m = tl.full((M,), -float("inf"), tl.float32)
        l = tl.full((M,), 0.0, tl.float32)
        a = tl.full((M, 128), 0.0, tl.float32)
        table = Table + row * row_stride
        if z == 0:
            t = tl.arange(0, 16)
            kp = QKV + (b * D + t[:, None]).to(tl.int64) * stride + 1024 + c[None, :]
            k = tl.load(kp, t[:, None] < D, other=0).to(tl.float32)
            ki = tl.rsqrt(tl.sum(k * k, 1) * (1.0 / 128.0) + eps)
            kq = (k * ki[:, None] * tl.load(KW + c)[None, :]).to(tl.bfloat16)
            draft_v = tl.load(kp + 128, t[:, None] < D, other=0)
            if (row > 0) & (group == 0):
                slots = tl.load(table + (start + t).to(tl.int64), t < D, other=0)
                addr = slots.to(tl.int64)[:, None] * 128 + c[None, :]
                tl.store(K + addr, kq, t[:, None] < D)
                tl.store(V + addr, draft_v, t[:, None] < D)
            draft_scores = tl.dot(q, tl.trans(kq)) * scale
            draft_scores = tl.where(
                (t[None, :] <= (r // 8)[:, None]) & (row > 0) & (t[None, :] < D),
                draft_scores,
                -float("inf"),
            )
            m = tl.max(draft_scores, 1)
            draft_p = tl.exp2(draft_scores - tl.where(row > 0, m, 0.0)[:, None])
            l = tl.sum(draft_p, 1)
            a = tl.dot(draft_p.to(tl.bfloat16), draft_v)
        else:
            first = z - 1
            if (first + 1) * N <= start:
                scores, v = _small_history_tile(q, K, V, table, start, first, N, PAGE, scale, True)
            else:
                scores, v = _small_history_tile(q, K, V, table, start, first, N, PAGE, scale, False)
            m = tl.max(scores, 1)
            p = tl.exp2(scores - m[:, None])
            l = tl.sum(p, 1)
            a = tl.dot(p.to(tl.bfloat16), v)
            for tile in range(first + S - 1, tiles, S - 1):
                if (tile + 1) * N <= start:
                    scores, v = _small_history_tile(q, K, V, table, start, tile, N, PAGE, scale, True)
                else:
                    scores, v = _small_history_tile(q, K, V, table, start, tile, N, PAGE, scale, False)
                nm = tl.maximum(m, tl.max(scores, 1))
                p = tl.exp2(scores - nm[:, None])
                alpha = tl.exp2(m - nm)
                m = nm
                l = l * alpha + tl.sum(p, 1)
                a = tl.dot(p.to(tl.bfloat16), v, a * alpha[:, None])
        idx = (b * S + z) * D * 8 + r
        tl.store(Part + idx[:, None] * 128 + c[None, :], a, r[:, None] < D * 8)
        tl.store(Stats + idx * 2, m, r < D * 8)
        tl.store(Stats + idx * 2 + 1, l, r < D * 8)


@triton.jit
def _small_reduce_kernel(
    Part,
    Stats,
    Rows,
    Starts,
    Out,
    R: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
):
    r = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.program_id(2) * C + tl.arange(0, C)
    start = tl.where(tl.load(Rows + b) > 0, tl.load(Starts + b), 0)
    z = tl.arange(0, triton.next_power_of_2(S))
    valid = (z < S) & (z <= tl.cdiv(start, N))
    idx = (b * S + z) * R + r
    m = tl.load(Stats + idx * 2, valid, other=-float("inf"))
    l = tl.load(Stats + idx * 2 + 1, valid, other=0.0)
    top = tl.max(m, 0)
    w = tl.exp2(m - tl.where(top == -float("inf"), 0.0, top))
    denom = tl.sum(w * l, 0)
    a = tl.load(Part + idx[:, None] * 128 + c[None, :], valid[:, None], other=0.0)
    v = tl.sum(a * w[:, None], 0) / tl.where(denom > 0.0, denom, 1.0)
    tl.store(Out + (b * R + r) * 128 + c, v)


@triton.jit
def _tmem_combine_kernel(Part, Stats, Out, R: tl.constexpr, S: tl.constexpr, C: tl.constexpr):
    b = tl.program_id(1)
    r = tl.program_id(0)
    s = tl.arange(0, triton.next_power_of_2(S))
    c = tl.program_id(2) * C + tl.arange(0, C)
    idx = (b * S + s) * R + r
    m = tl.load(Stats + idx * 2, s < S, other=-float("inf"))
    l = tl.load(Stats + idx * 2 + 1, s < S, other=0.0)
    top = tl.max(m, 0)
    w = tl.exp2(m - tl.where(top == -float("inf"), 0.0, top))
    denom = tl.sum(w * l, 0)
    a = tl.load(Part + idx[:, None] * 128 + c[None, :], s[:, None] < S, other=0.0)
    val = tl.sum(a * w[:, None], 0) / tl.where(denom > 0.0, denom, 1.0)
    tl.store(Out + (b * R + r) * 128 + c, val)


@triton.jit
def _group_combine_lse_kernel(Part, LSE, Out, R: tl.constexpr, S: tl.constexpr, G: tl.constexpr):
    b = tl.program_id(1)
    r = tl.program_id(0) * G + tl.arange(0, G)
    s = tl.arange(0, triton.next_power_of_2(S))
    c = tl.arange(0, 128)
    idx = (b * S + s[:, None]) * R + r[None, :]
    valid = (s[:, None] < S) & (r[None, :] < R)
    lse = tl.load(LSE + idx, valid, other=-float("inf"))
    top = tl.max(lse, 0)
    w = tl.exp2(lse - tl.where(top == -float("inf"), 0.0, top)[None, :])
    a = tl.load(Part + idx[:, :, None] * 128 + c[None, None, :], valid[:, :, None], other=0.0)
    d = tl.sum(w, 0)
    val = tl.sum(a * w[:, :, None], 0) / tl.where(d > 0.0, d, 1.0)[:, None]
    tl.store(Out + (b * R + r[:, None]) * 128 + c[None, :], val, r[:, None] < R)


# ============================================================================
# High-batch (B >= 64, page_size=16) SM103 Gluon 2D-TMA + tcgen05 TMEM verify
# ============================================================================
if _GLUON_TMEM_OK:
    @_gluon.jit
    def _tmem_prefetch(K, V, table, tile, length, k0, k1, v0, v1, bar, N: _gl.constexpr):
        _mbarrier.expect(bar, N * 128 * 4)
        for p in _gl.static_range(N // 16):
            off = tile * N + p * 16
            slot = _gl.load(table + off, off < length, other=K.shape[0])
            _tma.async_load(K, [slot, 0], bar, k0.slice(p * 16, 16))
            _tma.async_load(K, [slot, 64], bar, k1.slice(p * 16, 16))
            _tma.async_load(V, [slot, 0], bar, v0.slice(p * 16, 16))
            _tma.async_load(V, [slot, 64], bar, v1.slice(p * 16, 16))

    @_gluon.jit
    def _tmem_attend_kernel(
        Q,
        K,
        V,
        Table,
        Rows,
        Starts,
        Part,
        Stats,
        Out,
        stride,
        scale: _gl.constexpr,
        D: _gl.constexpr,
        S: _gl.constexpr,
        N: _gl.constexpr,
        W: _gl.constexpr,
        STAGES: _gl.constexpr,
    ):
        split = _gl.program_id(0)
        b = _gl.program_id(1)
        row = _gl.load(Rows + b)
        start = _gl.load(Starts + b).to(_gl.int32)
        length = _gl.where(row > 0, start + D, 0)
        ntiles = _gl.cdiv(length, N)
        lo = split * ntiles // S
        hi = (split + 1) * ntiles // S
        table = Table + row * stride
        M: _gl.constexpr = 128
        io: _gl.constexpr = _gl.BlockedLayout([1, 8], [4, 8], [W, 1], [1, 0])
        rr = _gl.arange(0, M, layout=_gl.SliceLayout(1, io))
        cc = _gl.arange(0, 64, layout=_gl.SliceLayout(0, io))
        qptr = Q + ((b * D * 8 + rr[:, None]) * 128 + cc[None, :])
        sm: _gl.constexpr = _gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
        q0 = _gl.allocate_shared_memory(_gl.bfloat16, [M, 64], sm)
        q1 = _gl.allocate_shared_memory(_gl.bfloat16, [M, 64], sm)
        q0.store(_gl.load(qptr, rr[:, None] < D * 8, other=0))
        q1.store(_gl.load(qptr + 64, rr[:, None] < D * 8, other=0))
        k0 = _gl.allocate_shared_memory(_gl.bfloat16, [STAGES, N, 64], sm)
        k1 = _gl.allocate_shared_memory(_gl.bfloat16, [STAGES, N, 64], sm)
        v0 = _gl.allocate_shared_memory(_gl.bfloat16, [STAGES, N, 64], sm)
        v1 = _gl.allocate_shared_memory(_gl.bfloat16, [STAGES, N, 64], sm)
        pl: _gl.constexpr = _gl.NVMMASharedLayout.get_default_for([M, N], _gl.bfloat16)
        ps = _gl.allocate_shared_memory(_gl.bfloat16, [M, N], pl)
        bar_layout: _gl.constexpr = _gl.SwizzledSharedLayout(1, 1, 1, [0])
        bars = _gl.allocate_shared_memory(_gl.int64, [STAGES, 1], bar_layout)
        for i in _gl.static_range(STAGES):
            _mbarrier.init(bars.index(i), count=1)
        ready = _gl.allocate_shared_memory(_gl.int64, [1], bar_layout)
        _mbarrier.init(ready, count=1)
        _fence_async_shared()
        qkl: _gl.constexpr = _TensorMemoryLayout([M, N], col_stride=1)
        pvl: _gl.constexpr = _TensorMemoryLayout([M, 64], col_stride=1)
        score = _allocate_tensor_memory(_gl.float32, [M, N], qkl)
        pv0 = _allocate_tensor_memory(_gl.float32, [M, 64], pvl)
        pv1 = _allocate_tensor_memory(_gl.float32, [M, 64], pvl)
        sr: _gl.constexpr = score.get_reg_layout()
        vr: _gl.constexpr = pv0.get_reg_layout()
        m = _gl.full((M,), -float("inf"), _gl.float32, layout=_gl.SliceLayout(1, sr))
        denom = _gl.full((M,), 0.0, _gl.float32, layout=_gl.SliceLayout(1, sr))
        a0 = _gl.full((M, 64), 0.0, _gl.float32, layout=vr)
        a1 = _gl.full((M, 64), 0.0, _gl.float32, layout=vr)
        r = _gl.arange(0, M, layout=_gl.SliceLayout(1, sr))
        j = _gl.arange(0, N, layout=_gl.SliceLayout(0, sr))
        for i in _gl.static_range(STAGES - 1):
            if lo + i < hi:
                _tmem_prefetch(
                    K, V, table, lo + i, length,
                    k0.index(i), k1.index(i), v0.index(i), v1.index(i), bars.index(i), N,
                )
        for it in range(hi - lo):
            pre = it + STAGES - 1
            buf = pre % STAGES
            if lo + pre < hi:
                _tmem_prefetch(
                    K, V, table, lo + pre, length,
                    k0.index(buf), k1.index(buf), v0.index(buf), v1.index(buf), bars.index(buf), N,
                )
            cur = it % STAGES
            _mbarrier.wait(bars.index(cur), (it // STAGES) & 1)
            _tcgen05_mma(q0, k0.index(cur).permute((1, 0)), score, use_acc=False)
            _tcgen05_mma(q1, k1.index(cur).permute((1, 0)), score, use_acc=True)
            _tcgen05_commit(ready)
            _mbarrier.wait(ready, 0)
            logits = score.load() * scale
            pos = (lo + it) * N + j
            logits = _gl.where(
                (pos[None, :] <= (start + r // 8)[:, None]) & (pos[None, :] < length),
                logits,
                -float("inf"),
            )
            nm = _gl.maximum(m, _gl.max(logits, 1))
            shift = _gl.where(nm == -float("inf"), 0.0, nm)
            alpha = _gl.exp2(m - shift)
            prob = _gl.exp2(logits - shift[:, None])
            ps.store(prob.to(_gl.bfloat16))
            _fence_async_shared()
            _tcgen05_mma(ps, v0.index(cur), pv0, use_acc=False)
            _tcgen05_mma(ps, v1.index(cur), pv1, use_acc=False)
            _tcgen05_commit(ready)
            denom = denom * alpha + _gl.sum(prob, 1)
            m = nm
            factor = _gl.convert_layout(alpha, _gl.SliceLayout(1, vr))
            _mbarrier.wait(ready, 1)
            a0 = a0 * factor[:, None] + pv0.load()
            a1 = a1 * factor[:, None] + pv1.load()
        for i in _gl.static_range(STAGES):
            _mbarrier.invalidate(bars.index(i))
        _mbarrier.invalidate(ready)
        if S == 1:
            inv = _gl.convert_layout(1.0 / _gl.where(denom > 0.0, denom, 1.0), _gl.SliceLayout(1, vr))
            a0 *= inv[:, None]
            a1 *= inv[:, None]
            ptr = Out + ((b * D * 8 + rr[:, None]) * 128 + cc[None, :])
        else:
            idx = (b * S + split) * D * 8 + rr
            ptr = Part + idx[:, None] * 128 + cc[None, :]
            _gl.store(Stats + idx * 2, _gl.convert_layout(m, _gl.SliceLayout(1, io)), rr < D * 8)
            _gl.store(Stats + idx * 2 + 1, _gl.convert_layout(denom, _gl.SliceLayout(1, io)), rr < D * 8)
        _gl.store(ptr, _gl.convert_layout(a0, io), rr[:, None] < D * 8)
        _gl.store(ptr + 64, _gl.convert_layout(a1, io), rr[:, None] < D * 8)


def run_small_fused(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kp: torch.Tensor,
    vp: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    part: torch.Tensor,
    stats: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    eps: float,
    d_steps: int,
    splits: int,
    block_m: int,
    block_n: int,
    page_size: int,
    warps: int,
) -> torch.Tensor:
    b = int(rows1.numel())
    _small_fused_verify_kernel[(splits, triton.cdiv(d_steps * 8, block_m), b)](
        qkv,
        qw.contiguous(),
        kw.contiguous(),
        kp,
        vp,
        req_to_token,
        rows1,
        starts,
        part,
        stats,
        qkv.stride(0),
        req_to_token.stride(0),
        scale * _LOG2E,
        eps,
        d_steps,
        splits,
        block_m,
        block_n,
        page_size,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    c = min(64, max(16, 1024 // triton.next_power_of_2(splits)))
    _small_reduce_kernel[(d_steps * 8, b, 128 // c)](
        part, stats, rows1, starts, out, d_steps * 8, splits, block_n, c, num_warps=4
    )
    return out


def run_tmem_attend(
    q: torch.Tensor,
    kp: torch.Tensor,
    vp: torch.Tensor,
    req_to_token: torch.Tensor,
    rows1: torch.Tensor,
    starts: torch.Tensor,
    part: torch.Tensor,
    stats: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    d_steps: int,
    splits: int,
    block_n: int,
    warps: int,
    stages: int = 2,
) -> torch.Tensor:
    sm = _NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    kd = _TensorDescriptor.from_tensor(kp.view(-1, 128), [16, 64], sm)
    vd = _TensorDescriptor.from_tensor(vp.view(-1, 128), [16, 64], sm)
    _tmem_attend_kernel[(splits, int(rows1.numel()))](
        q,
        kd,
        vd,
        req_to_token,
        rows1,
        starts,
        part,
        stats,
        out,
        req_to_token.stride(0),
        scale * _LOG2E,
        d_steps,
        splits,
        block_n,
        warps,
        stages,
        num_warps=warps,
    )
    if splits > 1:
        c = min(128, max(16, 2048 // triton.next_power_of_2(splits)))
        _tmem_combine_kernel[(d_steps * 8, int(rows1.numel()), 128 // c)](
            part, stats, out, d_steps * 8, splits, c, num_warps=4
        )
    return out


def run_group_combine_lse(
    part: torch.Tensor, lse: torch.Tensor, out: torch.Tensor, b: int, d_steps: int, splits: int
) -> torch.Tensor:
    _group_combine_lse_kernel[(triton.cdiv(d_steps * 8, 8), b)](part, lse, out, d_steps * 8, splits, 8, num_warps=4)
    return out
