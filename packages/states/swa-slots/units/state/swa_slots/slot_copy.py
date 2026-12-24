# SPDX-License-Identifier: Apache-2.0
"""Fused slot copy and zero kernels across per-layer state tensors.
Disjoint slot moves use a single device grid across the per-layer tensors.
"""

from functools import cache
from typing import Any

import torch

from core.common.pinned import PinnedRing

_triton_mod: Any = None
_slot_copy_1_u64_kernel: Any = None
_slot_copy_u64_kernel: Any = None
try:
    import triton as _triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @(_triton.jit(do_not_specialize=["src", "dst"]))  # pyright: ignore[reportUntypedFunctionDecorator]
    def _slot_copy_1_u64_kernel_impl(
        ptrs_ptr,
        qwords_ptr,
        src,
        dst,
        BLOCK_Q: tl.constexpr,
    ):
        """Zero-H2D single-move/clear kernel (src < 0 clears dst)."""
        pid_t = tl.program_id(0)
        pid_f = tl.program_id(1)
        nq = tl.load(qwords_ptr + pid_f)
        offs = pid_t * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask = offs < nq
        base_bytes = tl.load(ptrs_ptr + pid_f)
        dst_p = (base_bytes + dst * nq * 8).to(tl.pointer_type(tl.uint64))
        if src < 0:
            tl.store(dst_p + offs, tl.zeros((BLOCK_Q,), dtype=tl.uint64), mask=mask)
        else:
            src_p = (base_bytes + src * nq * 8).to(tl.pointer_type(tl.uint64))
            val = tl.load(src_p + offs, mask=mask)
            tl.store(dst_p + offs, val, mask=mask)

    @(_triton.jit)  # pyright: ignore[reportUntypedFunctionDecorator]
    def _slot_copy_u64_kernel_impl(
        ptrs_ptr,
        qwords_ptr,
        srcs_ptr,
        dsts_ptr,
        BLOCK_Q: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_f = tl.program_id(1)
        pid_m = tl.program_id(2)
        nq = tl.load(qwords_ptr + pid_f)
        offs = pid_t * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask = offs < nq
        base_bytes = tl.load(ptrs_ptr + pid_f)
        src = tl.load(srcs_ptr + pid_m)
        dst = tl.load(dsts_ptr + pid_m)
        dst_p = (base_bytes + dst * nq * 8).to(tl.pointer_type(tl.uint64))
        if src < 0:
            tl.store(dst_p + offs, tl.zeros((BLOCK_Q,), dtype=tl.uint64), mask=mask)
        else:
            src_p = (base_bytes + src * nq * 8).to(tl.pointer_type(tl.uint64))
            val = tl.load(src_p + offs, mask=mask)
            tl.store(dst_p + offs, val, mask=mask)

    _triton_mod = _triton
    _slot_copy_1_u64_kernel = _slot_copy_1_u64_kernel_impl
    _slot_copy_u64_kernel = _slot_copy_u64_kernel_impl
except ImportError:
    pass

_HAS_TRITON: bool = _triton_mod is not None


def triton_clone_and_zero(
    buffers: list[torch.Tensor],
    moves: list[tuple[int, int]],
    zeros: list[int],
    *,
    meta_cache: tuple[int, torch.Tensor, torch.Tensor, int, PinnedRing] | None = None,
    generation: int = 0,
) -> tuple[int, torch.Tensor, torch.Tensor, int, PinnedRing] | None:
    """Single-launch non-blocking Triton uint64 slot copy/zero across all SWA layers."""
    if not _HAS_TRITON or not buffers or (not moves and not zeros):
        return meta_cache
    dev = buffers[0].device
    if dev.type != "cuda":
        return meta_cache
    if (
        meta_cache is None
        or meta_cache[0] != generation
        or meta_cache[1].device != dev
        or meta_cache[1].numel() != len(buffers)
    ):
        ptrs: list[int] = []
        qwords: list[int] = []
        for buf in buffers:
            if not buf.is_contiguous() or buf.device != dev or buf.ndim < 1 or buf.shape[0] <= 0:
                return None
            slot_bytes = (buf.numel() // buf.shape[0]) * buf.element_size()
            if (slot_bytes & 7) != 0 or (buf.data_ptr() & 7) != 0:
                return None
            ptrs.append(buf.data_ptr())
            qwords.append(slot_bytes // 8)
        ptrs_t = torch.tensor(ptrs, dtype=torch.int64).pin_memory().to(dev, non_blocking=True)
        qw_t = torch.tensor(qwords, dtype=torch.int64).pin_memory().to(dev, non_blocking=True)
        max_q = max(qwords, default=0)
        meta_cache = (generation, ptrs_t, qw_t, max_q, PinnedRing())
    _, ptrs_t, qw_t, max_q, pins = meta_cache
    if max_q == 0:
        return meta_cache
    all_srcs: list[int] = []
    all_dsts: list[int] = []
    for s, d in moves:
        if s != d:
            all_srcs.append(int(s))
            all_dsts.append(int(d))
    for d in zeros:
        all_srcs.append(-1)
        all_dsts.append(int(d))
    n_ops = len(all_dsts)
    if n_ops == 0:
        return meta_cache
    block_q = 1024
    if n_ops == 1:
        _slot_copy_1_u64_kernel[(_triton_mod.cdiv(max_q, block_q), len(buffers))](
            ptrs_t, qw_t, all_srcs[0], all_dsts[0], BLOCK_Q=block_q, num_warps=4
        )
        return meta_cache
    s_t, d_t = pins.upload(torch.tensor([all_srcs, all_dsts], dtype=torch.int64), dev)
    _slot_copy_u64_kernel[(_triton_mod.cdiv(max_q, block_q), len(buffers), n_ops)](
        ptrs_t, qw_t, s_t, d_t, BLOCK_Q=block_q, num_warps=4
    )
    return meta_cache

SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace {
constexpr int kFields = 64, kMoves = 64, kTile = 8192;
struct Field { uint8_t* data; int64_t bytes; };
struct Move { int64_t src, dst; };
struct Fields { Field f[kFields]; };
struct Moves { Move m[kMoves]; };

// Descriptors and slot IDs travel in the launch parameters. Reading them requires no
// staging tensor or host/device synchronization. A block owns one tile of one destination.
__global__ void slot_tiles(const Fields fields, const Moves moves) {
  const Field field = fields.f[blockIdx.y];
  const Move move = moves.m[blockIdx.z];
  const int64_t offset = static_cast<int64_t>(blockIdx.x) * kTile;
  if (offset >= field.bytes) return;
  const int n = static_cast<int>(field.bytes - offset < kTile ? field.bytes - offset : kTile);
  auto* dst = field.data + move.dst * field.bytes + offset;
  const auto* src = move.src < 0 ? nullptr : field.data + move.src * field.bytes + offset;
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | n) & 15) == 0) {
    auto* d = reinterpret_cast<uint4*>(dst);
    const auto* s = reinterpret_cast<const uint4*>(src);
    for (int i = threadIdx.x; i < n / 16; i += blockDim.x)
      d[i] = s ? s[i] : make_uint4(0, 0, 0, 0);
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src ? src[i] : 0;
  }
}

void launch(const std::vector<Field>& fields, const std::vector<Move>& moves, cudaStream_t stream) {
  for (size_t fi = 0; fi < fields.size(); fi += kFields) {
    Fields group{};
    const auto nfields = std::min<size_t>(kFields, fields.size() - fi);
    int64_t largest = 0;
    for (size_t j = 0; j < nfields; ++j) {
      group.f[j] = fields[fi + j];
      largest = std::max(largest, group.f[j].bytes);
    }
    if (largest == 0) continue;
    for (size_t mi = 0; mi < moves.size(); mi += kMoves) {
      Moves batch{};
      const auto n = std::min<size_t>(kMoves, moves.size() - mi);
      std::copy_n(moves.begin() + mi, n, batch.m);
      slot_tiles<<<dim3((largest + kTile - 1) / kTile, nfields, n), 128, 0, stream>>>(group, batch);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
}
} // namespace

void clone_and_zero(const std::vector<torch::Tensor>& buffers,
                    const std::vector<std::pair<int64_t, int64_t>>& moves,
                    const std::vector<int64_t>& zeros) {
  if (buffers.empty() || (moves.empty() && zeros.empty())) return;
  const auto device = buffers.front().device();
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream();
  std::vector<Field> fields;
  fields.reserve(buffers.size());
  int64_t capacity = INT64_MAX;
  for (const auto& buf : buffers) {
    TORCH_CHECK(buf.device() == device && buf.dim() >= 1 && buf.is_contiguous() && buf.size(0) > 0,
                "expected contiguous slot tensors on one CUDA device");
    capacity = std::min(capacity, buf.size(0));
    fields.push_back({static_cast<uint8_t*>(buf.data_ptr()), buf.numel() / buf.size(0) * buf.element_size()});
  }
  std::vector<Move> copies, clears;
  std::unordered_set<int64_t> dsts;
  bool ordered = false;
  for (const auto& [s, d] : moves) {
    TORCH_CHECK(s >= 0 && s < capacity && d >= 0 && d < capacity, "invalid slot copy");
    if (s == d) continue;
    if (!dsts.insert(d).second) ordered = true;
    copies.push_back({s, d});
  }
  for (const auto& move : copies) if (dsts.count(move.src)) ordered = true;
  dsts.clear();
  for (int64_t d : zeros) {
    TORCH_CHECK(d >= 0 && d < capacity, "invalid slot clear");
    if (dsts.insert(d).second) clears.push_back({-1, d});
  }
  if (ordered) {
    // Preserve ordered read-after-write and last-write semantics for the generic primitive.
    for (const auto& f : fields) for (const auto& m : copies)
      C10_CUDA_CHECK(cudaMemcpyAsync(f.data + m.dst * f.bytes, f.data + m.src * f.bytes,
                                     f.bytes, cudaMemcpyDeviceToDevice, stream));
  } else if (!copies.empty()) {
    launch(fields, copies, stream);
  }
  if (!clears.empty()) {
    launch(fields, clears, stream);
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("clone_and_zero", &clone_and_zero);
}
"""


@cache
def operator() -> Any:
    from kernels.native_build import build_cuda_extension

    return build_cuda_extension("rsinfer_swa_slots", "slot_copy.cu", SOURCE)
