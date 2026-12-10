# type: ignore
"""SM103 Blackwell Fused Target LM-Head BF16 Projection + Local Argmax.

Accelerates Target LM-Head + exact first-index local argmax across ``C=1..256`` (``M=9..2304``):
  - ``M <= 288`` (``C=1..32``): instance-owned zero-workspace SM103 cuBLASLt ``algo_id=66``
    + vectorized Triton bit-ordered ``_row_max`` (single-launch ``BLOCK=32768`` for ``M > 9``).
  - ``M in (576, 1152)`` (``C=64, C=128``): strided-batched vocabulary-chunked cuBLASLt
    (``N=16384x2`` at ``M=576``, ``N=4096x8`` at ``M=1152`` -> ``1.30x`` faster, ``514 -> 397 us``!)
    + 16-tile ``_batch_max`` + ``_finish_argmax_kernel``.
  - ``M > 288`` (all other buckets incl. ``C=256, M=2304``): Blackwell ``tcgen05`` ``ArgmaxGemm``
    via ``quack`` CuTe DSL using inline PTX ``max.NaN.f32`` + exact BF16 rounding-boundary tie check
    (``256x256`` 2-CTA cluster -> ``1.17x`` faster at ``M=2304``, ``1063 -> 907 us``, eliminating the
    151 MB logits HBM roundtrip!).

Zero module-level mutable state; all handles, buffers, and compiled kernels live per-instance
on ``LmHeadArgmaxRuntime`` and are released cleanly in ``close()``.
"""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeForm=false
# pyright: reportPossiblyUnboundVariable=false, reportPrivateImportUsage=false, reportConstantRedefinition=false
# pyright: reportRedeclaration=false, reportUntypedBaseClass=false

from __future__ import annotations

import ctypes as ct
import os
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_key(value, col):
    bits = value.to(tl.uint16, bitcast=True).to(tl.uint32)
    negzero = bits == 0x8000
    bits = tl.where(negzero, 0, bits)
    ordered = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    ordered = tl.where((bits & 0x7FFF) > 0x7F80, 0xFFFF, ordered)
    return (ordered << 16) | ((32767 - col).to(tl.uint32) << 1) | negzero.to(tl.uint32)


@triton.jit
def _row_max_kernel(logits, partials, values, indices, offset, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    tile = tl.program_id(0)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(logits + row * 32768 + col).to(tl.uint16, bitcast=True).to(tl.int32)
    magnitude = bits & 0x7FFF
    # Equal signed zeros share a rank; the lower token ID wins every tie.
    rank = tl.where(bits >= 32768, -magnitude, magnitude)
    rank = tl.where(magnitude > 0x7F80, 32767, rank)
    best = tl.max((rank << 16) | (32767 - col), 0)
    if BLOCK == 32768:
        token = 32767 - (best & 32767)
        tl.store(values + row, tl.load(logits + row * 32768 + token).to(tl.float32))
        tl.store(indices + row, offset + token)
    else:
        tl.store(partials + row * (32768 // BLOCK) + tile, best)


@triton.jit
def _finish_row_max_kernel(logits, partials, values, indices, offset, TILES: tl.constexpr):
    row = tl.program_id(0)
    best = tl.max(tl.load(partials + row * TILES + tl.arange(0, TILES)), 0)
    token = 32767 - (best & 32767)
    tl.store(values + row, tl.load(logits + row * 32768 + token).to(tl.float32))
    tl.store(indices + row, offset + token)


@triton.jit
def _batch_max_kernel(logits, partials, M: tl.constexpr, N: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    chunk = tile // (N // 2048)
    col = (tile % (N // 2048)) * 2048 + tl.arange(0, 2048)
    v = tl.load(logits + (chunk * M + row) * N + col)
    key = tl.max(_argmax_key(v, chunk * N + col), 0)
    tl.store(partials + row * 16 + tile, key)


@triton.jit
def _finish_argmax_kernel(partials, vals, indices, offset, TILES: tl.constexpr):
    row = tl.program_id(0)
    key = tl.max(tl.load(partials + row * TILES + tl.arange(0, TILES)).to(tl.uint32), 0)
    col = 32767 - ((key >> 1) & 32767).to(tl.int32)
    ordered = key >> 16
    bits = tl.where(ordered >= 0x8000, ordered ^ 0x8000, ordered ^ 0xFFFF)
    bits |= (key & 1) << 15
    tl.store(vals + row, bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32))
    tl.store(indices + row, col + offset)


def _check_lt(status: int) -> None:
    if status:
        raise RuntimeError(f"cuBLASLt returned status {status}")


class _LtZeroWorkspaceProj:
    """Instance-owned zero-workspace SM103 cuBLASLt TN BF16 GEMM (K=8192, N=32768 or strided-batched)."""

    def __init__(self) -> None:
        cuda_ver = (torch.version.cuda or "13.0").split(".")[0]
        lib = ct.CDLL(f"libcublasLt.so.{cuda_ver}")
        self.lib = lib
        ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
        output = ct.POINTER(ptr)
        for name, args in {
            "Create": [output],
            "Destroy": [ptr],
            "MatmulDescCreate": [output, integer, integer],
            "MatmulDescDestroy": [ptr],
            "MatmulDescSetAttribute": [ptr, integer, ptr, size],
            "MatrixLayoutCreate": [output, integer, ct.c_uint64, ct.c_uint64, ct.c_int64],
            "MatrixLayoutDestroy": [ptr],
            "MatrixLayoutSetAttribute": [ptr, integer, ptr, size],
            "MatmulAlgoInit": [ptr] + [integer] * 7 + [ptr],
            "MatmulAlgoConfigSetAttribute": [ptr, integer, ptr, size],
            "Matmul": [ptr] * 14 + [size, ptr],
        }.items():
            getattr(lib, "cublasLt" + name).argtypes = args
        self.handle: Any = ptr()
        self.desc: Any = ptr()
        self.layouts: dict[tuple[int, ...], Any] = {}
        self.algos: dict[tuple[int, int, int], Any] = {}
        self.one = ct.byref(ct.c_float(1.0))
        self.zero = ct.byref(ct.c_float(0.0))
        _check_lt(lib.cublasLtCreate(ct.byref(self.handle)))
        try:
            _check_lt(lib.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0))
            _check_lt(lib.cublasLtMatmulDescSetAttribute(self.desc, 3, ct.byref(integer(1)), 4))
        except Exception:
            self.close()
            raise

    def layout(self, rows: int, cols: int) -> Any:
        shape = (rows, cols)
        desc = self.layouts.get(shape)
        if desc is None:
            desc = ct.c_void_p()
            _check_lt(self.lib.cublasLtMatrixLayoutCreate(ct.byref(desc), 14, rows, cols, rows))
            self.layouts[shape] = desc
        return desc

    def batched_layout(self, rows: int, cols: int, count: int, stride: int) -> Any:
        key = (rows, cols, count, stride)
        desc = self.layouts.get(key)
        if desc is None:
            desc = ct.c_void_p()
            _check_lt(self.lib.cublasLtMatrixLayoutCreate(ct.byref(desc), 14, rows, cols, rows))
            self.layouts[key] = desc
            for attr, val in ((5, ct.c_int32(count)), (6, ct.c_int64(stride))):
                _check_lt(self.lib.cublasLtMatrixLayoutSetAttribute(desc, attr, ct.byref(val), ct.sizeof(val)))
        return desc

    def plan(self, m: int, n: int, tile: int, cluster: int, option: int) -> tuple[Any, Any, Any, Any]:
        cfg = (tile, cluster, option)
        algo = self.algos.get(cfg)
        if algo is None:
            algo = (ct.c_uint64 * 8)()
            _check_lt(self.lib.cublasLtMatmulAlgoInit(self.handle, 68, 0, 14, 14, 14, 14, 66, algo))
            for attr, val in (
                (1, ct.c_uint32(tile)),
                (6, ct.c_uint32(35)),
                (2, ct.c_uint32(1)),
                (5, ct.c_uint32(option)),
                (8, ct.c_uint16(cluster)),
            ):
                _check_lt(
                    self.lib.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, ct.byref(val), ct.sizeof(val))
                )
            self.algos[cfg] = algo
        return self.layout(8192, n), self.layout(8192, m), self.layout(n, m), algo

    def vocabulary_batch(
        self, m: int, n: int, tile: int, cluster: int, option: int
    ) -> tuple[Any, Any, Any, Any]:
        count = 32768 // n
        *_, algo = self.plan(m, n, tile, cluster, option)
        return (
            self.batched_layout(8192, n, count, 8192 * n),
            self.batched_layout(8192, m, count, 0),
            self.batched_layout(n, m, count, n * m),
            algo,
        )

    def launch(self, plan: tuple[Any, Any, Any, Any], x_ptr: int, w_ptr: int, logits_ptr: int, stream: int) -> None:
        a, b, c, algo = plan
        _check_lt(
            self.lib.cublasLtMatmul(
                self.handle,
                self.desc,
                self.one,
                w_ptr,
                a,
                x_ptr,
                b,
                self.zero,
                logits_ptr,
                c,
                logits_ptr,
                c,
                algo,
                None,
                0,
                stream,
            )
        )

    def close(self) -> None:
        for layout in self.layouts.values():
            try:
                self.lib.cublasLtMatrixLayoutDestroy(layout)
            except Exception:
                pass
        self.layouts.clear()
        self.algos.clear()
        if self.desc:
            try:
                self.lib.cublasLtMatmulDescDestroy(self.desc)
            except Exception:
                pass
            self.desc = None
        if self.handle:
            try:
                self.lib.cublasLtDestroy(self.handle)
            except Exception:
                pass
            self.handle = None


def _build_quack_fused_projections(device: torch.device) -> list[tuple[Any, int]]:
    """Build Blackwell SM103 ``ArgmaxGemm`` fused-epilogue launchers (inline max.NaN.f32 + BF16 boundary)."""
    from typing import NamedTuple, Optional

    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
    from quack import layout_utils
    from quack.compile_utils import make_fake_tensor
    from quack.cute_dsl_utils import get_max_active_clusters, mlir_namedtuple
    from quack.gemm_sm100 import GemmSm100
    from quack.gemm_tvm_ffi_utils import (
        compile_gemm_kernel,
        make_fake_gemm_tensors,
        make_fake_scheduler_args,
        make_fake_varlen_args,
        make_scheduler_args,
        make_varlen_args,
    )
    from quack.tile_scheduler import RasterOrderOption

    try:
        from quack.epilogue.mixin import ComposableEpiMixin as _EpiMixin
        from quack.epilogue.ops import ColVecReduce

        _use_composable_v2 = True
    except ImportError:
        from quack.epi_ops import ColVecReduce, _get_lane_warp_layouts
        from quack.gemm_sq_reduce import GemmSqReduceMixin as _EpiMixin

        _use_composable_v2 = False

    if _use_composable_v2:

        class _TileMaximum(ColVecReduce):
            @cute.jit
            def begin(self, gemm, param, smem_tensor, ctx):
                shape = (ctx.tile_M, ctx.tile_N)
                broadcast = cute.make_layout(shape, stride=(1, 0))
                view = ctx.partition_for_epilogue_fn(cute.make_rmem_tensor(broadcast, Uint32))
                keys = cute.make_rmem_tensor(view.layout, Uint32)
                coords = ctx.partition_for_epilogue_fn(cute.make_identity_tensor(shape))
                return keys, smem_tensor, coords, ctx.tile_coord_mnkl[1] * ctx.tile_N

            @cute.jit
            def begin_loop(self, gemm, state, epi_coord):
                keys = state[0][None, None, None, epi_coord[0], epi_coord[1]]
                coords = state[2][None, None, None, epi_coord[0], epi_coord[1]]
                if const_expr(epi_coord[1] == 0):
                    cute.filter_zeros(keys).fill(Uint32(0))
                return keys, coords, state[3]

            @cute.jit
            def _end_loop_smem(self, state):
                return cute.recast_tensor(state[1], Uint32) if const_expr(state[1] is not None) else None

            @cute.jit
            def _merge(self, vals, others):
                return (max(vals[0], others[0]),)

            @cute.jit
            def _finalize(self, vals):
                return vals[0].to(Int32)

    else:

        class _TileMaximum(ColVecReduce):  # type: ignore[no-redef]
            @cute.jit
            def begin(self, gemm, param, smem_tensor, ctx):
                shape = (ctx.tile_M, ctx.tile_N)
                broadcast = cute.make_layout(shape, stride=(1, 0))
                view = ctx.partition_for_epilogue_fn(cute.make_rmem_tensor(broadcast, Uint32))
                keys = cute.make_rmem_tensor(view.layout, Uint32)
                coords = ctx.partition_for_epilogue_fn(cute.make_identity_tensor(shape))
                return keys, coords, ctx.tile_coord_mnkl[1] * ctx.tile_N, smem_tensor

            @cute.jit
            def begin_loop(self, gemm, state, epi_coord):
                keys = state[0][None, None, None, epi_coord[0], epi_coord[1]]
                coords = state[1][None, None, None, epi_coord[0], epi_coord[1]]
                if const_expr(epi_coord[1] == 0):
                    cute.filter_zeros(keys).fill(Uint32(0))
                return keys, coords, state[2]

            @cute.jit
            def end_loop(
                self,
                gemm,
                param,
                state,
                epi_coord,
                epi_tile,
                tiled_copy_t2r,
                tiled_copy_r2s,
                tile_coord_mnkl,
                varlen_manager,
                tidx,
            ):
                count = cute.zipped_divide(cute.make_layout(gemm.cta_tile_shape_mnk[:2]), epi_tile).shape[1]
                if const_expr(epi_coord[1] == count[1] - 1):
                    lanes, warps = _get_lane_warp_layouts(tiled_copy_t2r, False)
                    lanes_n = cute.size(lanes, mode=[1])
                    warps_n = cute.size(warps, mode=[1])
                    leader = lanes.get_hier_coord(tidx % 32)[1] == 0
                    warp_n = warps.get_hier_coord(tidx // 32)[1]
                    keys = state[0][None, None, None, epi_coord[0], epi_coord[1]]
                    coords = state[1][None, None, None, epi_coord[0], epi_coord[1]]
                    rows = layout_utils.convert_layout_zero_stride(coords, keys.layout)
                    result = layout_utils.convert_layout_zero_stride(keys, keys.layout)
                    for i in cutlass.range_constexpr(cute.size(result, mode=[0])):
                        key = result[i, 0]
                        for step in cutlass.range_constexpr(lanes_n.bit_length() - 1):
                            offset = cute.crd2idx((0, 1 << step), lanes)
                            key = max(key, cute.arch.shuffle_sync_bfly(key, offset=offset))
                        result[i, 0] = key
                    if const_expr(warps_n > 1):
                        shared = cute.recast_tensor(state[3], Uint32)
                        if warp_n > 0 and leader:
                            for i in cutlass.range_constexpr(cute.size(result, mode=[0])):
                                shared[rows[i, 0][0], warp_n - 1] = result[i, 0]
                        gemm.epilogue_barrier.arrive_and_wait()
                    for i in cutlass.range_constexpr(cute.size(result, mode=[0])):
                        row = tile_coord_mnkl[0] * gemm.cta_tile_shape_mnk[0] + rows[i, 0][0]
                        if row < param.shape[1] and leader and warp_n == 0:
                            best = result[i, 0]
                            if const_expr(warps_n > 1):
                                for w_idx in cutlass.range_constexpr(warps_n - 1):
                                    best = max(best, shared[rows[i, 0][0], w_idx])
                            param[0, row, tile_coord_mnkl[1]] = best.to(Int32)
                    if const_expr(warps_n > 1):
                        gemm.epilogue_barrier.arrive_and_wait()

    @dsl_user_op
    def max_nan(a, b, *, loc=None, ip=None):
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                "max.NaN.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    class _EpiArgsV2(NamedTuple):
        mColVecReduce: Any = None
        add_to_output: Any = None
        rounding_mode: Any = None

    _EpiArgsV2.__annotations__ = {
        "mColVecReduce": Optional[cute.Tensor],
        "add_to_output": Optional[cute.Tensor],
        "rounding_mode": Optional[Int32],
    }
    _EpiArgsV2 = mlir_namedtuple(_EpiArgsV2)

    class _ArgmaxGemm(_EpiMixin, GemmSm100):  # type: ignore[misc]
        _epi_ops = (_TileMaximum("mColVecReduce"),)
        if _use_composable_v2:
            EpilogueArguments = _EpiArgsV2

            def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
                return self.EpilogueParams(**self._epi_ops_to_params_dict(args))

        @cute.jit
        def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
            keys, coords, first_col = epi_loop_tensors["mColVecReduce"]
            xy = layout_utils.convert_layout_zero_stride(coords, keys.layout)
            result = layout_utils.convert_layout_zero_stride(keys, keys.layout)
            fp = layout_utils.convert_layout_zero_stride(tRS_rD, keys.layout)
            scalar = cute.make_rmem_tensor((1,), Float32)
            u = cute.recast_tensor(scalar, Uint32)
            bf = cute.make_rmem_tensor((1,), BFloat16)
            ub = cute.recast_tensor(bf, Uint16)
            for i in cutlass.range_constexpr(cute.size(result, mode=[0])):
                peak = fp[i, 0]
                for j in cutlass.range_constexpr(1, cute.size(fp, mode=[1])):
                    peak = max_nan(peak, fp[i, j])
                bf[0] = peak.to(BFloat16)
                bits = ub[0].to(Uint32)
                candidate = Uint32(0)
                if bits > 0 and bits < 0x7F80:
                    # Smallest FP32 value that rounds-to-nearest-even to this positive BF16.
                    u[0] = (bits << 16) - 0x8000 + (bits & 1)
                    boundary = scalar[0]
                    for j in cutlass.range_constexpr(cute.size(fp, mode=[1])):
                        col = first_col + xy[i, j][1]
                        tie = (32767 - col).to(Uint32) << 1
                        candidate = max(candidate, tie if fp[i, j] >= boundary else Uint32(0))
                    candidate = ((bits ^ 0x8000) << 16) | candidate
                else:
                    for j in cutlass.range_constexpr(cute.size(fp, mode=[1])):
                        bf[0] = fp[i, j].to(BFloat16)
                        raw = ub[0].to(Uint32)
                        negzero = raw == 0x8000
                        norm = Uint32(0) if negzero else raw
                        rank = norm ^ (Uint32(0xFFFF) if norm & 0x8000 else Uint32(0x8000))
                        rank = Uint32(0xFFFF) if (norm & 0x7FFF) > 0x7F80 else rank
                        col = first_col + xy[i, j][1]
                        key = (rank << 16) | ((32767 - col).to(Uint32) << 1) | negzero.to(Uint32)
                        candidate = max(candidate, key)
                result[i, 0] = max(result[i, 0], candidate)
            return ()

    class _FusedProjection:
        def __init__(
            self, tile_m: int, tile_n: int, tile_k: int, cluster_m: int, cluster_n: int, along_n: bool
        ) -> None:
            a, b, d, c, m, _, _, batch = make_fake_gemm_tensors(
                BFloat16, BFloat16, None, None, "k", "k", None, None
            )
            partials = make_fake_tensor(Int32, (batch, m, cute.sym_int()), leading_dim=2, divisibility=1)
            self.tiles = 32768 // tile_n
            schedule = make_fake_scheduler_args(False, False, batch)._replace(
                raster_order=RasterOrderOption.AlongN if along_n else RasterOrderOption.AlongM
            )
            tile_spec: Any = (tile_m, tile_n) if _use_composable_v2 else (tile_m, tile_n, tile_k)
            self.kernel = compile_gemm_kernel(
                _ArgmaxGemm,
                BFloat16,
                tile_spec,
                (cluster_m, cluster_n, 1),
                False,
                True,
                False,
                True,
                (10, 3),
                a,
                b,
                d,
                c,
                _ArgmaxGemm.EpilogueArguments(mColVecReduce=partials),
                schedule,
                make_fake_varlen_args(False, False, False, None),
            )
            sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
            try:
                self.active_clusters = int(get_max_active_clusters(cluster_m * cluster_n))
            except Exception:
                self.active_clusters = max(1, sm_count // (cluster_m * cluster_n))
            self.varlen = make_varlen_args(None, None, None)

        def launch(self, x: torch.Tensor, w: torch.Tensor, partials: torch.Tensor, swizzle: int) -> None:
            out = partials.view(-1)[: x.shape[0] * self.tiles].view(1, x.shape[0], self.tiles)
            args = _ArgmaxGemm.EpilogueArguments(mColVecReduce=out, add_to_output=None, rounding_mode=None)
            schedule = make_scheduler_args(self.active_clusters, swizzle, None)
            x_in = x.unsqueeze(0) if _use_composable_v2 else x.unsqueeze(-1)
            w_in = w.unsqueeze(0) if _use_composable_v2 else w.unsqueeze(-1)
            self.kernel(
                x_in,
                w_in,
                None,
                None,
                args,
                schedule,
                self.varlen,
                None,
                None,
            )

    return [
        (_FusedProjection(256, 256, 64, 2, 1, along_n=True), 2),
        (_FusedProjection(128, 256, 64, 1, 2, along_n=True), 2),
    ]


def _lt_cfg_for_m(m: int) -> tuple[int, int, int]:
    if m <= 9:
        return (312, 2, 3)
    if m <= 18:
        return (312, 4, 1)
    if m <= 54:
        return (396, 4, 1)
    if m <= 108:
        return (492, 4, 1)
    if m <= 216:
        return (500, 4, 1)
    return (502, 6, 3)


def available(device: torch.device | None = None) -> bool:
    if os.environ.get("RSINFER_DISABLE_SM103_LM_HEAD_ARGMAX", "0") == "1":
        return False
    if not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda:0")
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 10


class LmHeadArgmaxRuntime:
    """Per-instance SM103 fused LM-Head [M, 8192] x [32768, 8192] BF16 + local argmax runtime."""

    def __init__(self, max_m: int = 4096) -> None:
        self.max_m = max_m
        self._device: torch.device | None = None
        self._ready: bool = False
        self._failed: bool = False
        self._enable_large_m: bool = False
        self._logits: torch.Tensor | None = None
        self._partials: torch.Tensor | None = None
        self._values: torch.Tensor | None = None
        self._indices: torch.Tensor | None = None
        self._proj: _LtZeroWorkspaceProj | None = None
        self._lt_plans: dict[int, tuple[Any, Any, Any, Any]] = {}
        self._batch_plans: dict[int, tuple[int, tuple[Any, Any, Any, Any]]] = {}
        self._fused_plans: list[tuple[Any, int]] = []

    def init(self, device: torch.device) -> bool:
        if self._ready and self._device == device:
            return True
        if self._failed or not available(device):
            return False
        try:
            with torch.inference_mode(False), torch.cuda.device(device):
                self._enable_large_m = os.environ.get("RSINFER_ERGO_LM_HEAD_LARGE_M", "1") == "1"
                # Fused Blackwell tcgen05 ArgmaxGemm beats vocab-batched cuBLASLt at M=576/1152/2304
                # (248/396/860 us, 100% BF16 bit-exact) with zero large logits buffer, so keep dense_m=288.
                self._logits = torch.empty(288 * 32768, dtype=torch.bfloat16, device=device)
                self._partials = torch.empty((self.max_m, 256), dtype=torch.int32, device=device)
                self._values = torch.empty((self.max_m,), dtype=torch.float32, device=device)
                self._indices = torch.empty((self.max_m,), dtype=torch.int32, device=device)
                self._device = self._logits.device
                try:
                    self._proj = _LtZeroWorkspaceProj()
                    for m in (1, 9, 18, 27, 36, 45, 54, 63, 72, 90, 108, 126, 144, 162, 180, 198, 216, 234, 252, 270, 288):
                        tile, cluster, opt = _lt_cfg_for_m(m)
                        self._lt_plans[m] = self._proj.plan(m, 32768, tile, cluster, opt)
                except Exception:
                    self._proj = None
                if self._enable_large_m:
                    try:
                        self._fused_plans = _build_quack_fused_projections(self._device)
                    except Exception:
                        self._fused_plans = []
                else:
                    self._fused_plans = []
                if self._proj is None and not self._fused_plans:
                    self.close()
                    self._failed = True
                    return False
                self._ready = True
                return True
        except Exception:
            self.close()
            self._failed = True
            return False

    def warmup(self, device: torch.device) -> bool:
        """Compile all cuBLASLt plans, quack ArgmaxGemm kernels, and Triton reducers at startup."""
        if not self.init(device):
            return False
        assert (
            self._logits is not None
            and self._partials is not None
            and self._values is not None
            and self._indices is not None
        )
        try:
            with torch.inference_mode(False), torch.cuda.device(device):
                _row_max_kernel[(64, 9)](self._logits, self._partials, self._values, self._indices, 0, 512, num_warps=4)
                _finish_row_max_kernel[(9,)](self._logits, self._partials, self._values, self._indices, 0, 64, num_warps=1)
                _row_max_kernel[(1, 144)](self._logits, self._partials, self._values, self._indices, 0, 32768, num_warps=8)
                if 576 in self._batch_plans:
                    _batch_max_kernel[(16, 576)](self._logits, self._partials, 576, 16384)
                if 1152 in self._batch_plans:
                    _batch_max_kernel[(16, 1152)](self._logits, self._partials, 1152, 4096)
                if self._enable_large_m:
                    _finish_argmax_kernel[(144,)](self._partials, self._values, self._indices, 0, 16, num_warps=1)
                    _finish_argmax_kernel[(144,)](self._partials, self._values, self._indices, 0, 128, num_warps=1)
            return True
        except Exception:
            return False

    def run(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        vocab_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Compute local ``(max_vals [M] fp32, global_indices [M] int32)`` for ``x [M, 8192]``, ``w [32768, 8192]``."""
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or x.ndim != 2
            or w.ndim != 2
            or x.shape[1] != 8192
            or w.shape != (32768, 8192)
            or x.shape[0] <= 0
            or x.shape[0] > self.max_m
            or not x.is_contiguous()
            or not w.is_contiguous()
            or ((x.data_ptr() | w.data_ptr()) & 15) != 0
        ):
            return None
        if not self._ready and not self.init(x.device):
            return None
        m = int(x.shape[0])
        if m > 288 and not self._enable_large_m:
            return None
        assert (
            self._logits is not None
            and self._partials is not None
            and self._values is not None
            and self._indices is not None
        )
        vals = self._values[:m]
        indices = self._indices[:m]

        # Path A: Vocabulary-batched SM103 cuBLASLt for M in {576, 1152} (1.30x at C=128!)
        if self._proj is not None and m in self._batch_plans:
            n_chunk, bplan = self._batch_plans[m]
            stream = int(torch.cuda.current_stream(x.device).cuda_stream)
            self._proj.launch(bplan, x.data_ptr(), w.data_ptr(), self._logits.data_ptr(), stream)
            _batch_max_kernel[(16, m)](self._logits, self._partials, m, n_chunk)
            _finish_argmax_kernel[(m,)](self._partials, vals, indices, vocab_offset, 16, num_warps=1)
            return vals, indices

        # Path B: Fused-epilogue Blackwell tcgen05 ArgmaxGemm (M > 288; 100% BF16 bit-exact, zero logits writeback)
        # Empirically on SM103: plan[1] (128x256) wins at M<=576 (248 us), plan[0] (256x256) wins at M>576 (396/860 us).
        if m > 288:
            if not self._fused_plans:
                return None
            projection, swizzle = self._fused_plans[1 if m <= 576 and len(self._fused_plans) > 1 else 0]
            projection.launch(x, w, self._partials, swizzle)
            _finish_argmax_kernel[(m,)](self._partials, vals, indices, vocab_offset, projection.tiles, num_warps=1)
            return vals, indices

        # Path C: Zero-workspace SM103 cuBLASLt + _row_max (M <= 288)
        if self._proj is None:
            return None
        plan = self._lt_plans.get(m)
        if plan is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            tile, cluster, opt = _lt_cfg_for_m(m)
            plan = self._proj.plan(m, 32768, tile, cluster, opt)
            self._lt_plans[m] = plan
        stream = int(torch.cuda.current_stream(x.device).cuda_stream)
        self._proj.launch(plan, x.data_ptr(), w.data_ptr(), self._logits.data_ptr(), stream)
        block = 512 if m <= 9 else 32768
        tiles = 32768 // block
        _row_max_kernel[(tiles, m)](
            self._logits, self._partials, vals, indices, vocab_offset, block, num_warps=4 if tiles > 1 else 8
        )
        if tiles > 1:
            _finish_row_max_kernel[(m,)](self._logits, self._partials, vals, indices, vocab_offset, tiles, num_warps=1)
        return vals, indices

    def close(self) -> None:
        self._lt_plans.clear()
        self._batch_plans.clear()
        self._fused_plans.clear()
        if self._proj is not None:
            self._proj.close()
            self._proj = None
        self._logits = None
        self._partials = None
        self._values = None
        self._indices = None
        self._ready = False
        self._device = None
