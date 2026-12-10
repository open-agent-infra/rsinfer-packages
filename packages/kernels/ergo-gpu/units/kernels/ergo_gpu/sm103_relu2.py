# type: ignore
"""SM103 Blackwell Fused ReLU^2 Dense / DP Shared Expert Runtime.

Accelerates ALL 64 Ergo layers with ``[M, 8192] -> [M, 4096] -> [M, 8192]`` BF16 ReLU^2 FFN
(Layer-0 Dense FFN + 63 Data-Parallel Shared Experts):
  - Small/Verify regimes (``1 <= M <= 384``): zero-weight-duplication strided-batched BF16 Split-K
    (4-way for ``M <= 160``, 2-way for ``161 <= M <= 384``) via instance-owned ``ErgoLtRuntime``
    + in-place BF16 partial reduction & ReLU^2 with Blackwell PDL (``gdc_wait`` +
    ``gdc_launch_dependents``) overlapping directly into tuned SM103 ``w_down`` GEMM.
  - Large/Prefill regimes (``M >= 512``, ``M % 16 == 0``): Blackwell ``tcgen05`` ``quack.gemm_act``
    fusing ``relu_sq`` directly inside the GEMM epilogue (zero intermediate HBM roundtrip!),
    paired with ``quack.gemm`` (``M >= 1536``) or tuned SM103 ``algo_id=66`` ``w_down``.

Zero module-level mutable state; all buffers and compiled plans live per-instance on
``ErgoRelu2Runtime`` and are released cleanly in ``close()``.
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

from kernels.ergo_gpu.sm103_lt import _TUNE_BUCKETS

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    _HAS_GDC = True
except Exception:
    _HAS_GDC = False

    @triton.jit
    def gdc_wait() -> None:
        return

    @triton.jit
    def gdc_launch_dependents() -> None:
        return


@triton.jit
def _splitk_relu2_pdl_kernel(
    partials_ptr,
    out_ptr,
    size,
    splits: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    """In-place BF16 Split-K reduction + ReLU^2 with Blackwell PDL overlap."""
    if PDL:
        gdc_wait()
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    acc = tl.load(partials_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(1, splits):
        acc += tl.load(partials_ptr + s * size + offsets, mask=mask, other=0.0).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
    val = tl.maximum(acc, 0.0)
    tl.store(out_ptr + offsets, (val * val).to(tl.bfloat16), mask=mask)


class ErgoRelu2Runtime:
    """Instance-scoped SM103 Blackwell ReLU^2 FFN runtime (zero globals, CUDA-Graph safe)."""

    def __init__(self, lt_rt: Any) -> None:
        self._lt_rt: Any = lt_rt
        self._device: torch.device | None = None
        self._ready: bool = False
        self._failed: bool = False
        self._up_buf: torch.Tensor | None = None
        self._act_kernels: dict[tuple[int, int, bool], Any] = {}
        self._quack_ok: bool | None = None
        self._quack_down: Any = None
        self._quack_mods: tuple[Any, ...] | None = None
        self._max_active_clusters: dict[int, int] = {}

    def _ensure_quack(self, device: torch.device) -> bool:
        if self._quack_ok is not None:
            return self._quack_ok
        if os.environ.get("RSINFER_DISABLE_QUACK_RELU2", "0") == "1":
            self._quack_ok = False
            return False
        try:
            from quack.gemm import gemm as quack_gemm
            from quack.gemm_act import (
                GemmActMixin,
                _compile_gemm_act,
                get_device_capacity,
                get_max_active_clusters,
                make_scheduler_args,
                make_varlen_args,
                torch2cute_dtype_map,
            )

            self._quack_down = quack_gemm
            self._quack_mods = (
                _compile_gemm_act,
                GemmActMixin,
                get_device_capacity,
                get_max_active_clusters,
                make_scheduler_args,
                make_varlen_args,
                torch2cute_dtype_map,
            )
            with torch.cuda.device(device):
                self._max_active_clusters[2] = int(get_max_active_clusters(2))
                self._max_active_clusters[4] = int(get_max_active_clusters(4))
            self._quack_ok = True
        except Exception:
            self._quack_ok = False
        return self._quack_ok

    def init(self, device: torch.device) -> bool:
        if self._ready:
            return True
        if self._failed or os.environ.get("RSINFER_DISABLE_SM103_RELU2", "0") == "1":
            return False
        if device.type != "cuda" or not torch.cuda.is_available():
            self._failed = True
            return False
        major, _ = torch.cuda.get_device_capability(device)
        if major < 10:
            self._failed = True
            return False
        self._device = device
        with torch.inference_mode(False):
            # 4096 rows covers Layer-0 Dense FFN up to M=2304 (C=256 CUDA Graph) and
            # 4-way/2-way Split-K partials for M <= 384 without any allocation during capture.
            self._up_buf = torch.empty((4096, 4096), dtype=torch.bfloat16, device=device)
        self._ensure_quack(device)
        self._ready = True
        return True

    def _ensure_up_buf(self, device: torch.device, need_rows: int) -> torch.Tensor:
        buf = self._up_buf
        if buf is None or buf.device != device or buf.shape[0] < need_rows:
            cap = max(need_rows, 2048)
            with torch.inference_mode(False):
                buf = torch.empty((cap, 4096), dtype=torch.bfloat16, device=device)
            self._up_buf = buf
        return buf

    def _get_act_kernel(
        self,
        device: torch.device,
        tile_n: int,
        cluster_n: int,
        dynamic: bool,
    ) -> Any:
        key = (tile_n, cluster_n, dynamic)
        k = self._act_kernels.get(key)
        if k is not None:
            return k
        assert self._quack_mods is not None
        (
            _compile_gemm_act,
            _GemmActMixin,
            get_device_capacity,
            _get_max_active_clusters,
            _make_scheduler_args,
            _make_varlen_args,
            torch2cute_dtype_map,
        ) = self._quack_mods
        bf16 = torch2cute_dtype_map[torch.bfloat16]
        with torch.cuda.device(device):
            k = _compile_gemm_act(
                a_dtype=bf16,
                b_dtype=bf16,
                d_dtype=None,
                c_dtype=None,
                postact_dtype=bf16,
                a_major="k",
                b_major="k",
                d_major=None,
                c_major=None,
                postact_major="n",
                tile_shape_mn=(256, tile_n),
                cluster_shape_mnk=(2, cluster_n, 1),
                pingpong=False,
                persistent=True,
                is_dynamic_persistent=dynamic,
                activation="relu_sq",
                rowvec_dtype=None,
                colvec_dtype=None,
                colvec_ndim=0,
                varlen_m=False,
                gather_A=False,
                concat_layout=(),
                device_capacity=get_device_capacity(device),
                gemm_cls_name="act",
            )
        self._act_kernels[key] = k
        return k

    def warmup(self, device: torch.device) -> bool:
        """Pre-compile quack GemmAct / Gemm kernels and Triton PDL reducers at startup (JIT_DELTA=0)."""
        if not self.init(device):
            return False
        if self._quack_ok:
            try:
                self._get_act_kernel(device, 192, 2, False)
                self._get_act_kernel(device, 512, 1, True)
                if self._quack_down is not None and self._up_buf is not None:
                    with torch.inference_mode(False), torch.cuda.device(device):
                        wd_tmp = torch.empty((1, 8192, 4096), dtype=torch.bfloat16, device=device)
                        out_tmp = torch.empty((1, 256, 8192), dtype=torch.bfloat16, device=device)
                        self._quack_down(
                            self._up_buf[:256][None],
                            wd_tmp,
                            out_tmp,
                            None,
                            None,
                            256,
                            192,
                            2,
                            1,
                            persistent=True,
                            is_dynamic_persistent=True,
                            max_swizzle_size=4,
                        )
            except Exception:
                self._quack_ok = False
        if self._up_buf is not None:
            try:
                with torch.inference_mode(False), torch.cuda.device(device):
                    pdl = _HAS_GDC
                    for splits, block in ((4, 256), (4, 512), (4, 1024), (2, 1024)):
                        size = 16 * 4096
                        _splitk_relu2_pdl_kernel[(triton.cdiv(size, block),)](
                            self._up_buf,
                            self._up_buf[:16],
                            size,
                            splits=splits,
                            BLOCK=block,
                            PDL=pdl,
                            num_warps=4,
                            launch_pdl=pdl,
                        )
            except Exception:
                pass
        return True

    def run(
        self,
        x: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        up_buf: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Compute ``relu(x @ w_up.T)^2 @ w_down.T`` for ``K=8192, I=4096, N=8192`` BF16."""
        if (
            self._lt_rt is None
            or self._lt_rt.cache is None
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or w_up.dtype != torch.bfloat16
            or w_down.dtype != torch.bfloat16
            or x.ndim != 2
            or w_up.shape != (4096, 8192)
            or w_down.shape != (8192, 4096)
            or x.shape[1] != 8192
        ):
            return None
        m = int(x.shape[0])
        if m <= 0:
            return out if out is not None else torch.empty((0, 8192), dtype=torch.bfloat16, device=x.device)
        if not self._ready and not self.init(x.device):
            return None

        xc = x if x.is_contiguous() else x.contiguous()
        wu = w_up if w_up.is_contiguous() else w_up.contiguous()
        wd = w_down if w_down.is_contiguous() else w_down.contiguous()
        y_out = (
            out
            if (out is not None and out.is_cuda and out.is_contiguous() and out.dtype == torch.bfloat16)
            else torch.empty((m, 8192), dtype=torch.bfloat16, device=xc.device)
        )
        if ((xc.data_ptr() | wu.data_ptr() | wd.data_ptr() | y_out.data_ptr()) & 15) != 0:
            return None

        capturing = torch.cuda.is_current_stream_capturing()

        # 1) Large / Prefill regime (M >= 512, M % 16 == 0): fused tcgen05 quack.gemm_act("relu_sq")
        if m >= 512 and (m & 15) == 0 and self._quack_ok and self._quack_mods is not None:
            tile_n, cluster_n, swizzle, dynamic = (192, 2, 16, False) if m <= 1024 else (512, 1, 4, True)
            if (not capturing) or ((tile_n, cluster_n, dynamic) in self._act_kernels):
                up = (
                    up_buf[:m]
                    if (
                        up_buf is not None
                        and up_buf.is_cuda
                        and up_buf.is_contiguous()
                        and up_buf.dtype == torch.bfloat16
                        and up_buf.shape[0] >= m
                        and up_buf.shape[1] == 4096
                        and (up_buf.data_ptr() & 15) == 0
                    )
                    else self._ensure_up_buf(xc.device, m)[:m]
                )
                kernel = self._get_act_kernel(xc.device, tile_n, cluster_n, dynamic)
                (
                    _compile_gemm_act,
                    GemmActMixin,
                    _get_device_capacity,
                    _get_max_active_clusters,
                    make_scheduler_args,
                    make_varlen_args,
                    _torch2cute_dtype_map,
                ) = self._quack_mods
                epilogue = GemmActMixin.EpilogueArguments(
                    up[None].permute(1, 2, 0), None, rounding_mode=None, sr_seed=None
                )
                max_clusters = self._max_active_clusters.get(2 * cluster_n, 74)
                scheduler = make_scheduler_args(max_clusters, swizzle, None)
                varlen = make_varlen_args(None, None, None)
                kernel(
                    xc.as_strided((m, 8192, 1), (8192, 1, m * 8192)),
                    wu.as_strided((4096, 8192, 1), (8192, 1, 4096 * 8192)),
                    None,
                    None,
                    epilogue,
                    scheduler,
                    varlen,
                    None,
                    None,
                )
                if m >= 1536 and self._quack_down is not None and not capturing:
                    self._quack_down(
                        up[None],
                        wd[None],
                        y_out[None],
                        None,
                        None,
                        256,
                        192,
                        2,
                        1,
                        persistent=True,
                        is_dynamic_persistent=True,
                        max_swizzle_size=4,
                    )
                else:
                    self._lt_rt.linear_bf16(up, wd, out=y_out)
                return y_out

        # 2) Verify / Small-M regime (1 <= M <= 384): strided-batched BF16 Split-K + Blackwell PDL ReLU^2
        # Gate strictly on _TUNE_BUCKETS or 64-aligned chunks to avoid live 40-algo tuning on ragged remainders.
        if (
            1 <= m <= 384
            and ((m in _TUNE_BUCKETS) or (m % 64 == 0))
            and hasattr(self._lt_rt.cache, "linear_bf16_splitk_bf16_out")
        ):
            splits = 4 if m <= 160 else 2
            block = 256 if m <= 18 else (512 if m <= 72 else 1024)
            partials = self._ensure_up_buf(xc.device, m * splits)[: m * splits]
            if self._lt_rt.cache.linear_bf16_splitk_bf16_out(xc, wu, splits, partials):
                up = partials[:m]
                size = m * 4096
                grid = (triton.cdiv(size, block),)
                pdl = _HAS_GDC
                _splitk_relu2_pdl_kernel[grid](
                    partials,
                    up,
                    size,
                    splits=splits,
                    BLOCK=block,
                    PDL=pdl,
                    num_warps=4,
                    launch_pdl=pdl,
                )
                self._lt_rt.linear_bf16(up, wd, out=y_out)
                return y_out

        return None

    def close(self) -> None:
        self._act_kernels.clear()
        self._up_buf = None
        self._quack_down = None
        self._quack_mods = None
        self._max_active_clusters.clear()
        self._ready = False
        self._device = None
