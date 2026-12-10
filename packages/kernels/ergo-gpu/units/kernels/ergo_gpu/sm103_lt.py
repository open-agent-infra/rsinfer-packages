"""Instance-scoped SM100/SM103 Static-Workspace cuBLASLt Auto-Tuned Linear runtime (zero globals).

Compiles ``csrc/ergo_lt.cpp`` once (cached by source hash, rank-0 build + barrier in TP>1) and owns an
instance-scoped ``ErgoLtCache`` (32 MiB address-stable static workspace, 100% CUDA-Graph safe).
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F


_FINE_BUCKETS: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8,
    10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    40, 44, 48, 52, 56, 60, 64,
    72, 80, 88, 96, 104, 112, 120, 128,
    136, 144, 152, 160, 168, 176, 184, 192,
    200, 208, 216, 224, 232, 240, 248, 256,
)
_TUNE_BUCKETS: frozenset[int] = frozenset(
    {m for b in _FINE_BUCKETS for m in (b, b * 7, b * 8, b * 9)}
    | {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}
)


class ErgoLtRuntime:
    """Per-unit instance-scoped SM103 cuBLASLt BF16 (plain & zero-dup Split-K) & FP8-rowwise linear runtime."""

    def __init__(self, norms_rt: Any = None) -> None:
        self.mod: Any = None
        self.cache: Any = None
        self.device: torch.device | None = None
        self._norms_rt: Any = norms_rt
        self._cutlass_fp8: Any = None
        self._partials: torch.Tensor | None = None
        self._tried: bool = False
        self._max_tune_m: int = 16384

    def _build_cached(self) -> Any:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if not CUDA_HOME:
            return None
        major, minor = torch.cuda.get_device_capability()
        arch_str = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"

        src = Path(__file__).resolve().parent / "csrc" / "ergo_lt.cpp"
        if not src.is_file():
            return None
        digest = hashlib.sha256(src.read_bytes())
        digest.update(repr((torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi(), arch_str)).encode())
        key = digest.hexdigest()[:16]
        mod_name = "ergo_sm103_lt_" + key
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
        cache_root = Path(os.environ.get("ERGO_LT_CACHE_DIR", Path.home() / ".cache" / "rsinfer_ergo_lt"))
        cache = cache_root / key
        cache.mkdir(parents=True, exist_ok=True)
        cuda_root = Path(CUDA_HOME)
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_str
        try:
            return load(
                name=mod_name,
                sources=[str(src)],
                extra_include_paths=[str(cuda_root / "include")],
                extra_cflags=["-O3", "-std=c++20"],
                extra_ldflags=[f"-L{cuda_root / 'lib64'}", "-lcublasLt", "-lcudart"],
                with_cuda=True,
                build_directory=str(cache),
                verbose=False,
            )
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch

    def init(self, group: Any, device: torch.device) -> bool:
        if self.cache is not None:
            return True
        if os.environ.get("RSINFER_DISABLE_ERGO_LT", "0") == "1":
            self._tried = True
            return False
        if device.type != "cuda" or not torch.cuda.is_available():
            self._tried = True
            return False
        major, _ = torch.cuda.get_device_capability(device)
        if major < 10:
            self._tried = True
            return False
        self._tried = True
        dg = getattr(group, "device_group", None) if group is not None else None
        tp_size = int(getattr(group, "size", 1)) if group is not None else 1
        tp_rank = int(getattr(group, "rank", 0)) if group is not None else 0
        if tp_size > 1 and dg is not None:
            ok = torch.zeros(1, device=device, dtype=torch.int32)
            if tp_rank == 0:
                try:
                    self.mod = self._build_cached()
                    if self.mod is not None:
                        ok.fill_(1)
                except Exception:
                    self.mod = None
            dist.all_reduce(ok, op=dist.ReduceOp.SUM, group=dg)
            if tp_rank != 0 and int(ok.item()) > 0:
                try:
                    self.mod = self._build_cached()
                except Exception:
                    self.mod = None
            dist.barrier(group=dg)
        else:
            try:
                self.mod = self._build_cached()
            except Exception:
                self.mod = None
        try:
            if self.mod is not None:
                dev_idx = int(device.index) if device.index >= 0 else int(torch.cuda.current_device())
                self.cache = self.mod.ErgoLtCache(dev_idx)
                self.device = device
                try:
                    from kernels.ergo_gpu.sm103_fp8_cutlass import ErgoCutlassFp8Runtime

                    c_rt = ErgoCutlassFp8Runtime()
                    if c_rt.init(group, device):
                        self._cutlass_fp8 = c_rt
                except Exception:
                    self._cutlass_fp8 = None
        except Exception:
            self.mod = None
            self.cache = None
        return self.cache is not None

    def _norms_mod(self, device: torch.device) -> Any:
        if self._norms_rt is None:
            return None
        return self._norms_rt.get(device)

    def _ensure_partials(self, device: torch.device, need_elems: int) -> torch.Tensor:
        p = self._partials
        if p is None or p.device != device or p.numel() < need_elems:
            cap = max(need_elems, 288 * 4096 * 4)
            with torch.inference_mode(False):
                p = torch.empty((cap,), dtype=torch.float32, device=device)
            self._partials = p
        return p[:need_elems]

    @staticmethod
    def _nm_batch_for(m: int, n: int, k: int) -> tuple[int, int]:
        """Return ``(axis_code, batches)`` for single-launch disjoint-tile BF16 GEMM.

        Tuned single-launch SM103 ``algo_id=66`` configs in ``ergo_lt.cpp``
        now outperform manual N/M-batched splits across all QKV (1280x8192) and WO (8192x1024) buckets.
        """
        return (0, 1)

    @staticmethod
    def _splitk_for(m: int, n: int, k: int, *, relu2: bool) -> int:
        if os.environ.get("RSINFER_DISABLE_LT_SPLITK", "0") == "1" or k != 8192:
            return 1
        if relu2:
            if n == 1024:
                if 9 <= m <= 72:
                    return 8
                if 72 < m <= 288:
                    return 4
            elif n == 4096 and 9 <= m <= 72:
                return 4
        return 1

    def linear_bf16(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = int(x.shape[0]) if x.ndim == 2 else 0
        # Tune only fixed decode/verify graph buckets and 64-aligned prefill chunks; never trigger
        # live 16-algo sweeps on unbucketed eager prompt lengths or shrinking non-greedy slices.
        should_lt = (m in _TUNE_BUCKETS) or (m % 64 == 0)
        if (
            self.cache is not None
            and should_lt
            and x.is_cuda
            and w.is_cuda
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and x.ndim == 2
            and w.ndim == 2
            and 0 < m <= self._max_tune_m
        ):
            xc = x if x.is_contiguous() else x.contiguous()
            wc = w if w.is_contiguous() else w.contiguous()
            n, k = int(wc.shape[0]), int(wc.shape[1])
            out_bf16 = out is None or (out.is_cuda and out.is_contiguous() and out.dtype == torch.bfloat16)
            if out_bf16:
                nmod = self._norms_mod(xc.device)
                if nmod is not None and os.environ.get("RSINFER_DISABLE_LT_SPLITK", "0") != "1":
                    if m == 1 and ((k == 8192 and n in (1024, 1280)) or (k == 1024 and n == 8192)):
                        y_out = torch.empty((1, n), dtype=torch.bfloat16, device=xc.device) if out is None else out
                        if nmod.launch_gemv_bf16(xc, wc, y_out, False):
                            return y_out
                    splits = self._splitk_for(m, n, k, relu2=False)
                    if splits > 1:
                        y_out = torch.empty((m, n), dtype=torch.bfloat16, device=xc.device) if out is None else out
                        parts = self._ensure_partials(xc.device, m * n * splits)
                        if self.cache.linear_bf16_splitk_f32_out(xc, wc, splits, parts):
                            nmod.launch_reduce_parts_bf16(parts, y_out, splits, False)
                            return y_out
                axis_code, batches = self._nm_batch_for(m, n, k)
                if batches > 1 and hasattr(self.cache, "linear_bf16_batched_out"):
                    y_out = torch.empty((m, n), dtype=torch.bfloat16, device=xc.device) if out is None else out
                    if self.cache.linear_bf16_batched_out(xc, wc, axis_code, batches, y_out):
                        return y_out
            if out is not None and out.is_cuda and out.is_contiguous() and out.dtype in (torch.bfloat16, torch.float32):
                self.cache.linear_bf16_out(xc, wc, out)
                return out
            return self.cache.linear_bf16(xc, wc, False)
        if out is not None and x.ndim == 2 and w.dtype == x.dtype and out.dtype == x.dtype:
            torch.mm(x, w.t(), out=out)
            return out
        y = F.linear(x, w)
        if out is not None:
            out.copy_(y)
            return out
        return y

    def linear_bf16_relu2(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Up-projection + ReLU^2 using zero-weight-dup Split-K + fused reduce_square / CUDA relu2."""
        m = int(x.shape[0]) if x.ndim == 2 else 0
        if (
            self.cache is not None
            and x.is_cuda
            and w.is_cuda
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and x.ndim == 2
            and w.ndim == 2
            and 0 < m <= self._max_tune_m
            and (out is None or (out.is_cuda and out.is_contiguous() and out.dtype == torch.bfloat16))
        ):
            xc = x if x.is_contiguous() else x.contiguous()
            wc = w if w.is_contiguous() else w.contiguous()
            n, k = int(wc.shape[0]), int(wc.shape[1])
            nmod = self._norms_mod(xc.device)
            if nmod is not None and os.environ.get("RSINFER_DISABLE_LT_SPLITK", "0") != "1":
                if m == 1 and k == 8192 and n == 1024:
                    y_out = torch.empty((1, n), dtype=torch.bfloat16, device=xc.device) if out is None else out
                    if nmod.launch_gemv_bf16(xc, wc, y_out, True):
                        return y_out
                splits = self._splitk_for(m, n, k, relu2=True)
                if splits > 1:
                    y_out = torch.empty((m, n), dtype=torch.bfloat16, device=xc.device) if out is None else out
                    parts = self._ensure_partials(xc.device, m * n * splits)
                    if self.cache.linear_bf16_splitk_f32_out(xc, wc, splits, parts):
                        nmod.launch_reduce_parts_bf16(parts, y_out, splits, True)
                        return y_out
            h = self.linear_bf16(xc, wc, out=out)
            if nmod is not None and h.is_contiguous() and (h.numel() & 7) == 0:
                nmod.launch_relu2_inplace_bf16(h)
                return h
            h.relu_()
            h.mul_(h)
            return h
        h = self.linear_bf16(x, w, out=out)
        h.relu_()
        h.mul_(h)
        return h

    def linear_fp8_bf16(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_x: torch.Tensor,
        scale_w: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xc = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        wc = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        sxc = scale_x if scale_x.is_contiguous() else scale_x.contiguous()
        swc = scale_w if scale_w.is_contiguous() else scale_w.contiguous()
        m = int(xc.shape[0])
        n = int(wc.shape[0])
        if self._cutlass_fp8 is not None and 0 < m <= 32768:
            y_dst = out if (out is not None and out.is_contiguous()) else torch.empty(
                (m, n), dtype=torch.bfloat16, device=xc.device
            )
            if self._cutlass_fp8.run(xc, wc, sxc, swc, y_dst):
                if out is not None and y_dst.data_ptr() != out.data_ptr():
                    out.copy_(y_dst)
                    return out
                return y_dst
        if self.cache is not None and 0 < m <= 32768:
            if out is not None and out.is_contiguous() and hasattr(self.cache, "linear_fp8_bf16_out"):
                if self.cache.linear_fp8_bf16_out(xc, wc, sxc, swc, out):
                    return out
            y = self.cache.linear_fp8_bf16(xc, wc, sxc, swc)
            if out is not None:
                out.copy_(y)
                return out
            return y
        scaled_mm: Any = getattr(torch, "_scaled_mm")
        y = scaled_mm(
            xc, wc.t(), sxc.view(-1, 1), swc.view(1, -1), out_dtype=torch.bfloat16
        )
        if out is not None:
            out.copy_(y)
            return out
        return y

    def fp8_wo_mxfp8(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_w: torch.Tensor,
        out_fp8: torch.Tensor,
        out_sfd: torch.Tensor,
    ) -> bool:
        """Fused PDL K=1024 quant + SM103 CUTLASS FP8 ``wo`` with MXFP8 (VS=32 UE8M0) epilogue."""
        if self._cutlass_fp8 is None or int(x_bf16.shape[0]) == 0:
            return False
        wc = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        swc = scale_w if scale_w.is_contiguous() else scale_w.contiguous()
        return self._cutlass_fp8.run_wo_mxfp8(x_bf16, wc, swc, out_fp8, out_sfd)

    def fp8_wo_bf16(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_w: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused PDL per-row E4M3 quantization + SM103 CUTLASS FP8 ``wo`` projection ``[M, 1024] -> [M, 8192]``."""
        m = int(x_bf16.shape[0])
        n = int(w_fp8.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, n), dtype=torch.bfloat16, device=x_bf16.device)
        if self._cutlass_fp8 is not None:
            y_dst = out if (out is not None and out.is_contiguous()) else torch.empty(
                (m, n), dtype=torch.bfloat16, device=x_bf16.device
            )
            wc = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
            swc = scale_w if scale_w.is_contiguous() else scale_w.contiguous()
            if self._cutlass_fp8.run_wo(x_bf16, wc, swc, y_dst):
                if out is not None and y_dst.data_ptr() != out.data_ptr():
                    out.copy_(y_dst)
                    return out
                return y_dst
        # Fallback: quantize dynamically and dispatch to linear_fp8_bf16
        xf = x_bf16.float()
        sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
        xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return self.linear_fp8_bf16(xq, w_fp8, sx, scale_w, out=out)

    def fp8_relu2_dense_bf16(
        self,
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
        """Fused PDL FP8 ReLU^2 Shared Expert ``[M, 8192] -> [M, 4096/8192] -> [M, 8192]``."""
        m = int(x_bf16.shape[0])
        n = int(w_dn_fp8.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, n), dtype=torch.bfloat16, device=x_bf16.device)
        if self._cutlass_fp8 is not None:
            y_dst = out if (out is not None and out.is_contiguous()) else torch.empty(
                (m, n), dtype=torch.bfloat16, device=x_bf16.device
            )
            wuc = w_up_fp8 if w_up_fp8.is_contiguous() else w_up_fp8.contiguous()
            swuc = w_up_scale if w_up_scale.is_contiguous() else w_up_scale.contiguous()
            wdc = w_dn_fp8 if w_dn_fp8.is_contiguous() else w_dn_fp8.contiguous()
            swdc = w_dn_scale if w_dn_scale.is_contiguous() else w_dn_scale.contiguous()
            if self._cutlass_fp8.run_shared(x_bf16, wuc, swuc, wdc, swdc, y_dst, sms=sms, scale_x=scale_x):
                if out is not None and y_dst.data_ptr() != out.data_ptr():
                    out.copy_(y_dst)
                    return out
                return y_dst
        # Fallback: dynamic quant + linear_fp8_bf16 + relu^2 + linear_fp8_bf16
        if scale_x is not None and x_bf16.dtype == torch.float8_e4m3fn:
            xq, sx = x_bf16, scale_x
        else:
            xf = x_bf16.float()
            sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
            xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        h = self.linear_fp8_bf16(xq, w_up_fp8, sx, w_up_scale)
        h = torch.relu(h)
        h = h * h
        hf = h.float()
        sh = (hf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
        hq = (hf / sh.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return self.linear_fp8_bf16(hq, w_dn_fp8, sh, w_dn_scale, out=out)

    def fp8_dspark_swiglu_bf16(
        self,
        x_in: torch.Tensor,
        w_gu_fp8: torch.Tensor,
        w_gu_scale: torch.Tensor,
        w_dn_fp8: torch.Tensor,
        w_dn_scale: torch.Tensor,
        *,
        scale_x: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SM103 CUTLASS FP8 DSpark SwiGLU ``[M, 8192] -> [M, 2048] -> [M, 8192]`` (FP8 or BF16 input)."""
        m = int(x_in.shape[0])
        n = int(w_dn_fp8.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, n), dtype=torch.bfloat16, device=x_in.device)
        if self._cutlass_fp8 is not None:
            y_dst = out if (out is not None and out.is_contiguous()) else torch.empty(
                (m, n), dtype=torch.bfloat16, device=x_in.device
            )
            wguc = w_gu_fp8 if w_gu_fp8.is_contiguous() else w_gu_fp8.contiguous()
            swguc = w_gu_scale if w_gu_scale.is_contiguous() else w_gu_scale.contiguous()
            wdc = w_dn_fp8 if w_dn_fp8.is_contiguous() else w_dn_fp8.contiguous()
            swdc = w_dn_scale if w_dn_scale.is_contiguous() else w_dn_scale.contiguous()
            if self._cutlass_fp8.run_dspark_swiglu(x_in, wguc, swguc, wdc, swdc, y_dst, scale_x=scale_x):
                if out is not None and y_dst.data_ptr() != out.data_ptr():
                    out.copy_(y_dst)
                    return out
                return y_dst
        # Fallback: dynamic quant (if BF16) + linear_fp8_bf16 + silu_and_mul + linear_fp8_bf16
        if scale_x is not None and x_in.dtype == torch.float8_e4m3fn:
            xq, sx = x_in, scale_x
        else:
            xf = x_in.float()
            sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
            xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        h = self.linear_fp8_bf16(xq, w_gu_fp8, sx, w_gu_scale)
        g_part, u_part = h.split((h.shape[-1] // 2, h.shape[-1] // 2), dim=-1)
        act = F.silu(g_part) * u_part
        af = act.float()
        sa = (af.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
        aq = (af / sa.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return self.linear_fp8_bf16(aq, w_dn_fp8, sa, w_dn_scale, out=out)

    def fp8_fc_bf16(
        self,
        x_bf16: torch.Tensor,
        w_fc_fp8: torch.Tensor,
        w_fc_scale: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused PDL K=5120 quant + SM103 CUTLASS FP8 DSpark ``fc_shard`` ``[M, 5120] -> [M, 8192]``."""
        m = int(x_bf16.shape[0])
        n = int(w_fc_fp8.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, n), dtype=torch.bfloat16, device=x_bf16.device)
        if self._cutlass_fp8 is not None:
            y_dst = out if (out is not None and out.is_contiguous()) else torch.empty(
                (m, n), dtype=torch.bfloat16, device=x_bf16.device
            )
            wc = w_fc_fp8 if w_fc_fp8.is_contiguous() else w_fc_fp8.contiguous()
            swc = w_fc_scale if w_fc_scale.is_contiguous() else w_fc_scale.contiguous()
            if self._cutlass_fp8.run_fc(x_bf16, wc, swc, y_dst):
                if out is not None and y_dst.data_ptr() != out.data_ptr():
                    out.copy_(y_dst)
                    return out
                return y_dst
        xf = x_bf16.float()
        sx = (xf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
        xq = (xf / sx.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return self.linear_fp8_bf16(xq, w_fc_fp8, sx, w_fc_scale, out=out)

    def close(self) -> None:
        self._partials = None
        if self._cutlass_fp8 is not None:
            try:
                self._cutlass_fp8.close()
            except Exception:
                pass
            self._cutlass_fp8 = None
        if self.cache is not None:
            try:
                self.cache.close()
            except Exception:
                pass
            self.cache = None
        self.device = None
