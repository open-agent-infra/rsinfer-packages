"""Instance-scoped SM103 Blackwell Fused MoE Router runtime.

Compiles ``csrc/ergo_router.cu`` once per source hash (rank-0 build + barrier in TP>1) and owns
an instance-scoped ``ErgoSm103Router`` + static scratch buffer (100% CUDA-Graph safe, zero globals).
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


class ErgoRouterRuntime:
    """Per-unit instance-scoped SM103 Split-K + PDL MoE Router runtime (E=256, H=8192, K=8)."""

    def __init__(self, max_m: int = 2048) -> None:
        self.max_m: int = max_m
        self._mod: Any = None
        self._router: Any = None
        self._scratch: torch.Tensor | None = None
        self._device: torch.device | None = None
        self._tried: bool = False

    def _build_cached(self) -> Any:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if not CUDA_HOME:
            return None
        major, minor = torch.cuda.get_device_capability()
        arch_str = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"

        src = Path(__file__).resolve().parent / "csrc" / "ergo_router.cu"
        if not src.is_file():
            return None
        digest = hashlib.sha256(src.read_bytes())
        digest.update(repr((torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi(), arch_str)).encode())
        key = digest.hexdigest()[:16]
        mod_name = "ergo_sm103_router_" + key
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
        cache_root = Path(os.environ.get("ERGO_ROUTER_CACHE_DIR", Path.home() / ".cache" / "rsinfer_ergo_router"))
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
                extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
                extra_ldflags=[f"-L{cuda_root / 'lib64'}", "-lcublasLt", "-lcublas", "-lcudart"],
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
        if self._router is not None and self._device == device:
            return True
        if os.environ.get("RSINFER_DISABLE_SM103_ROUTER", "0") == "1":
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
                    self._mod = self._build_cached()
                    if self._mod is not None:
                        ok.fill_(1)
                except Exception:
                    self._mod = None
            dist.all_reduce(ok, op=dist.ReduceOp.SUM, group=dg)
            if tp_rank != 0 and int(ok.item()) > 0:
                try:
                    self._mod = self._build_cached()
                except Exception:
                    self._mod = None
            dist.barrier(group=dg)
        else:
            try:
                self._mod = self._build_cached()
            except Exception:
                self._mod = None
        try:
            if self._mod is not None:
                dev_idx = int(device.index) if device.index >= 0 else int(torch.cuda.current_device())
                with torch.inference_mode(False), torch.cuda.device(device):
                    router = self._mod.ErgoSm103Router(dev_idx, int(self.max_m))
                    nbytes = int(router.scratch_bytes())
                    scratch = torch.empty((nbytes,), dtype=torch.uint8, device=device)
                self._router = router
                self._scratch = scratch
                self._device = device
        except Exception:
            self.close()
        return self._router is not None

    def run(
        self,
        x: torch.Tensor,
        gate_kernel: torch.Tensor,
        router_bias: torch.Tensor,
        out_idx: torch.Tensor,
        out_w: torch.Tensor,
        scale: float,
    ) -> bool:
        if (
            self._router is None
            or self._scratch is None
            or x.device != self._device
            or x.dtype != torch.bfloat16
            or gate_kernel.dtype != torch.bfloat16
            or x.ndim != 2
            or gate_kernel.shape != (8192, 256)
            or int(x.shape[1]) != 8192
            or int(x.shape[0]) > self.max_m
        ):
            return False
        xc = x if x.is_contiguous() else x.contiguous()
        gc = gate_kernel if gate_kernel.is_contiguous() else gate_kernel.contiguous()
        bc = router_bias if router_bias.is_contiguous() else router_bias.contiguous()
        self._router.run(xc, gc, bc, self._scratch, out_idx, out_w, float(scale))
        return True

    def close(self) -> None:
        if self._router is not None:
            try:
                self._router.close()
            except Exception:
                pass
            self._router = None
        self._scratch = None
        self._device = None
