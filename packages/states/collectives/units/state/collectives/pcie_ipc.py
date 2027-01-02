"""Preplanned FlashInfer PCIe IPC reduction. The group owns its streams and collective order."""

from __future__ import annotations

import importlib
from typing import Any

import torch
import torch.distributed as dist


class PcieIpc:
    def __init__(self, group: Any, hidden: int, rows: tuple[int, ...], dtype: torch.dtype, cache: str | None) -> None:
        if group is None or hidden <= 0 or not rows or min(rows) < 1 or len(rows) != len(set(rows)):
            raise ValueError("PCIe IPC requires a device group and distinct positive shapes")
        self.hidden, self.rows, self.dtype = hidden, frozenset(rows), dtype
        # The constructor enters collectives. All ranks must finish the JIT first.
        error: Exception | None = None
        module: Any = None
        try:
            module = importlib.import_module("flashinfer.comm")
            importlib.import_module("flashinfer.comm.pcie_ipc_ar").get_pcie_ipc_comm_module()
        except Exception as exc:
            error = exc
        ready = torch.tensor(int(error is None), device="cuda", dtype=torch.int32)
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        if not ready.item():
            raise RuntimeError("PCIe IPC preflight failed on a rank") from error
        self.ws = module.PcieIpcAllReduceWorkspace(group, max_numel=hidden * max(rows), dtype=dtype, tune_cache=cache)
        try:
            self.ws.prepare([(r, hidden) for r in rows], dtype=dtype)
            self.stream = torch.cuda.current_stream().cuda_stream
        except BaseException:
            self.ws.destroy()
            raise

    def reduce(self, tensor: torch.Tensor) -> torch.Tensor | None:
        if not tensor.is_cuda or tensor.dtype != self.dtype or tensor.ndim < 2 or tensor.shape[-1] != self.hidden:
            return None
        if tensor.numel() // self.hidden not in self.rows:
            return None
        x = tensor.reshape(-1, self.hidden).contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if self.stream != stream:
            self.ws.rebind_stream()
            self.stream = stream
        out = torch.empty_like(x)
        self.ws.all_reduce(x, out=out)
        return out.view_as(tensor)

    def close(self) -> None:
        torch.cuda.synchronize()
        self.ws.destroy()
