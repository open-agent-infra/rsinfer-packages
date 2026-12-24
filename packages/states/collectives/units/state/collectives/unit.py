"""Group-bound storage outlives handles and graph generations in the borrowing units."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from core.context.resources import ResourceKind


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        self.ctx = ctx
        self.group = ctx.use("comm.group@1")
        if spec := config["comm.pcie_ipc"]:
            from state.collectives.pcie_ipc import PcieIpc

            hidden, rows = spec["hidden"], tuple(spec["rows"])
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[spec["dtype"]]
            layout = (self.group.device_group, hidden, rows, dtype, spec.get("cache"))
            ipc = ctx.retain("pcie", layout, lambda: PcieIpc(*layout), PcieIpc.close, kind=ResourceKind.HANDLE)
            ctx.register("comm.group@1", ipc.reduce, label="PCIe IPC all-reduce")
        ctx.provide("state.collectives@1", self)

    def symmetric(self, name: str, layout: tuple[Any, ...], allocate: Callable[[], Any]) -> Any:
        key = self.group.device_group, torch.cuda.current_device(), layout
        return self.ctx.retain(name, key, allocate, lambda buf: buf.destroy(), kind=ResourceKind.HANDLE)

    @staticmethod
    def alloc_nv18_multicast_staging(*args: Any, **kwargs: Any) -> Any:
        from state.collectives.nv18_multicast import alloc_nv18_multicast_staging

        return alloc_nv18_multicast_staging(*args, **kwargs)

    def vmm(self, purpose: str, in_bytes: int, out_bytes: int, rank: int, world: int,
            group: Any, device: torch.device, *, sig_bytes: int = 0) -> Any:
        from state.collectives.nv18_vmm import NV18VMMAllocation

        return NV18VMMAllocation.lease(self.ctx, purpose, in_bytes, out_bytes, rank, world,
                                       group, device, sig_bytes=sig_bytes)
