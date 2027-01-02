"""``layers.linear``: SGLang's ``LinearBase`` forward at TP1 (``UnquantizedLinearMethod.apply``):
``gemm.linear@1`` on a weight view from the weight store."""

from __future__ import annotations

from typing import Any

import torch


class Linear:
    """``layers.linear@1``."""

    def __init__(self, catalog: Any) -> None:
        self._gemm_linear = catalog.slot("gemm.linear@1")

    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self._gemm_linear.run(x, weight, bias)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("layers.linear@1", Linear(ctx.use("kernels.catalog@1")))
