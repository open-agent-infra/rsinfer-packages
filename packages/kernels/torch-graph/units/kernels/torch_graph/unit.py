"""Capture-only attention fallbacks for the host-reading reference (stage2-contract.md §6).

These kernels attend over ``batch.max_context_len`` per lane. ``CAPTURE`` keeps that work out
of eager steps and caps the default decode buckets at 8 rows instead of 64 when selected.

For graph ablations, pin ``plan.graph_buckets`` and ``batch.max_context_len`` in both arms.
Save ``resolved["cuda_graph"]`` and ``resolved["dispatch"]`` (the catalog receipt) for each run.
Attribute launch savings only at matched rows and extents where replay is active and the graph
and eager phase solution IDs match. Report bucket coverage and fixed-capacity MoE padding
separately.
"""

from __future__ import annotations

from typing import Any

from core.contracts.kernels import CAPTURE, Implementation, Solution
from kernels.torch_graph import ops


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        for definition, fn in (("attn.decode@1", ops.attention_decode),
                               ("attn.extend@1", ops.attention_extend)):
            solution = f"torch_graph.{definition}"
            ctx.register("kernels.catalog@1", Implementation(
                Solution(solution, definition, f"{fn.__module__}:{fn.__name__}", library="torch",
                         capturable=True, requires=[CAPTURE]), fn), label=f"solution {solution}")
