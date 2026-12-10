"""``layers.sampler``: SGLang's ``Sampler`` with per-request seeds (``sample.seeded@1``). A
request's seed is set by the scheduler at admission (``SamplingParams.seed``); none draws as 0."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from core.contracts.sampling import SamplingParams


class Sampler:
    """``layers.sampler@1``."""

    def __init__(self, catalog: Any, force_topk: int = 0) -> None:
        self.catalog = catalog
        self.force_topk = force_topk

    def sample(self, logits: torch.Tensor, params: Sequence[SamplingParams],
               positions: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """One token per row of ``logits``; ``positions``: of each row's last input token."""
        indices = None
        if 0 < self.force_topk < logits.shape[-1]:
            # DeepInfer's force-top-k mode caps the vocabulary before temperature and top-p.
            logits, indices = self.catalog.call("sample.topk@1",
                {"vocab": logits.shape[-1], "k": self.force_topk}, logits, self.force_topk)
        sampled = self.catalog.call("sample.seeded@1", {"vocab": logits.shape[-1]}, logits,
                                 [p.temperature for p in params], [p.top_p for p in params],
                                 [p.top_k for p in params], [p.seed or 0 for p in params], positions)
        if indices is not None:
            sampled = indices.gather(-1, sampled.long().unsqueeze(-1)).squeeze(-1).to(torch.int32)
        return sampled

    def argmax(self, logits: torch.Tensor, *, dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Greedy token ids through ``sample.seeded@1`` so draft steps use the fast sampling kernel."""
        n = int(logits.shape[0])
        if n == 0:
            return logits.new_empty((0,), dtype=dtype)
        out = self.catalog.call("sample.seeded@1", {"vocab": logits.shape[-1]}, logits,
                                [0.0] * n, [1.0] * n, [1] * n, [0] * n, [0] * n)
        return out if out.dtype == dtype else out.to(dtype)

    def accept(self, logits: torch.Tensor, drafts: torch.Tensor, params: Sequence[SamplingParams],
               starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A verify step's tokens ``[rows, D]`` and accepted lengths ``[rows]`` (``spec.accept@1``,
        doc/specs/mtp.md): ``logits`` ``[rows, D, vocab]``, ``drafts`` ``[rows, D - 1]``, ``starts`` each
        row's length before the step."""
        if self.force_topk:
            raise ValueError("sampler.force_topk requires non-speculative decoding")
        return self.catalog.call("spec.accept@1", {"vocab": logits.shape[-1]}, logits, drafts,
                                 [p.temperature for p in params], [p.top_p for p in params],
                                 [p.top_k for p in params], [p.seed or 0 for p in params], starts)

    def post_accept(self, tokens: torch.Tensor, accept: torch.Tensor, starts: torch.Tensor, idx: torch.Tensor,
                    last_tok_table: torch.Tensor, committed_dev: torch.Tensor, commit_steps: torch.Tensor,
                    kept: torch.Tensor, extend_last_idx: torch.Tensor, steps: int, track_grid: int) -> None:
        """Update post-accept speculative metadata through the resolved ``spec.post_accept@1`` kernel."""
        self.catalog.call("spec.post_accept@1", {}, tokens, accept, starts, idx, last_tok_table,
                          committed_dev, commit_steps, kept, extend_last_idx, steps, track_grid)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("layers.sampler@1", Sampler(ctx.use("kernels.catalog@1"), config["sampler.force_topk"]))
