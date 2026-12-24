"""``layers.sampler``: SGLang's ``Sampler`` with per-request seeds (``sample.seeded@1``). A
request's seed is set by the scheduler at admission (``SamplingParams.seed``); none draws as 0."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from core.common.pinned import PinnedRing
from core.contracts.sampling import SamplingParams


def _mask_early_stops(
    staging: PinnedRing,
    logits: torch.Tensor,
    params: Sequence[SamplingParams],
    positions: Sequence[int] | torch.Tensor,
) -> None:
    groups: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for row, setting in enumerate(params):
        if setting.suppress_stop_ids:
            groups.setdefault(setting.suppress_stop_ids, []).append((row, setting.stop_before_position))
    for token_ids, entries in groups.items():
        tokens = staging.indices(token_ids, logits.device)
        if isinstance(positions, torch.Tensor):
            rows = staging.indices([row for row, _ in entries], logits.device)
            bounds = staging.indices([bound for _, bound in entries], logits.device)
            early = positions.index_select(0, rows) < bounds
            selected = logits[rows[:, None], tokens]
            logits[rows[:, None], tokens] = selected.masked_fill(early[:, None], float("-inf"))
        else:
            active = [row for row, bound in entries if positions[row] < bound]
            if active:
                rows = staging.indices(active, logits.device)
                logits[rows[:, None], tokens] = float("-inf")


def _can_link_uncapped(catalog: Any) -> bool:
    """True when startup linking can resolve an unshaped ``sample.seeded@1`` slot."""
    dispatch = catalog.dispatch
    if ("common", "sample.seeded@1") not in dispatch.ranges:
        return not dispatch.locked
    try:
        want = dispatch.match("common", "sample.seeded@1", 1)
        solution = catalog.describe(want)
    except LookupError:
        return False
    return not solution.shapes


class Sampler:
    """``layers.sampler@1``."""

    def __init__(self, catalog: Any, force_topk: int = 0) -> None:
        self._catalog = catalog
        self._sample_topk = catalog.slot("sample.topk@1")
        seeded_shape = {"vocab": force_topk} if force_topk > 0 else {}
        self._seeded_vocab = seeded_shape.get("vocab")
        self._sample_seeded = catalog.slot("sample.seeded@1", **seeded_shape)
        # Eagerly register the uncapped slot whenever startup linking can resolve an unshaped
        # sample.seeded@1 solution so catalog.begin() links both slots before any CUDA graph
        # capture. When dispatch pins a shape-constrained (or not-yet-registered) solution, keep
        # it deferred so capped startup is unaffected.
        self._sample_seeded_uncapped = (
            self._sample_seeded if not seeded_shape
            else (catalog.slot("sample.seeded@1") if _can_link_uncapped(catalog) else None)
        )
        self._spec_greedy_verify = catalog.slot("spec.greedy_verify@1")
        self._spec_accept = catalog.slot("spec.accept@1")
        self._spec_post_accept = catalog.slot("spec.post_accept@1")
        self.force_topk = force_topk
        self._pin = PinnedRing()

    def _uncapped_seeded(self) -> Any:
        if self._sample_seeded_uncapped is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "layers.sampler: uncapped sample.seeded@1 slot was not linked at startup "
                    "and cannot be created during CUDA graph capture"
                )
            # An explicit shape-constrained dispatch entry cannot link an unshaped slot at startup.
            self._sample_seeded_uncapped = self._catalog.slot("sample.seeded@1")
        return self._sample_seeded_uncapped

    def sample(self, logits: torch.Tensor, params: Sequence[SamplingParams],
               positions: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """One token per row of ``logits``; ``positions``: of each row's last input token."""
        _mask_early_stops(self._pin, logits, params, positions)
        indices = None
        cap = self.force_topk
        if 0 < cap < logits.shape[-1]:
            # Force-top-k mode caps the vocabulary before temperature and top-p.
            logits, indices = self._sample_topk.run(logits, cap)
        seeded = self._sample_seeded
        if self._seeded_vocab is not None and (cap <= 0 or logits.shape[-1] != self._seeded_vocab):
            seeded = self._uncapped_seeded()
        sampled = seeded.run(logits,
                             [p.temperature for p in params], [p.top_p for p in params],
                             [p.top_k for p in params], [p.seed or 0 for p in params], positions)
        if indices is not None:
            sampled = indices.gather(-1, sampled.long().unsqueeze(-1)).squeeze(-1).to(torch.int32)
        return sampled

    def argmax(self, logits: torch.Tensor, *, dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Greedy argmax over the full vocabulary through ``sample.seeded@1``."""
        if logits.ndim == 1:
            return logits.to(dtype)
        n = logits.shape[0]
        if n == 0:
            return logits.new_empty((0,), dtype=dtype)
        out = self._uncapped_seeded().run(logits, (), (), (), (), ())
        return out if out.dtype == dtype else out.to(dtype)

    def accept(self, logits: torch.Tensor, drafts: torch.Tensor, params: Sequence[SamplingParams],
               starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A verify step's tokens ``[rows, D]`` and accepted lengths ``[rows]`` (``spec.accept@1``,
        doc/specs/mtp.md): ``logits`` ``[rows, D, vocab]``, ``drafts`` ``[rows, D - 1]``, ``starts`` each
        row's length before the step."""
        if self.force_topk:
            raise ValueError("sampler.force_topk requires non-speculative decoding")
        if any(p.suppress_stop_ids for p in params):
            rows, steps, vocab = logits.shape
            flat_logits = logits.reshape(rows * steps, vocab)
            positions = (starts[:, None] + torch.arange(steps, device=starts.device)).flatten()
            _mask_early_stops(self._pin, flat_logits, [p for p in params for _ in range(steps)], positions)
            logits = flat_logits.view(rows, steps, vocab)
        if logits.is_cuda and all(0 <= p.temperature < 1e-6 or p.top_k == 1 for p in params):
            return self._spec_greedy_verify.run(logits, drafts)
        return self._spec_accept.run(logits, drafts,
                                 [p.temperature for p in params], [p.top_p for p in params],
                                 [p.top_k for p in params], [p.seed or 0 for p in params], starts)

    def post_accept(self, tokens: torch.Tensor, accept: torch.Tensor, starts: torch.Tensor, idx: torch.Tensor,
                    last_tok_table: torch.Tensor, committed_dev: torch.Tensor, commit_steps: torch.Tensor,
                    kept: torch.Tensor, extend_last_idx: torch.Tensor, steps: int, track_grid: int) -> None:
        """Update post-accept speculative metadata through the resolved ``spec.post_accept@1`` kernel."""
        self._spec_post_accept.run(tokens, accept, starts, idx, last_tok_table,
                          committed_dev, commit_steps, kept, extend_last_idx, steps, track_grid)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("layers.sampler@1", Sampler(ctx.use("kernels.catalog@1"), config["sampler.force_topk"]))
