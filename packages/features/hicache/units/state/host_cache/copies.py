"""Copies between the device stores and host slots, on a stream of their own.

A GPU copy is queued on the copy stream after what the step stream has queued so far, and finishes
when its event has passed (``Copy.ready``): nothing on the host waits for it, and the steps go on.
A batch moves per segment: one gather of its rows on the device and one copy per run of adjacent
host slots, the other way round for a restore. On the CPU the copies happen at once.

What a copy reads or writes stays put until it is ready: the ledger keeps the device items, the
caller pins the host slots.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .direct_pool import DirectPool, runs


@dataclass(frozen=True)
class Job:
    """Items of one layout: device rows (one view per segment, ``layout.rows``) and host slots."""

    views: Sequence[torch.Tensor]
    items: Sequence[int]
    """Ledger item ids: row ``i + 1`` of every view."""
    pool: DirectPool
    slots: Sequence[int]


@dataclass
class Copy:
    event: Any = None
    keep: list[torch.Tensor] = field(default_factory=list[torch.Tensor])
    """Host tensors the queued copies read, alive until they ran."""

    def ready(self) -> bool:
        return self.event is None or bool(self.event.query())

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()


class Copies:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream: Any = torch.cuda.Stream(device) if device.type == "cuda" else None

    def to_host(self, jobs: Sequence[Job]) -> Copy:
        """Device items into host slots."""
        return self._run(jobs, host=True)

    def to_device(self, jobs: Sequence[Job]) -> Copy:
        """Host slots into device items."""
        return self._run(jobs, host=False)

    def synchronize(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    def _run(self, jobs: Sequence[Job], *, host: bool) -> Copy:
        if self.stream is None:
            for job in jobs:
                index = torch.tensor([i + 1 for i in job.items], dtype=torch.int64)
                self._segments(job, index, host=host, non_blocking=False)
            return Copy()
        keep: list[torch.Tensor] = []
        compute = torch.cuda.current_stream(self.device)  # inside the block below, current is the copy stream
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(compute)
            for job in jobs:
                pinned = torch.tensor([i + 1 for i in job.items], dtype=torch.int64).pin_memory()
                keep.append(pinned)
                self._segments(job, pinned.to(self.device, non_blocking=True), host=host, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.stream)
        return Copy(event, keep)

    @staticmethod
    def _segments(job: Job, index: torch.Tensor, *, host: bool, non_blocking: bool) -> None:
        for view, region in zip(job.views, job.pool.regions, strict=True):
            for first, count, at in runs(job.slots):
                rows = index[at:at + count]
                if host:
                    region[first:first + count].copy_(view.index_select(0, rows), non_blocking=non_blocking)
                else:
                    view.index_copy_(0, rows, region[first:first + count].to(view.device, non_blocking=non_blocking))
