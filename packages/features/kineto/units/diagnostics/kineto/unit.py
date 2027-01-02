"""Record only during an explicit profiling window, without wrapping the model or its step."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        self.rank = ctx.instance.proc.index
        self.activities = [torch.profiler.ProfilerActivity.CPU]
        if any("cuda" in dev.capabilities for dev in ctx.platform.devices()):
            self.activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.active: tuple[torch.profiler.profile, Path] | None = None
        ctx.effect(lambda: self.close, label="Kineto window")
        ctx.on_config("kineto.directory", self.window)
        self.window(config["kineto.directory"])

    def window(self, directory: str) -> None:
        self.close()
        if directory:
            output = Path(directory) / f"rank-{self.rank}.json.gz"
            if not output.is_absolute() or not output.parent.is_dir() or output.exists():
                raise ValueError(f"expected a fresh trace destination, got {output}")
            profiler = torch.profiler.profile(activities=self.activities, record_shapes=True)
            profiler.start()
            self.active = profiler, output

    def close(self) -> None:
        if self.active:
            profiler, path = self.active
            self.active = None
            profiler.stop()
            profiler.export_chrome_trace(str(path))
