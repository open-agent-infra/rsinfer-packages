"""The host tier's copies run on a CUDA stream of their own (``state.host_cache.copies``) and must first
wait for what the worker queued on its compute stream, so that a backup reads the stores only once the
steps before it wrote them, and a restore writes them only after the steps before it. Without a GPU, the
CUDA calls are stand-ins that record what each stream was told to wait for."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest
import torch

from state.host_cache.copies import Copies


class FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited: list[FakeStream] = []

    def wait_stream(self, other: FakeStream) -> None:
        self.waited.append(other)

    def synchronize(self) -> None:
        pass


class FakeEvent:
    def record(self, stream: Any = None) -> None:
        pass

    def query(self) -> bool:
        return True


def test_the_copy_stream_waits_for_the_compute_stream_not_for_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    compute = FakeStream("compute")
    current = [compute]

    @contextmanager
    def stream(s: FakeStream) -> Generator[None]:
        current.append(s)
        try:
            yield
        finally:
            current.pop()

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: FakeStream("copy"))
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current[-1])
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    copies = Copies(torch.device("cuda", 0))
    assert copies.to_host([]).ready() and copies.to_device([]).ready()
    assert [s.name for s in copies.stream.waited] == ["compute", "compute"]
