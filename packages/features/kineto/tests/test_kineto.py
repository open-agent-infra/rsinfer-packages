"""Unit tests for ``kineto`` (``diagnostics.kineto``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from diagnostics.kineto.unit import Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.instance = SimpleNamespace(proc=SimpleNamespace(index=0))
        self.platform = SimpleNamespace(devices=lambda: [SimpleNamespace(capabilities=set())])
        self.hooks: dict[str, Any] = {}
        self.effects: list[Any] = []

    def effect(self, fn: Any, *, label: str = "") -> None:
        self.effects.append((label, fn))

    def on_config(self, key: str, fn: Any) -> None:
        self.hooks[key] = fn


def test_kineto_window_validates_destination_and_writes_trace(tmp_path: Path) -> None:
    ctx = _FakeCtx()
    unit = Unit(ctx, {"kineto.directory": ""})
    assert unit.active is None and "kineto.directory" in ctx.hooks

    with pytest.raises(ValueError, match="fresh trace destination"):
        unit.window("relative/path")

    unit.window(str(tmp_path))
    assert unit.active is not None
    unit.window("")
    assert unit.active is None
    assert (tmp_path / "rank-0.json.gz").is_file()
