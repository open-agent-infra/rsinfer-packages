"""Unit tests for ``feature-mooncake`` (``state.mooncake_backend``)."""

from __future__ import annotations

import pytest

from state.mooncake_backend import _DEFAULT_MAX_BATCH_SEGMENTS, _resolve_max_batch_segments, resolve_local_ip


def test_resolve_max_batch_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RSINFER_MOONCAKE_MAX_BATCH_SEGMENTS", raising=False)
    assert _resolve_max_batch_segments() == _DEFAULT_MAX_BATCH_SEGMENTS
    assert _resolve_max_batch_segments(512) == 512
    assert _resolve_max_batch_segments(-10) == 0

    monkeypatch.setenv("RSINFER_MOONCAKE_MAX_BATCH_SEGMENTS", "1024")
    assert _resolve_max_batch_segments() == 1024

    monkeypatch.setenv("RSINFER_MOONCAKE_MAX_BATCH_SEGMENTS", "not-an-int")
    assert _resolve_max_batch_segments() == _DEFAULT_MAX_BATCH_SEGMENTS


def test_resolve_local_ip_explicit() -> None:
    assert resolve_local_ip("10.0.0.1") == "10.0.0.1"
