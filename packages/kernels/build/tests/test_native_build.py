"""Unit tests for ``cuda-build`` (``kernels.native_build``)."""

from __future__ import annotations

import pytest

from core.context.resources import Resources, native_handle
from kernels.native_build import build_cuda_extension, prewarm


def test_prewarm_propagates_native_handle_owner() -> None:
    host = Resources(None)
    calls: list[int] = []

    def load() -> object:
        calls.append(1)
        return object()

    with host.bind():
        prewarm([("library", lambda: native_handle("cuda_build_test_lib", load))], jobs=2)
        prewarm([("library", lambda: native_handle("cuda_build_test_lib", load))], jobs=2)
    assert len(calls) == 1


def test_prewarm_raises_when_target_returns_none() -> None:
    with pytest.raises(RuntimeError, match="returned no module"):
        prewarm([("missing", lambda: None)], jobs=1)


def test_build_cuda_extension_returns_none_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import kernels.native_build as nb

    monkeypatch.setattr(nb, "cuda_available", lambda: False)
    assert build_cuda_extension("test_ext", "op.cu", "") is None
