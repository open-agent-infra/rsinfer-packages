"""Per-target CUDA libraries. Prepare and live loading use identical keys and locks."""

from __future__ import annotations

import ctypes
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any

from core.common.build_lock import build_cached
from core.context.resources import native_handle
from platforms.torch_eager.build import artifact_key, capability, cuda_available, declared, extension, nvcc_path


def prewarm(targets: Sequence[tuple[str, Callable[[], Any]]], jobs: int = 4) -> None:
    """Never publish an incomplete target set. Propagate the native handle owner into build threads."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [(name, pool.submit(copy_context().run, fn)) for name, fn in targets]
        for name, task in tasks:
            if task.result() is None:
                raise RuntimeError(f"CUDA build returned no module for {name}")


def pybind(name: str, sources: Sequence[Path], *, unit: Path, cache_dir: Path | None = None,
           flags: Sequence[str] = (), link: Sequence[str] = ()) -> Any:
    return extension(name, sources, unit=unit, cache_dir=cache_dir,
                     extra_cflags=("-O3", "-std=c++20", "-fvisibility=hidden"),
                     extra_cuda_cflags=("-O3", "-std=c++20", *flags), extra_ldflags=link)


def shared_library(prefix: str, sources: Sequence[Path], *, unit: Path, cache_dir: Path,
                   flags: Sequence[str]) -> ctypes.CDLL:
    root, inputs = declared(unit)
    major, minor = capability()
    sm = f"{major}{minor}{'a' if major >= 9 else ''}"
    command = [nvcc_path(), "-O3", "-Xcompiler=-fPIC", f"-gencode=arch=compute_{sm},code=sm_{sm}", *flags]
    key = artifact_key(root, inputs, sources, command, cache_dir, lambda _: command)
    name = f"{prefix}_{key}"
    filename = name + ".so"

    def compile_library(stage: Path) -> None:
        subprocess.run([*command[:4], "-shared", *map(str, sources), *command[4:], "-o", str(stage / filename)],
                       check=True)

    return native_handle(name, lambda: build_cached(cache_dir / name, filename, compile_library,
                                                    lambda path: ctypes.CDLL(str(path))))


def build_cuda_extension(prefix: str, filename: str, source: str,
                         extra_cuda_cflags: Sequence[str] = ("-O3",)) -> Any:
    if not cuda_available():
        return None
    return extension(prefix, (), generated={filename: source}, extra_cuda_cflags=extra_cuda_cflags)
