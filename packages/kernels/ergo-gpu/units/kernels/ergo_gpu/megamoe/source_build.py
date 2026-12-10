"""Minimal self-contained SM100/SM103 Ergo MegaMoE C++/CUDA JIT extension builder.
Adapted from DeepSeek DeepGEMM (see LICENSE.deepseek).
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


def _find_third_party_include() -> str:
    """Locate pre-installed cute/cutlass/deep_jit headers without importing deep_gemm binary."""
    env_inc = os.environ.get("ERGO_MEGAMOE_INCLUDE_DIR", "")
    if env_inc and os.path.isdir(env_inc):
        return env_inc
    spec = importlib.util.find_spec("deep_gemm")
    if spec is not None and spec.origin is not None:
        inc = Path(spec.origin).resolve().parent / "include"
        if (inc / "deep_jit").is_dir() and (inc / "cutlass").is_dir():
            return str(inc)
    return ""


def available(device: Any = None) -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda:0")
    if getattr(dev, "type", "cuda") != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    if major < 10:
        return False
    return bool(_find_third_party_include())


def build(device: Any = None) -> Any:
    """Compile (once, cached by source hash) and return the Ergo MegaMoE C++ extension."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    if not CUDA_HOME:
        raise RuntimeError("CUDA_HOME is required to build Ergo MegaMoE extension")
    third_party_inc = _find_third_party_include()
    if not third_party_inc:
        raise RuntimeError("Could not locate cute/cutlass/deep_jit headers for Ergo MegaMoE")

    dev = device if device is not None else torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    arch_str = f"{major}.{minor}a"

    root = Path(__file__).resolve().parent
    paths = [
        root / "bindings.cpp",
        *sorted((root / "csrc").rglob("*")),
        *sorted((root / "include").rglob("*")),
    ]
    digest = hashlib.sha256()
    for path in paths:
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    digest.update(
        repr((torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi(), arch_str, third_party_inc)).encode()
    )
    key = digest.hexdigest()[:16]
    mod_name = "ergo_sm103_megamoe_" + key
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing

    cache_root = Path(os.environ.get("ERGO_MEGAMOE_CACHE_DIR", Path.home() / ".cache" / "rsinfer_ergo_megamoe"))
    cache = cache_root / key
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("DG_JIT_CACHE_DIR", str(cache / "jit"))
    os.environ.setdefault("MAX_JOBS", "4")

    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_str
    try:
        mod: Any = load(
            name=mod_name,
            sources=[str(root / "bindings.cpp")],
            extra_include_paths=[
                str(root),
                str(root / "include"),
                third_party_inc,
                str(Path(CUDA_HOME) / "include"),
                str(Path(CUDA_HOME) / "include/cccl"),
            ],
            extra_cflags=["-O3", "-std=c++20", "-Wno-psabi", "-Wno-deprecated-declarations"],
            extra_ldflags=["-L" + str(Path(CUDA_HOME) / "lib64"), "-lcudart", "-lcuda"],
            with_cuda=True,
            build_directory=str(cache),
            verbose=False,
        )
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
    mod.init(str(root), third_party_inc)
    atexit.register(mod.shutdown)
    return mod
