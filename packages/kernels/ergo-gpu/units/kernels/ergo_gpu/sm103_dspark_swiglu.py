"""SM103 Blackwell DSpark SwiGLU FFN Runtime.

Accelerates all 5 DSpark draft FFN layers (``H=8192, I_loc=2048``, ``gate_up[4096, 8192]`` +
``silu_and_mul`` + ``down[8192, 2048]``) across every concurrency ``C=1..256``:
  - ``M <= 64`` (``B=1..8``): Split-K=2 cuBLASLt ``algo_id=66`` ``gate_up`` + inline NVRTC PDL
    ``split_swiglu`` reduction/activation + cuBLASLt ``algo_id=66`` ``down`` (``1.39x`` at ``M=8``!).
  - ``M > 256`` (``B=33..256``): Fused ``quack`` Blackwell ``tcgen05`` gated SwiGLU GEMM
    (supports both ``quack.gemm_interface.gemm_gated_tuned`` and ``quack.gemm_act._compile_gemm_act``
    with ``gemm_cls_name="gated", activation="swiglu", concat_layout=("B",)`` — eliminates the
    ``[M, 4096]`` HBM roundtrip!), paired with ``quack.gemm`` or SM103 cuBLASLt ``down`` (tile 414).
  - ``64 < M <= 256`` (or if ``quack`` gated API is unavailable): returns ``None`` for clean fallback
    to ``ErgoLtRuntime`` + fused CUDA ``silu_and_mul``.

100% CUDA-Graph capturable (zero host syncs, zero allocations during replay), instance-scoped on
``DSparkSwigluRuntime`` (zero module-level mutable globals), cleanly released in ``close()``.
"""

from __future__ import annotations

import ctypes as ct
import importlib
import os
from dataclasses import replace
from typing import Any

import torch

_quack_default_config: Any = None
_quack_gemm_gated_tuned: Any = None
_quack_gemm_tuned: Any = None
_quack_v2_ok: bool = False
try:
    _quack_iface: Any = importlib.import_module("quack.gemm_interface")
    _quack_default_config = _quack_iface.default_config
    _quack_gemm_gated_tuned = _quack_iface.gemm_gated_tuned
    _quack_gemm_tuned = _quack_iface.gemm_tuned
    _quack_v2_ok = True
except Exception:
    pass

_quack_v1_mods: tuple[Any, ...] | None = None
_quack_v1_down: Any = None
_quack_v1_ok: bool = False
if not _quack_v2_ok:
    try:
        _q_gemm: Any = importlib.import_module("quack.gemm")
        _q_act: Any = importlib.import_module("quack.gemm_act")
        _q_mixin = getattr(_q_act, "GemmGatedMixin", getattr(_q_act, "GemmActMixin", None))
        if _q_mixin is not None and hasattr(_q_act, "_compile_gemm_act") and hasattr(_q_gemm, "gemm"):
            _quack_v1_down = _q_gemm.gemm
            _quack_v1_mods = (
                _q_act._compile_gemm_act,
                _q_mixin,
                _q_act.get_device_capacity,
                _q_act.get_max_active_clusters,
                _q_act.make_scheduler_args,
                _q_act.make_varlen_args,
                _q_act.torch2cute_dtype_map,
            )
            _quack_v1_ok = True
    except Exception:
        pass

_SPLIT_SWIGLU_CUDA = b"""
// Each uint2 contains four contiguous BF16 channels.
__device__ unsigned activate_pair(unsigned ga, unsigned gb, unsigned ua, unsigned ub) {
    unsigned result = 0;
    #pragma unroll
    for (int lane = 0; lane < 2; ++lane) {
        const int shift = 16 * lane;
        const float gate = __uint_as_float((ga >> shift) << 16)
                         + __uint_as_float((gb >> shift) << 16);
        const float up = __uint_as_float((ua >> shift) << 16)
                       + __uint_as_float((ub >> shift) << 16);
        const float y = __fdividef(gate, 1.f + __expf(-gate)) * up;
        unsigned short bf16;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bf16) : "f"(y));
        result |= unsigned(bf16) << shift;
    }
    return result;
}
extern "C" __global__ void split_swiglu(const uint2* partial, uint2* act, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned j = (i / 512) * 1024 + i % 512;
    const unsigned stride = count / 2;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const uint2 ga = partial[j], gb = partial[stride + j];
    const uint2 ua = partial[j + 512], ub = partial[stride + j + 512];
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    act[i] = make_uint2(activate_pair(ga.x, gb.x, ua.x, ub.x),
                        activate_pair(ga.y, gb.y, ua.y, ub.y));
}
"""

_PREWARM_SMALL_M: tuple[int, ...] = (7, 8, 16, 24, 32, 40, 48, 56, 64)
_PREWARM_MID_DOWN_M: tuple[int, ...] = (
    704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280,
)


class _LaunchAttribute(ct.Structure):
    _fields_ = [("id", ct.c_int), ("padding", ct.c_int), ("value", ct.c_int * 16)]


class _LaunchConfig(ct.Structure):
    _fields_ = [
        ("grid", ct.c_uint * 3),
        ("block", ct.c_uint * 3),
        ("shared", ct.c_uint),
        ("stream", ct.c_void_p),
        ("attrs", ct.POINTER(_LaunchAttribute)),
        ("count", ct.c_uint),
    ]


class _Heuristic(ct.Structure):
    _fields_ = [
        ("algo", ct.c_uint64 * 8),
        ("workspace", ct.c_size_t),
        ("status", ct.c_int),
        ("waves", ct.c_float),
        ("reserved", ct.c_int * 4),
    ]


class _SplitActivation:
    """NVRTC-compiled Blackwell PDL split-K=2 SwiGLU reduction + activation kernel."""

    def __init__(self) -> None:
        self.driver: Any = ct.CDLL("libcuda.so.1")
        self.module: ct.c_void_p | None = ct.c_void_p()
        self.function: ct.c_void_p | None = ct.c_void_p()
        self.pdl = _LaunchAttribute()
        self.pdl.id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        self.pdl.value[0] = 1
        cuda_ver = (torch.version.cuda or "12.0").split(".")[0]
        nvrtc = ct.CDLL(f"libnvrtc.so.{cuda_ver}")
        program = ct.c_void_p()
        self._check(nvrtc.nvrtcCreateProgram(ct.byref(program), _SPLIT_SWIGLU_CUDA, b"split.cu", 0, None, None))
        try:
            options = (ct.c_char_p * 1)(b"--gpu-architecture=compute_90")
            if nvrtc.nvrtcCompileProgram(program, len(options), options):
                size = ct.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode())
            size = ct.c_size_t()
            self._check(nvrtc.nvrtcGetPTXSize(program, ct.byref(size)))
            ptx = ct.create_string_buffer(size.value)
            self._check(nvrtc.nvrtcGetPTX(program, ptx))
            assert self.module is not None
            self._check(self.driver.cuModuleLoadData(ct.byref(self.module), ptx))
        finally:
            nvrtc.nvrtcDestroyProgram(ct.byref(program))
        try:
            assert self.function is not None and self.module is not None
            self._check(self.driver.cuModuleGetFunction(ct.byref(self.function), self.module, b"split_swiglu"))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check(code: int) -> None:
        if code:
            raise RuntimeError(f"CUDA driver/NVRTC status {code} in split_swiglu")

    def run(self, partial: torch.Tensor, act: torch.Tensor, m: int, stream: int) -> None:
        size = m * 2048
        threads = 32 if m <= 16 else 128
        dim = ct.c_uint * 3
        launch = _LaunchConfig(
            dim(size // (4 * threads), 1, 1),
            dim(threads, 1, 1),
            0,
            stream,
            ct.pointer(self.pdl),
            1,
        )
        values = (ct.c_uint64(partial.data_ptr()), ct.c_uint64(act.data_ptr()), ct.c_uint32(size))
        args = (ct.c_void_p * 3)(*(ct.addressof(v) for v in values))
        self._check(self.driver.cuLaunchKernelEx(ct.byref(launch), self.function, args, None))

    def close(self) -> None:
        if self.module and self.driver is not None:
            try:
                self.driver.cuModuleUnload(self.module)
            except Exception:
                pass
            self.module = None
        self.function = None
        self.driver = None


class _LtPlan:
    """Single cached cuBLASLt matmul plan with optional SM103 algorithm-66 specialization."""

    def __init__(self, state: _DeviceState, m: int, n: int, k: int, splits: int = 1, tile: int | None = None) -> None:
        self.state = state
        lib = state.lt
        self.operation: ct.c_void_p | None = ct.c_void_p()
        self.layouts: list[ct.c_void_p] = []
        self.algos: list[_Heuristic] = []
        self.choice = 0
        pref = ct.c_void_p()
        try:
            self._check(lib.cublasLtMatmulDescCreate(ct.byref(self.operation), 68, 0))
            transpose = ct.c_int(1)
            self._check(
                lib.cublasLtMatmulDescSetAttribute(self.operation, 3, ct.byref(transpose), ct.sizeof(transpose))
            )
            chunk = k // splits
            for rows, cols, ld, stride in ((chunk, n, k, chunk), (chunk, m, k, chunk), (n, m, n, m * n)):
                layout = ct.c_void_p()
                self._check(
                    lib.cublasLtMatrixLayoutCreate(
                        ct.byref(layout), 14, ct.c_uint64(rows), ct.c_uint64(cols), ct.c_int64(ld)
                    )
                )
                self.layouts.append(layout)
                if splits > 1:
                    for attr, value in ((5, ct.c_int(splits)), (6, ct.c_int64(stride))):
                        self._check(
                            lib.cublasLtMatrixLayoutSetAttribute(layout, attr, ct.byref(value), ct.sizeof(value))
                        )
            self._check(lib.cublasLtMatmulPreferenceCreate(ct.byref(pref)))
            size = ct.c_size_t(state.workspace_limit)
            self._check(lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, ct.byref(size), ct.sizeof(size)))
            found = ct.c_int()
            entries = (_Heuristic * 64)()
            a, b, d = self.layouts
            self._check(
                lib.cublasLtMatmulAlgoGetHeuristic(
                    state.handle, self.operation, a, b, d, d, pref, len(entries), entries, ct.byref(found)
                )
            )
            self.algos = [e for e in entries[: found.value] if e.status == 0]
            if not self.algos:
                raise RuntimeError(f"No cuBLASLt algorithm for ({m}, {n}, {k}, splits={splits})")
            if tile is not None:
                for i, entry in enumerate(self.algos):
                    tile_id = ct.c_uint32()
                    written = ct.c_size_t()
                    self._check(
                        lib.cublasLtMatmulAlgoConfigGetAttribute(
                            ct.byref(entry.algo), 1, ct.byref(tile_id), ct.sizeof(tile_id), ct.byref(written)
                        )
                    )
                    if tile_id.value == tile:
                        self.choice = i
                        break
        except BaseException:
            self.close()
            raise
        finally:
            if pref:
                lib.cublasLtMatmulPreferenceDestroy(pref)

    @staticmethod
    def _check(code: int) -> None:
        if code:
            raise RuntimeError(f"cuBLASLt status {code}")

    def configure_sm103(self, tile: int, option: int, cluster: int) -> None:
        state = self.state
        lib = state.lt
        entry = _Heuristic()
        algo = ct.byref(entry.algo)
        if lib.cublasLtMatmulAlgoInit(state.handle, 68, 0, 14, 14, 14, 14, 66, algo):
            return
        for attr, value in enumerate((tile, 1, 0, 0, option, 35, 0, cluster), start=1):
            field = (ct.c_uint16 if attr >= 7 else ct.c_uint32)(value)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, ct.byref(field), ct.sizeof(field)):
                return
        a, b, d = self.layouts
        check = _Heuristic()
        rc = lib.cublasLtMatmulAlgoCheck(state.handle, self.operation, a, b, d, d, algo, ct.byref(check))
        if rc == 0 and check.status == 0 and check.workspace <= state.workspace_limit:
            entry.workspace = check.workspace
            self.algos = [entry]
            self.choice = 0

    def run(self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, stream: int) -> None:
        state = self.state
        a, b, d = self.layouts
        p = ct.c_void_p
        assert state.workspace is not None
        self._check(
            state.lt.cublasLtMatmul(
                state.handle,
                self.operation,
                ct.byref(state.one),
                p(weight.data_ptr()),
                a,
                p(x.data_ptr()),
                b,
                ct.byref(state.zero),
                p(out.data_ptr()),
                d,
                p(out.data_ptr()),
                d,
                ct.byref(self.algos[self.choice].algo),
                p(state.workspace.data_ptr()),
                ct.c_size_t(state.workspace.numel()),
                p(stream),
            )
        )

    def close(self) -> None:
        if self.state.lt is not None:
            for layout in self.layouts:
                self.state.lt.cublasLtMatrixLayoutDestroy(layout)
            if self.operation:
                self.state.lt.cublasLtMatmulDescDestroy(self.operation)
        self.layouts.clear()
        self.operation = None
        self.algos.clear()


class _DeviceState:
    """Per-device cuBLASLt handle, NVRTC PDL reducer, QuACK gated kernels, and preallocated buffers."""

    def __init__(self, device: torch.device, max_m: int = 2048) -> None:
        self.device = device
        self.max_m = max_m
        self.workspace_limit = 32 << 20
        with torch.inference_mode(False):
            self.gu = torch.empty((128, 4096), dtype=torch.bfloat16, device=device)
            storage = torch.empty(max_m * 2112, dtype=torch.bfloat16, device=device)
            self.act_storage = storage
            self.act = storage[: max_m * 2048].view(max_m, 2048)
            self.large_act = storage.view(max_m, 2112)[:, :2048]
            self.workspace: torch.Tensor | None = torch.empty(self.workspace_limit, dtype=torch.uint8, device=device)
        cuda_ver = (torch.version.cuda or "12.0").split(".")[0]
        self.lt: Any = ct.CDLL(f"libcublasLt.so.{cuda_ver}")
        self.handle: ct.c_void_p | None = ct.c_void_p()
        self.plans: dict[tuple[int, int], _LtPlan] = {}
        self.reducer: _SplitActivation | None = None
        self.one = ct.c_float(1.0)
        self.zero = ct.c_float(0.0)
        self.gated_mid: Any = None
        self.gated_hi1: Any = None
        self.gated_hi2: Any = None
        self.down_mid: Any = None
        self.down_hi2: Any = None
        self.v1_kernels: dict[tuple[int, int, bool], Any] = {}
        self.v1_clusters: dict[int, int] = {}
        self.v1_ready: bool = False
        with torch.cuda.device(device):
            _LtPlan._check(self.lt.cublasLtCreate(ct.byref(self.handle)))
            try:
                self.reducer = _SplitActivation()
                if _quack_v2_ok and _quack_default_config is not None:
                    base = _quack_default_config(device)
                    self.gated_mid = replace(
                        base,
                        tile_m=256,
                        tile_n=128,
                        tile_k=64,
                        cluster_m=2,
                        cluster_n=2,
                        max_swizzle_size=4,
                        is_dynamic_persistent=True,
                    )
                    self.gated_hi1 = replace(
                        base,
                        tile_m=256,
                        tile_n=256,
                        tile_k=64,
                        cluster_m=2,
                        cluster_n=1,
                        max_swizzle_size=1,
                        is_dynamic_persistent=False,
                    )
                    self.gated_hi2 = replace(
                        base,
                        tile_m=256,
                        tile_n=448,
                        tile_k=64,
                        cluster_m=2,
                        cluster_n=1,
                        max_swizzle_size=1,
                        is_dynamic_persistent=True,
                    )
                    self.down_mid = replace(
                        base,
                        tile_m=128,
                        tile_n=224,
                        tile_k=64,
                        cluster_m=1,
                        cluster_n=1,
                        max_swizzle_size=4,
                        is_dynamic_persistent=True,
                        swap_ab=True,
                    )
                    self.down_hi2 = replace(
                        base,
                        tile_m=256,
                        tile_n=160,
                        tile_k=64,
                        cluster_m=2,
                        cluster_n=1,
                        max_swizzle_size=4,
                        is_dynamic_persistent=False,
                    )
                elif _quack_v1_ok and _quack_v1_mods is not None:
                    try:
                        get_max_active_clusters = _quack_v1_mods[3]
                        self.v1_clusters[2] = int(get_max_active_clusters(2))
                        self.v1_clusters[4] = int(get_max_active_clusters(4))
                        self.v1_ready = True
                    except Exception:
                        self.v1_ready = False
                for m in _PREWARM_SMALL_M:
                    self._ensure_small_plans(m)
                for m in _PREWARM_MID_DOWN_M:
                    self._ensure_mid_down_plan(m)
            except BaseException:
                self.close()
                raise

    def get_v1_gated_kernel(self, tile_n: int, cluster_n: int, dynamic: bool) -> Any | None:
        if not self.v1_ready or _quack_v1_mods is None:
            return None
        key = (tile_n, cluster_n, dynamic)
        k = self.v1_kernels.get(key)
        if k is not None:
            return k
        (
            _compile_gemm_act,
            _mixin,
            get_device_capacity,
            _get_max_active_clusters,
            _make_scheduler_args,
            _make_varlen_args,
            torch2cute_dtype_map,
        ) = _quack_v1_mods
        bf16 = torch2cute_dtype_map[torch.bfloat16]
        try:
            with torch.cuda.device(self.device):
                k = _compile_gemm_act(
                    a_dtype=bf16,
                    b_dtype=bf16,
                    d_dtype=None,
                    c_dtype=None,
                    postact_dtype=bf16,
                    a_major="k",
                    b_major="k",
                    d_major=None,
                    c_major=None,
                    postact_major="n",
                    tile_shape_mn=(256, tile_n),
                    cluster_shape_mnk=(2, cluster_n, 1),
                    pingpong=False,
                    persistent=True,
                    is_dynamic_persistent=dynamic,
                    activation="swiglu",
                    rowvec_dtype=None,
                    colvec_dtype=None,
                    colvec_ndim=0,
                    varlen_m=False,
                    gather_A=False,
                    concat_layout=("B",),
                    device_capacity=get_device_capacity(self.device),
                    gemm_cls_name="gated",
                )
            self.v1_kernels[key] = k
            return k
        except Exception:
            self.v1_ready = False
            return None

    def _ensure_small_plans(self, m: int) -> None:
        if (m, 4096) not in self.plans:
            tile = 10 if m <= 32 else 321
            p_gu = _LtPlan(self, m, 4096, 8192, splits=2, tile=tile)
            p_gu.configure_sm103(312 if m <= 32 else 321, 1, 3)
            self.plans[m, 4096] = p_gu
        if (m, 8192) not in self.plans:
            tile = 10 if m <= 32 else 321
            p_dn = _LtPlan(self, m, 8192, 2048, splits=1, tile=tile)
            p_dn.configure_sm103(10 if m <= 32 else 17, 1, 3)
            self.plans[m, 8192] = p_dn

    def _ensure_mid_down_plan(self, m: int) -> None:
        if (m, 8192) not in self.plans:
            p_dn = _LtPlan(self, m, 8192, 2048, splits=1, tile=29)
            p_dn.configure_sm103(414, 3, 6)
            self.plans[m, 8192] = p_dn

    def act_buffer(self, m: int, *, large: bool = False) -> torch.Tensor:
        """Return a persistent activation slice or a transient buffer on eager overflow so captured
        CUDA Graphs never lose their pinned ``act_storage`` address."""
        if m <= self.max_m:
            return (self.large_act if large else self.act)[:m]
        with torch.inference_mode(False):
            if large:
                return torch.empty((m, 2112), dtype=torch.bfloat16, device=self.device)[:, :2048]
            return torch.empty((m, 2048), dtype=torch.bfloat16, device=self.device)

    def close(self) -> None:
        for plan in self.plans.values():
            plan.close()
        self.plans.clear()
        self.v1_kernels.clear()
        if self.reducer is not None:
            self.reducer.close()
            self.reducer = None
        if self.handle and self.lt is not None:
            try:
                self.lt.cublasLtDestroy(self.handle)
            except Exception:
                pass
            self.handle = None
        self.lt = None
        self.workspace = None
        self.gated_mid = None
        self.gated_hi1 = None
        self.gated_hi2 = None
        self.down_mid = None
        self.down_hi2 = None


class DSparkSwigluRuntime:
    """Instance-scoped SM103 Blackwell DSpark SwiGLU FFN runtime (zero module globals)."""

    def __init__(self) -> None:
        self._states: dict[torch.device, _DeviceState] = {}
        self._disabled: set[torch.device] = set()

    def _get_state(self, device: torch.device) -> _DeviceState | None:
        if (
            device.type != "cuda"
            or device in self._disabled
            or os.environ.get("RSINFER_DISABLE_SM103_DSPARK_SWIGLU", "0") == "1"
        ):
            return None
        st = self._states.get(device)
        if st is not None:
            return st
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            major, _ = torch.cuda.get_device_capability(device)
            if major < 10:
                self._disabled.add(device)
                return None
            st = _DeviceState(device, max_m=2048)
            self._states[device] = st
            return st
        except Exception:
            self._disabled.add(device)
            return None

    def warmup(self, device: torch.device) -> bool:
        """Initialize plans and compile QuACK gated CuTe kernels outside CUDA Graph capture."""
        st = self._get_state(device)
        if st is None:
            return False
        if _quack_v2_ok or st.v1_ready:
            try:
                with torch.inference_mode(False), torch.cuda.device(device):
                    w_gu = torch.zeros((4096, 8192), dtype=torch.bfloat16, device=device)
                    w_dn = torch.zeros((8192, 2048), dtype=torch.bfloat16, device=device)
                    x = torch.zeros((2048, 8192), dtype=torch.bfloat16, device=device)
                    out = torch.empty((2048, 8192), dtype=torch.bfloat16, device=device)
                    for m in (512, 1024, 2048):
                        self.run(x[:m], w_gu, w_dn, out=out[:m])
                    torch.cuda.synchronize(device)
            except Exception:
                st.v1_ready = False
        return True

    def run(
        self,
        x: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or w_gate_up.dtype != torch.bfloat16
            or w_down.dtype != torch.bfloat16
            or x.ndim != 2
            or w_gate_up.shape != (4096, 8192)
            or w_down.shape != (8192, 2048)
            or x.shape[1] != 8192
            or not x.is_contiguous()
            or not w_gate_up.is_contiguous()
            or not w_down.is_contiguous()
        ):
            return None
        m = int(x.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, 8192), dtype=x.dtype, device=x.device)
        if out is not None and (
            out.dtype != torch.bfloat16
            or out.shape != (m, 8192)
            or not out.is_contiguous()
            or out.device != x.device
        ):
            return None

        st = self._get_state(x.device)
        if st is None or st.reducer is None:
            return None

        capturing = torch.cuda.is_current_stream_capturing()
        if m > st.max_m and capturing:
            return None

        # Regime 1: Small batch (M <= 64): Split-K=2 cuBLASLt + NVRTC PDL split_swiglu (1.39x at M=8!)
        if m <= 64:
            if (m, 4096) not in st.plans or (m, 8192) not in st.plans:
                if capturing:
                    return None
                st._ensure_small_plans(m)
            out_t = out if out is not None else torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
            act = st.act_buffer(m)
            gu = st.gu[: 2 * m]
            stream = int(torch.cuda.current_stream(x.device).cuda_stream)
            st.plans[m, 4096].run(x, w_gate_up, gu, stream)
            st.reducer.run(gu, act, m, stream)
            st.plans[m, 8192].run(act, w_down, out_t, stream)
            return out_t

        # Regime 2: Mid-small (64 < M <= 256): fall back to ErgoLtRuntime + CUDA silu_and_mul
        if m <= 256:
            return None

        # Regime 3: Large batch (M > 256): fused QuACK gated SwiGLU (v2 gemm_gated_tuned or v1 _compile_gemm_act)
        if _quack_v2_ok and _quack_gemm_gated_tuned is not None and _quack_gemm_tuned is not None and st.gated_mid is not None:
            if 640 < m <= 1280 and (m, 8192) not in st.plans:
                if capturing:
                    return None
                st._ensure_mid_down_plan(m)
            out_t = out if out is not None else torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
            act = st.act_buffer(m, large=m > 1280)
            stream = int(torch.cuda.current_stream(x.device).cuda_stream)
            if m <= 640:
                _quack_gemm_gated_tuned.fn(x, w_gate_up.T, None, act, config=st.gated_mid, concat_layout=("B",))
                _quack_gemm_tuned.fn(act, w_down.T, out_t, config=st.down_mid)
            elif m <= 1280:
                _quack_gemm_gated_tuned.fn(x, w_gate_up.T, None, act, config=st.gated_hi1, concat_layout=("B",))
                st.plans[m, 8192].run(act, w_down, out_t, stream)
            else:
                _quack_gemm_gated_tuned.fn(x, w_gate_up.T, None, act, config=st.gated_hi2, concat_layout=("B",))
                _quack_gemm_tuned.fn(act, w_down.T, out_t, config=st.down_hi2)
            return out_t

        if st.v1_ready and _quack_v1_mods is not None and _quack_v1_down is not None and (m & 15) == 0:
            if m <= 640:
                tile_n, cluster_n, swizzle, dynamic = 128, 2, 4, True
            elif m <= 1280:
                tile_n, cluster_n, swizzle, dynamic = 256, 1, 1, False
            else:
                tile_n, cluster_n, swizzle, dynamic = 448, 1, 1, True
            if capturing and (tile_n, cluster_n, dynamic) not in st.v1_kernels:
                return None
            if 640 < m <= 1280 and (m, 8192) not in st.plans:
                if capturing:
                    return None
                st._ensure_mid_down_plan(m)
            kernel = st.get_v1_gated_kernel(tile_n, cluster_n, dynamic)
            if kernel is None:
                return None
            out_t = out if out is not None else torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
            act = st.act_buffer(m)
            GemmGatedMixin = _quack_v1_mods[1]
            make_scheduler_args = _quack_v1_mods[4]
            make_varlen_args = _quack_v1_mods[5]
            epilogue = GemmGatedMixin.EpilogueArguments(
                act[None].permute(1, 2, 0), None, rounding_mode=None, sr_seed=None
            )
            max_clusters = st.v1_clusters.get(2 * cluster_n, 74)
            kernel(
                x.as_strided((m, 8192, 1), (8192, 1, m * 8192)),
                w_gate_up.as_strided((4096, 8192, 1), (8192, 1, 4096 * 8192)),
                None,
                None,
                epilogue,
                make_scheduler_args(max_clusters, swizzle, None),
                make_varlen_args(None, None, None),
                None,
                None,
            )
            if 640 < m <= 1280:
                stream = int(torch.cuda.current_stream(x.device).cuda_stream)
                st.plans[m, 8192].run(act, w_down, out_t, stream)
            else:
                tm, tn, cm, cn, dyn = (128, 224, 1, 1, True) if m <= 640 else (256, 160, 2, 1, False)
                _quack_v1_down(
                    act[None],
                    w_down[None],
                    out_t[None],
                    None,
                    None,
                    tm,
                    tn,
                    cm,
                    cn,
                    persistent=True,
                    is_dynamic_persistent=dyn,
                    max_swizzle_size=4,
                )
            return out_t

        return None

    def close(self) -> None:
        for st in self._states.values():
            st.close()
        self._states.clear()
        self._disabled.clear()
