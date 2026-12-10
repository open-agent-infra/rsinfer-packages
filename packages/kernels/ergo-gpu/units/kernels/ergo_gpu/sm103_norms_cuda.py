"""Instance-scoped SM100/SM103 warp-coalesced CUDA residual-norm & NVLS multicast runtime.

Compiles ``csrc/ergo_norms.cu`` once (cached by source hash, rank-0 build + barrier in TP>1):
- ``ErgoNormsCudaRuntime``: single-GPU warp-coalesced single-pass ``H=8192`` residual sandwich +
  pre-norm + MXFP8 quant kernels (1.5x-5.5x faster, zero register spills).
- ``ErgoNvlsRuntime``: isolated-GPU (``CUDA_VISIBLE_DEVICES=<rank>`` compatible) CUDA Driver API
  NVLS hardware multicast allocator + Twoshot Fused Sequence-Sharded ``AR + Residual-Norm + MXFP8``
  and standalone Twoshot NVLS AllReduce (works up to ``T=16384``, CUDA-Graph safe, zero globals).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


class ErgoNormsCudaRuntime:
    """Instance-scoped builder & launcher for warp-coalesced ``H=8192`` CUDA residual-norm kernels."""

    def __init__(self) -> None:
        self.mod: Any = None
        self._tried: bool = False
        self._route_logits: dict[torch.device, torch.Tensor] = {}

    def route_logits_scratch(self, device: torch.device, t: int, e: int = 256) -> torch.Tensor:
        buf = self._route_logits.get(device)
        if buf is None or buf.shape[0] < t or buf.shape[1] != e:
            cap = max(t, 4096)
            with torch.inference_mode(False):
                buf = torch.empty((cap, e), dtype=torch.float32, device=device)
            self._route_logits[device] = buf
        return buf[:t]

    def _build_cached(self) -> Any:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if not CUDA_HOME:
            return None
        major, minor = torch.cuda.get_device_capability()
        arch_str = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"

        src = Path(__file__).resolve().parent / "csrc" / "ergo_norms.cu"
        if not src.is_file():
            return None
        digest = hashlib.sha256(src.read_bytes())
        digest.update(repr((torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi(), arch_str)).encode())
        key = digest.hexdigest()[:16]
        mod_name = "ergo_sm103_norms_" + key
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
        cache_root = Path(os.environ.get("ERGO_NORMS_CACHE_DIR", Path.home() / ".cache" / "rsinfer_ergo_norms"))
        cache = cache_root / key
        cache.mkdir(parents=True, exist_ok=True)
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_str
        try:
            return load(
                name=mod_name,
                sources=[str(src)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3"],
                extra_ldflags=["-lcuda", "-lcublas"],
                build_directory=str(cache),
                verbose=False,
            )
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch

    def init(self, group: Any, device: torch.device) -> bool:
        if self.mod is not None:
            return True
        if os.environ.get("RSINFER_DISABLE_ERGO_CUDA_NORMS", "0") == "1":
            self._tried = True
            return False
        if device.type != "cuda" or not torch.cuda.is_available():
            self._tried = True
            return False
        self._tried = True
        dg = getattr(group, "device_group", None) if group is not None else None
        tp_size = int(getattr(group, "size", 1)) if group is not None else 1
        tp_rank = int(getattr(group, "rank", 0)) if group is not None else 0
        if tp_size > 1 and dg is not None:
            ok = torch.zeros(1, device=device, dtype=torch.int32)
            if tp_rank == 0:
                try:
                    self.mod = self._build_cached()
                    if self.mod is not None:
                        ok.fill_(1)
                except Exception:
                    self.mod = None
            dist.all_reduce(ok, op=dist.ReduceOp.SUM, group=dg)
            if tp_rank != 0 and int(ok.item()) > 0:
                try:
                    self.mod = self._build_cached()
                except Exception:
                    self.mod = None
            dist.barrier(group=dg)
        else:
            try:
                self.mod = self._build_cached()
            except Exception:
                self.mod = None
        return self.mod is not None

    def get(self, device: torch.device) -> Any:
        if self.mod is not None:
            return self.mod
        if self._tried or os.environ.get("RSINFER_DISABLE_ERGO_CUDA_NORMS", "0") == "1":
            return None
        # Only lazy-build outside CUDA graph capture when single-process/uninitialized
        if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
            return None
        self.init(None, device)
        return self.mod


class ErgoNvlsRuntime:
    """Instance-scoped CUDA Driver NVLS Multicast runtime for Twoshot Fused AR+Norm and fast AR."""

    def __init__(self) -> None:
        self.ready: bool = False
        self.mod: Any = None
        self.rank: int = 0
        self.world: int = 1
        self.hidden: int = 8192
        self.max_tokens: int = 16384
        self.device: torch.device | None = None

        self._handles: list[tuple[int, int, int, int, int]] = []
        self.uc_br: int = 0
        self.mc_br: int = 0
        self.uc_ox: int = 0
        self.mc_ox: int = 0
        self.uc_aux: int = 0
        self.mc_aux: int = 0
        self.uc_fl: int = 0
        self.mc_fl: int = 0
        self.uc_ag: int = 0
        self.mc_ag: int = 0
        self.max_ag_m: int = 4608

        self.br_uc: torch.Tensor | None = None
        self.ox_uc: torch.Tensor | None = None
        self.ox_fp8_uc: torch.Tensor | None = None
        self.ox_sc_uc: torch.Tensor | None = None
        self.ox_dequant_buf: torch.Tensor | None = None
        self.mc_ox_sc: int = 0
        self.aux_uc: torch.Tensor | None = None
        self.aux_fp8_uc: torch.Tensor | None = None
        self.aux_sc_uc: torch.Tensor | None = None
        self.mc_aux_sc: int = 0
        self.aux_p2p_buf: torch.Tensor | None = None
        self.aux_p2p_hdl: Any = None
        self.aux_p2p_ptrs_dev: torch.Tensor | None = None
        self.aux_p2p_ptrs_ptr: int = 0
        self.br_fp8_p2p_buf: torch.Tensor | None = None
        self.br_fp8_p2p_hdl: Any = None
        self.br_fp8_p2p_ptrs_dev: torch.Tensor | None = None
        self.br_fp8_p2p_ptrs_ptr: int = 0
        self.br_sfd_p2p_buf: torch.Tensor | None = None
        self.br_sfd_p2p_hdl: Any = None
        self.br_sfd_p2p_ptrs_dev: torch.Tensor | None = None
        self.br_sfd_p2p_ptrs_ptr: int = 0
        self.gen: torch.Tensor | None = None
        self.x_loc_buf: torch.Tensor | None = None
        self.sh_xq_dp_buf: torch.Tensor | None = None
        self.sh_sx_dp_buf: torch.Tensor | None = None
        self.sh_up_dp_buf: torch.Tensor | None = None
        self.sh_out_dp_buf: torch.Tensor | None = None
        self._ag_vals_buf: torch.Tensor | None = None
        self._ag_gidx_buf: torch.Tensor | None = None
        self._ag_out_cache: dict[int, torch.Tensor] = {}

    def _alloc_buf(self, mod: Any, rank: int, world: int, nbytes: int, sock_path: str) -> tuple[int, int, int, int, int]:
        uc, mc, ab, ph, mh = mod.create_nvls_buf(rank, world, nbytes, sock_path)
        res = (int(uc), int(mc), int(ab), int(ph), int(mh))
        if res[0] != 0 and res[1] != 0:
            self._handles.append(res)
        return res

    def init(
        self,
        norms_rt: ErgoNormsCudaRuntime,
        group: Any,
        device: torch.device,
        *,
        hidden: int = 8192,
        max_tokens: int = 16384,
    ) -> bool:
        if self.ready:
            return True
        if os.environ.get("RSINFER_DISABLE_NVLS_FUSED", "0") == "1":
            return False
        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(device)
        if major < 9 or hidden != 8192:
            return False
        if group is None or int(getattr(group, "size", 1)) <= 1 or getattr(group, "device_group", None) is None:
            return False
        if not norms_rt.init(group, device):
            return False
        mod = norms_rt.get(device)
        if mod is None or not hasattr(mod, "create_nvls_buf"):
            return False

        dg = group.device_group
        rank = int(group.rank)
        world = int(group.size)
        sock_dir = ""
        if rank == 0:
            sock_dir = tempfile.mkdtemp(prefix="rsnvls_")
            if len(os.path.join(sock_dir, "aux.sock")) >= 100:
                shutil.rmtree(sock_dir, ignore_errors=True)
                sock_dir = tempfile.mkdtemp(prefix="rsnvls_", dir="/tmp")
        sock_dir_box: list[Any] = [sock_dir if rank == 0 else ""]
        dist.broadcast_object_list(sock_dir_box, src=0, group=dg)
        sock_dir = str(sock_dir_box[0])
        data_bytes = int(max_tokens) * int(hidden) * 2

        try:
            with torch.inference_mode(False):
                br = self._alloc_buf(mod, rank, world, data_bytes, os.path.join(sock_dir, "br.sock"))
                dist.barrier(group=dg)
                ox = self._alloc_buf(mod, rank, world, data_bytes, os.path.join(sock_dir, "ox.sock"))
                dist.barrier(group=dg)
                aux = self._alloc_buf(mod, rank, world, data_bytes, os.path.join(sock_dir, "aux.sock"))
                dist.barrier(group=dg)
                fl = self._alloc_buf(mod, rank, world, 4096, os.path.join(sock_dir, "fl.sock"))
                dist.barrier(group=dg)
                ag = self._alloc_buf(mod, rank, world, 2 * world * self.max_ag_m * 8, os.path.join(sock_dir, "ag.sock"))
                dist.barrier(group=dg)
                if rank == 0:
                    shutil.rmtree(sock_dir, ignore_errors=True)
                    sock_dir = ""

                ok_local = int(br[0] != 0 and ox[0] != 0 and aux[0] != 0 and fl[0] != 0 and ag[0] != 0)
                ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=dg)
                if int(ok_t.item()) == 0:
                    self.close()
                    return False

                br_uc = mod.wrap_ptr_bf16(br[0], max_tokens, hidden)
                ox_uc = mod.wrap_ptr_bf16(ox[0], max_tokens, hidden)
                fp8_bytes = int(max_tokens) * int(hidden)
                ox_fp8_uc = mod.wrap_ptr_fp8(ox[0], max_tokens, hidden) if hasattr(mod, "wrap_ptr_fp8") else None
                ox_sc_uc = mod.wrap_ptr_f32(ox[0] + fp8_bytes, max_tokens) if hasattr(mod, "wrap_ptr_f32") else None
                aux_uc = mod.wrap_ptr_bf16(aux[0], max_tokens, hidden)
                aux_fp8_uc = mod.wrap_ptr_fp8(aux[0], max_tokens, hidden) if hasattr(mod, "wrap_ptr_fp8") else None
                aux_sc_uc = mod.wrap_ptr_f32(aux[0] + fp8_bytes, max_tokens) if hasattr(mod, "wrap_ptr_f32") else None
                fl_view = mod.wrap_ptr_bf16(fl[0], 1, 2048)
                fl_view.zero_()
                gen = torch.zeros(8, dtype=torch.int32, device=device)
                dist.barrier(group=dg)
                torch.cuda.synchronize(device)

                # Smoke-test hardware NVLS Twoshot AllReduce once before activating
                br_uc[:1].fill_(1.0)
                mod.launch_twoshot_nvls_ar(fl[0], fl[1], gen, world, br[1], hidden, rank)
                torch.cuda.synchronize(device)
                val0 = float(br_uc[0, 0].float().item())
                if abs(val0 - float(world)) > 1e-2:
                    self.close()
                    return False
                dist.barrier(group=dg)
        except Exception:
            self.close()
            return False
        finally:
            if rank == 0 and sock_dir:
                shutil.rmtree(sock_dir, ignore_errors=True)

        self.mod = mod
        self.rank = rank
        self.world = world
        self.hidden = int(hidden)
        self.max_tokens = int(max_tokens)
        self.device = device
        self.uc_br, self.mc_br = br[0], br[1]
        self.uc_ox, self.mc_ox = ox[0], ox[1]
        self.mc_ox_sc = ox[1] + int(max_tokens) * int(hidden)
        self.uc_aux, self.mc_aux = aux[0], aux[1]
        self.mc_aux_sc = aux[1] + int(max_tokens) * int(hidden)
        self.uc_fl, self.mc_fl = fl[0], fl[1]
        self.uc_ag, self.mc_ag = ag[0], ag[1]
        self.br_uc = br_uc
        self.ox_uc = ox_uc
        self.ox_fp8_uc = ox_fp8_uc
        self.ox_sc_uc = ox_sc_uc
        self.aux_uc = aux_uc
        self.aux_fp8_uc = aux_fp8_uc
        self.aux_sc_uc = aux_sc_uc
        self.gen = gen
        max_t_loc = (int(max_tokens) + world - 1) // world
        aux_p2p_buf: torch.Tensor | None = None
        aux_p2p_hdl: Any = None
        aux_p2p_ptrs_dev: torch.Tensor | None = None
        aux_p2p_ptrs_ptr: int = 0
        if world == 8 and int(hidden) == 8192 and os.environ.get("RSINFER_DISABLE_AUX_P2P", "0") != "1":
            try:
                import torch.distributed._symmetric_memory as symm_mem

                with torch.inference_mode(False):
                    cand_buf = symm_mem.empty((int(max_tokens), 5120), dtype=torch.bfloat16, device=device)
                    cand_hdl = symm_mem.rendezvous(cand_buf, group=dg)
                    cand_ptrs = [int(p) for p in getattr(cand_hdl, "buffer_ptrs", ())]
                    ok_p2p = int(len(cand_ptrs) == 8 and all(p != 0 for p in cand_ptrs))
                    ok_p2p_t = torch.tensor([ok_p2p], dtype=torch.int32, device=device)
                    dist.all_reduce(ok_p2p_t, op=dist.ReduceOp.MIN, group=dg)
                    if int(ok_p2p_t.item()) == 1:
                        cand_buf.zero_()
                        aux_p2p_buf = cand_buf
                        aux_p2p_hdl = cand_hdl
                        aux_p2p_ptrs_dev = torch.tensor(cand_ptrs, dtype=torch.int64, device=device)
                        aux_p2p_ptrs_ptr = int(aux_p2p_ptrs_dev.data_ptr())
                        dist.barrier(group=dg)
            except Exception:
                aux_p2p_buf = aux_p2p_hdl = aux_p2p_ptrs_dev = None
                aux_p2p_ptrs_ptr = 0
        self.aux_p2p_buf = aux_p2p_buf
        self.aux_p2p_hdl = aux_p2p_hdl
        self.aux_p2p_ptrs_dev = aux_p2p_ptrs_dev
        self.aux_p2p_ptrs_ptr = aux_p2p_ptrs_ptr

        br_fp8_buf: torch.Tensor | None = None
        br_fp8_hdl: Any = None
        br_fp8_ptrs_dev: torch.Tensor | None = None
        br_fp8_ptrs_ptr: int = 0
        br_sfd_buf: torch.Tensor | None = None
        br_sfd_hdl: Any = None
        br_sfd_ptrs_dev: torch.Tensor | None = None
        br_sfd_ptrs_ptr: int = 0
        if (
            world == 8
            and int(hidden) == 8192
            and hasattr(mod, "launch_dp_p2p_mxfp8_rn1_mega")
            and os.environ.get("RSINFER_DISABLE_MXFP8_WO_P2P", "0") != "1"
        ):
            try:
                import torch.distributed._symmetric_memory as symm_mem

                sfd_bytes = int(max_tokens) * 512
                with torch.inference_mode(False):
                    c_fp8 = symm_mem.empty((int(max_tokens), 8192), dtype=torch.uint8, device=device)
                    h_fp8 = symm_mem.rendezvous(c_fp8, group=dg)
                    p_fp8 = [int(p) for p in getattr(h_fp8, "buffer_ptrs", ())]
                    c_sfd = symm_mem.empty((sfd_bytes,), dtype=torch.uint8, device=device)
                    h_sfd = symm_mem.rendezvous(c_sfd, group=dg)
                    p_sfd = [int(p) for p in getattr(h_sfd, "buffer_ptrs", ())]
                    ok_m = int(
                        len(p_fp8) == 8
                        and all(p != 0 for p in p_fp8)
                        and len(p_sfd) == 8
                        and all(p != 0 for p in p_sfd)
                    )
                    ok_m_t = torch.tensor([ok_m], dtype=torch.int32, device=device)
                    dist.all_reduce(ok_m_t, op=dist.ReduceOp.MIN, group=dg)
                    if int(ok_m_t.item()) == 1:
                        c_fp8.zero_()
                        c_sfd.zero_()
                        br_fp8_buf, br_fp8_hdl = c_fp8, h_fp8
                        br_fp8_ptrs_dev = torch.tensor(p_fp8, dtype=torch.int64, device=device)
                        br_fp8_ptrs_ptr = int(br_fp8_ptrs_dev.data_ptr())
                        br_sfd_buf, br_sfd_hdl = c_sfd, h_sfd
                        br_sfd_ptrs_dev = torch.tensor(p_sfd, dtype=torch.int64, device=device)
                        br_sfd_ptrs_ptr = int(br_sfd_ptrs_dev.data_ptr())
                        dist.barrier(group=dg)
            except Exception:
                br_fp8_buf = br_fp8_hdl = br_fp8_ptrs_dev = None
                br_sfd_buf = br_sfd_hdl = br_sfd_ptrs_dev = None
                br_fp8_ptrs_ptr = br_sfd_ptrs_ptr = 0
        self.br_fp8_p2p_buf = br_fp8_buf
        self.br_fp8_p2p_hdl = br_fp8_hdl
        self.br_fp8_p2p_ptrs_dev = br_fp8_ptrs_dev
        self.br_fp8_p2p_ptrs_ptr = br_fp8_ptrs_ptr
        self.br_sfd_p2p_buf = br_sfd_buf
        self.br_sfd_p2p_hdl = br_sfd_hdl
        self.br_sfd_p2p_ptrs_dev = br_sfd_ptrs_dev
        self.br_sfd_p2p_ptrs_ptr = br_sfd_ptrs_ptr
        with torch.inference_mode(False):
            self.x_loc_buf = torch.zeros((max_t_loc, int(hidden)), dtype=torch.bfloat16, device=device)
            self.sh_xq_dp_buf = torch.zeros((max_t_loc, int(hidden)), dtype=torch.float8_e4m3fn, device=device)
            self.sh_sx_dp_buf = torch.ones((max_t_loc,), dtype=torch.float32, device=device)
            self.sh_out_dp_buf = torch.empty((max_t_loc, int(hidden)), dtype=torch.bfloat16, device=device)
            self._ag_vals_buf = torch.empty((self.max_ag_m,), dtype=torch.float32, device=device)
            self._ag_gidx_buf = torch.empty((self.max_ag_m,), dtype=torch.int32, device=device)
        self.ready = True
        return True

    def dp_shared_scratch(self, valid_n: int, up_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.sh_out_dp_buf is not None and self.device is not None
        max_t_loc = int(self.sh_out_dp_buf.shape[0])
        if self.sh_up_dp_buf is None or self.sh_up_dp_buf.shape[1] != up_dim:
            with torch.inference_mode(False):
                self.sh_up_dp_buf = torch.empty((max_t_loc, up_dim), dtype=torch.bfloat16, device=self.device)
        return self.sh_up_dp_buf[:valid_n], self.sh_out_dp_buf[:valid_n]

    def dp_shared_mxfp8_views(self, x_loc: torch.Tensor, sh_out_buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad tiny DP shared batches (``valid_n < 16``) to 16 rows on static buffers so SM103 TMA MXFP8 runs at 51us."""
        valid_n = int(x_loc.shape[0])
        if (
            0 < valid_n < 16
            and self.x_loc_buf is not None
            and self.sh_out_dp_buf is not None
            and x_loc.data_ptr() == self.x_loc_buf.data_ptr()
            and sh_out_buf.data_ptr() == self.sh_out_dp_buf.data_ptr()
            and int(self.x_loc_buf.shape[0]) >= 16
            and int(self.sh_out_dp_buf.shape[0]) >= 16
        ):
            return self.x_loc_buf[:16], self.sh_out_dp_buf[:16]
        return x_loc, sh_out_buf

    def dp_shared_fp8_views(
        self, x_loc: torch.Tensor, sh_out_buf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return pre-quantized ``(sh_xq, sh_sx, sh_out)`` from ``rn1_mega`` when available (eliminates 62x quant launches)."""
        valid_n = int(x_loc.shape[0])
        if (
            os.environ.get("RSINFER_ERGO_FUSE_SH_QUANT", "1") == "1"
            and self.sh_xq_dp_buf is not None
            and self.sh_sx_dp_buf is not None
            and self.x_loc_buf is not None
            and self.sh_out_dp_buf is not None
            and x_loc.data_ptr() == self.x_loc_buf.data_ptr()
            and 0 < valid_n <= int(self.sh_xq_dp_buf.shape[0])
        ):
            if (
                valid_n < 16
                and sh_out_buf.data_ptr() == self.sh_out_dp_buf.data_ptr()
                and int(self.sh_xq_dp_buf.shape[0]) >= 16
                and int(self.sh_out_dp_buf.shape[0]) >= 16
            ):
                return self.sh_xq_dp_buf[:16], self.sh_sx_dp_buf[:16], self.sh_out_dp_buf[:16]
            return self.sh_xq_dp_buf[:valid_n], self.sh_sx_dp_buf[:valid_n], sh_out_buf
        sh_x, sh_y = self.dp_shared_mxfp8_views(x_loc, sh_out_buf)
        return sh_x, None, sh_y

    def dp_rn1_mega(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        mxq: torch.Tensor,
        mxsf: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> torch.Tensor:
        """1-barrier Reduce-Scatter + rn1 + MXFP8 + fused Shared FP8 quant -> local ``x_loc_buf[:valid_n]``."""
        assert self.gen is not None and self.x_loc_buf is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        fuse_sh = os.environ.get("RSINFER_ERGO_FUSE_SH_QUANT", "1") == "1" and self.sh_xq_dp_buf is not None and self.sh_sx_dp_buf is not None
        self.mod.launch_dp_nvls_rn1_mega(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_shard,
            self.mc_br,
            post_w,
            alpha,
            beta,
            next_w,
            self.x_loc_buf,
            mxq,
            mxsf,
            tok0,
            valid_n,
            float(eps),
            self.sh_xq_dp_buf if fuse_sh else None,
            self.sh_sx_dp_buf if fuse_sh else None,
        )
        return self.x_loc_buf[:valid_n]

    def can_dp_mxfp8_wo(self, t_total: int) -> bool:
        return (
            self.ready
            and self.br_fp8_p2p_buf is not None
            and self.br_sfd_p2p_buf is not None
            and self.br_fp8_p2p_ptrs_ptr != 0
            and self.br_sfd_p2p_ptrs_ptr != 0
            and 0 < t_total <= self.max_tokens
        )

    def br_mxfp8_views(self, t_total: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.br_fp8_p2p_buf is not None and self.br_sfd_p2p_buf is not None
        return self.br_fp8_p2p_buf[:t_total], self.br_sfd_p2p_buf[: t_total * 512]

    def dp_p2p_mxfp8_rn1_mega(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        mxq: torch.Tensor,
        mxsf: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> torch.Tensor:
        """2x-compressed P2P MXFP8 Reduce-Scatter + rn1 + MXFP8 + fused Shared FP8 quant -> local ``x_loc_buf[:valid_n]``."""
        assert self.gen is not None and self.x_loc_buf is not None
        assert self.br_fp8_p2p_ptrs_ptr != 0 and self.br_sfd_p2p_ptrs_ptr != 0
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        fuse_sh = os.environ.get("RSINFER_ERGO_FUSE_SH_QUANT", "1") == "1" and self.sh_xq_dp_buf is not None and self.sh_sx_dp_buf is not None
        self.mod.launch_dp_p2p_mxfp8_rn1_mega(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            self.rank,
            self.br_fp8_p2p_ptrs_ptr,
            self.br_sfd_p2p_ptrs_ptr,
            res_shard,
            post_w,
            alpha,
            beta,
            next_w,
            self.x_loc_buf,
            mxq,
            mxsf,
            tok0,
            valid_n,
            float(eps),
            self.sh_xq_dp_buf if fuse_sh else None,
            self.sh_sx_dp_buf if fuse_sh else None,
        )
        return self.x_loc_buf[:valid_n]

    def dp_rn2(
        self,
        res_shard: torch.Tensor,
        rt_local: torch.Tensor,
        sh_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        t_total: int,
        eps: float,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        """1-barrier local ``rt_local + sh_local`` rn2 + hardware NVLS All-Gather ``out_x_mc`` (+ optional ``aux_mc``)."""
        assert self.gen is not None and self.ox_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        use_p2p = aux_slot >= 0 and self.aux_p2p_ptrs_ptr != 0
        self.mod.launch_dp_nvls_rn2(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_shard,
            rt_local,
            sh_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            self.mc_aux,
            bool(write_aux or use_p2p),
            tok0,
            valid_n,
            float(eps),
            self.aux_p2p_ptrs_ptr if use_p2p else 0,
            int(aux_slot) if use_p2p else -1,
        )
        return self.ox_uc[:t_total]

    def can_dp_rn2_fp8(self) -> bool:
        return bool(
            self.ready
            and self.ox_fp8_uc is not None
            and self.ox_sc_uc is not None
            and self.mod is not None
            and hasattr(self.mod, "launch_dp_nvls_rn2_fp8")
        )

    def dp_rn2_fp8(
        self,
        res_shard: torch.Tensor,
        rt_local: torch.Tensor,
        sh_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        t_total: int,
        eps: float,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """1-barrier local ``rt_local + sh_local`` rn2 + 2x-compressed FP8 NVLS All-Gather ``(x_fp8, x_scale)``."""
        assert self.gen is not None and self.ox_fp8_uc is not None and self.ox_sc_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        use_p2p = aux_slot >= 0 and self.aux_p2p_ptrs_ptr != 0
        self.mod.launch_dp_nvls_rn2_fp8(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_shard,
            rt_local,
            sh_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            self.mc_ox_sc,
            self.mc_aux,
            bool(write_aux or use_p2p),
            tok0,
            valid_n,
            float(eps),
            self.aux_p2p_ptrs_ptr if use_p2p else 0,
            int(aux_slot) if use_p2p else -1,
        )
        return self.ox_fp8_uc[:t_total], self.ox_sc_uc[:t_total]

    def can_aux_p2p(self) -> bool:
        return bool(self.ready and self.aux_p2p_buf is not None and self.aux_p2p_ptrs_ptr != 0)

    def aux_p2p_view(self, t_total: int) -> torch.Tensor:
        assert self.aux_p2p_buf is not None
        return self.aux_p2p_buf[:t_total]

    def can_combine_dp_rn2(self) -> bool:
        return bool(
            self.ready
            and self.mod is not None
            and hasattr(self.mod, "launch_megamoe_combine_dp_rn2")
            and hasattr(self.mod, "launch_megamoe_combine_dp_rn2_fp8")
        )

    def combine_dp_rn2(
        self,
        combine_ptrs: tuple[int, int, int, int, int, int, int],
        max_t_loc: int,
        use_fp8_combine: bool,
        res_shard: torch.Tensor,
        sh_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        t_total: int,
        eps: float,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        """Fused MegaMoE top-8 combine + local ``sh_local`` rn2 + NVLS All-Gather ``out_x`` (+ optional ``aux``)."""
        assert self.gen is not None and self.ox_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        cr_p, ep_p, ti_p, tw_p, sq_p, ct_p, cs_p = combine_ptrs
        use_p2p = aux_slot >= 0 and self.aux_p2p_ptrs_ptr != 0
        self.mod.launch_megamoe_combine_dp_rn2(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            cr_p,
            ep_p,
            ti_p,
            tw_p,
            sq_p,
            ct_p,
            cs_p,
            int(max_t_loc),
            bool(use_fp8_combine),
            res_shard,
            sh_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            self.mc_aux,
            bool(write_aux or use_p2p),
            tok0,
            valid_n,
            float(eps),
            self.aux_p2p_ptrs_ptr if use_p2p else 0,
            int(aux_slot) if use_p2p else -1,
        )
        return self.ox_uc[:t_total]

    def combine_dp_rn2_fp8(
        self,
        combine_ptrs: tuple[int, int, int, int, int, int, int],
        max_t_loc: int,
        use_fp8_combine: bool,
        res_shard: torch.Tensor,
        sh_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        t_total: int,
        eps: float,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused MegaMoE top-8 combine + local ``sh_local`` rn2 + 2x-compressed FP8 NVLS All-Gather."""
        assert self.gen is not None and self.ox_fp8_uc is not None and self.ox_sc_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        cr_p, ep_p, ti_p, tw_p, sq_p, ct_p, cs_p = combine_ptrs
        use_p2p = aux_slot >= 0 and self.aux_p2p_ptrs_ptr != 0
        self.mod.launch_megamoe_combine_dp_rn2_fp8(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            cr_p,
            ep_p,
            ti_p,
            tw_p,
            sq_p,
            ct_p,
            cs_p,
            int(max_t_loc),
            bool(use_fp8_combine),
            res_shard,
            sh_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            self.mc_ox_sc,
            self.mc_aux,
            bool(write_aux or use_p2p),
            tok0,
            valid_n,
            float(eps),
            self.aux_p2p_ptrs_ptr if use_p2p else 0,
            int(aux_slot) if use_p2p else -1,
        )
        return self.ox_fp8_uc[:t_total], self.ox_sc_uc[:t_total]

    def dequant_fp8_rowwise(self, x_fp8: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        """Fast local HBM dequantization ``(x_fp8 [T, 8192], x_sc [T]) -> BF16 [T, 8192]``."""
        assert self.device is not None
        t = int(x_fp8.shape[0])
        if self.ox_dequant_buf is None or int(self.ox_dequant_buf.shape[0]) < t:
            with torch.inference_mode(False):
                self.ox_dequant_buf = torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=self.device)
        out = self.ox_dequant_buf[:t]
        self.mod.launch_dequant_fp8_rowwise_h8192(x_fp8, x_sc, out)
        return out

    def slice_bounds(self, t_total: int) -> tuple[int, int, int]:
        """Return ``(t_loc, tok0, valid_n)`` matching ``ErgoMegaMoERuntime.slice_bounds``."""
        t_loc = (t_total + self.world - 1) // self.world
        tok0 = self.rank * t_loc
        valid_n = max(0, min(t_loc, t_total - tok0))
        return t_loc, tok0, valid_n

    def br_view(self, t_total: int) -> torch.Tensor:
        assert self.br_uc is not None
        return self.br_uc[:t_total]

    def ox_view(self, t_total: int) -> torch.Tensor:
        assert self.ox_uc is not None
        return self.ox_uc[:t_total]

    def aux_slice(self, t_total: int, c_lo: int, c_hi: int) -> torch.Tensor:
        assert self.aux_uc is not None
        return self.aux_uc[:t_total, c_lo:c_hi].contiguous()

    def all_reduce_br_inplace(self, numel: int) -> None:
        assert self.gen is not None
        self.mod.launch_twoshot_nvls_ar(self.uc_fl, self.mc_fl, self.gen, self.world, self.mc_br, numel, self.rank)

    def rn1_mega(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        mxq: torch.Tensor,
        mxsf: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> torch.Tensor:
        assert self.gen is not None and self.ox_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        self.mod.launch_twoshot_nvls_rn1_mega(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_shard,
            self.mc_br,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            mxq,
            mxsf,
            tok0,
            valid_n,
            float(eps),
        )
        return self.ox_uc[:t_total]

    def rn1_plain(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        t_total: int,
        eps: float,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        assert self.gen is not None and self.ox_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        use_p2p = aux_slot >= 0 and self.aux_p2p_ptrs_ptr != 0
        self.mod.launch_twoshot_nvls_rn1_plain(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_shard,
            self.mc_br,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            self.mc_aux,
            bool(write_aux or use_p2p),
            tok0,
            valid_n,
            float(eps),
            self.aux_p2p_ptrs_ptr if use_p2p else 0,
            int(aux_slot) if use_p2p else -1,
        )
        return self.ox_uc[:t_total]

    def rn2(
        self,
        res_shard: torch.Tensor,
        rt_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_w: torch.Tensor,
        t_total: int,
        eps: float,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        assert self.gen is not None and self.ox_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        use_p2p = aux_slot >= 0 and self.aux_p2p_ptrs_ptr != 0
        self.mod.launch_twoshot_nvls_rn2(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_shard,
            rt_local,
            self.mc_br,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            self.mc_ox,
            self.mc_aux,
            bool(write_aux or use_p2p),
            tok0,
            valid_n,
            float(eps),
            self.aux_p2p_ptrs_ptr if use_p2p else 0,
            int(aux_slot) if use_p2p else -1,
        )
        return self.ox_uc[:t_total]

    def ar_res_norm(
        self,
        res_in: torch.Tensor,
        norm_w: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-kernel persistent NVLS Twoshot AR (from ``br_uc``) + BF16 residual add + H=8192 RMSNorm."""
        assert self.gen is not None and self.aux_uc is not None and self.ox_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        self.mod.launch_nvls_ar_res_norm_h8192(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_in.contiguous(),
            self.mc_br,
            norm_w,
            self.uc_aux,
            self.mc_ox,
            tok0,
            valid_n,
            float(eps),
        )
        return self.aux_uc[:t_total], self.ox_uc[:t_total]

    def can_ar_res_norm_fp8(self) -> bool:
        return bool(
            self.mod is not None
            and hasattr(self.mod, "launch_nvls_ar_res_norm_fp8_h8192")
            and self.ox_fp8_uc is not None
            and self.ox_sc_uc is not None
            and self.mc_ox_sc != 0
        )

    def ar_res_norm_fp8(
        self,
        res_in: torch.Tensor,
        norm_w: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Persistent NVLS Twoshot AR + local BF16 residual add + H=8192 RMSNorm + 2x-compressed FP8 broadcast."""
        assert self.gen is not None and self.aux_uc is not None
        assert self.ox_fp8_uc is not None and self.ox_sc_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        self.mod.launch_nvls_ar_res_norm_fp8_h8192(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            res_in.contiguous(),
            self.mc_br,
            norm_w,
            self.uc_aux,
            self.mc_ox,
            self.mc_ox_sc,
            tok0,
            valid_n,
            float(eps),
        )
        return self.aux_uc[:t_total], (self.ox_fp8_uc[:t_total], self.ox_sc_uc[:t_total])

    def ar_norm(
        self,
        norm_w: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> torch.Tensor:
        """Single-kernel persistent NVLS Twoshot AR (from ``br_uc``) + H=8192 RMSNorm -> ``aux_uc`` (disjoint from ``ox_uc``)."""
        assert self.gen is not None and self.aux_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        self.mod.launch_nvls_ar_norm_h8192(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            self.mc_br,
            norm_w,
            self.mc_aux,
            tok0,
            valid_n,
            float(eps),
        )
        return self.aux_uc[:t_total]

    def can_ar_norm_fp8(self) -> bool:
        return bool(
            self.mod is not None
            and hasattr(self.mod, "launch_nvls_ar_norm_fp8_h8192")
            and self.aux_fp8_uc is not None
            and self.aux_sc_uc is not None
            and self.mc_aux_sc != 0
        )

    def ar_norm_fp8(
        self,
        norm_w: torch.Tensor,
        t_total: int,
        eps: float,
    ) -> torch.Tensor:
        """Single-kernel NVLS Twoshot AR + H=8192 RMSNorm + 2x-compressed FP8 broadcast -> ``aux_fp8_uc`` (scales in ``aux_sc_uc``)."""
        assert self.gen is not None and self.aux_fp8_uc is not None and self.aux_sc_uc is not None
        _t_loc, tok0, valid_n = self.slice_bounds(t_total)
        self.mod.launch_nvls_ar_norm_fp8_h8192(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            self.mc_br,
            norm_w,
            self.mc_aux,
            self.mc_aux_sc,
            tok0,
            valid_n,
            float(eps),
        )
        return self.aux_fp8_uc[:t_total]

    def aux_sc_view(self, t_total: int) -> torch.Tensor:
        assert self.aux_sc_uc is not None
        return self.aux_sc_uc[:t_total]

    def can_tp_argmax_partial(self) -> bool:
        return bool(self.mod is not None and hasattr(self.mod, "launch_nvls_tp_argmax_partial"))

    def tp_argmax_partial(
        self,
        partial_vals: torch.Tensor,
        partial_idx: torch.Tensor,
        vocab_offset: int,
    ) -> torch.Tensor:
        """Single-CTA PDL fused partial-tile reduction [M, tiles] + hardware NVLS TP Argmax."""
        assert self.gen is not None and self.device is not None
        m = int(partial_vals.shape[0])
        out = torch.empty((m,), dtype=torch.int64, device=self.device)
        self.mod.launch_nvls_tp_argmax_partial(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            self.rank,
            partial_vals if partial_vals.is_contiguous() else partial_vals.contiguous(),
            partial_idx if partial_idx.is_contiguous() else partial_idx.contiguous(),
            int(vocab_offset),
            self.uc_ag,
            self.mc_ag,
            out,
            self.max_ag_m,
        )
        return out

    def tp_argmax(self, local_vals: torch.Tensor, local_gidx: torch.Tensor) -> torch.Tensor:
        """Single-kernel hardware NVLS 8-byte (val, gidx) TP Argmax (replaces NCCL all_gather)."""
        assert self.gen is not None and self.device is not None
        m = int(local_vals.shape[0])
        # Always return a fresh output tensor so callers stacking multiple steps (e.g. DSpark gamma loop) never alias!
        out = torch.empty((m,), dtype=torch.int64, device=self.device)
        self.mod.launch_nvls_tp_argmax(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            self.rank,
            local_vals.float().contiguous(),
            local_gidx.to(torch.int32).contiguous(),
            self.uc_ag,
            self.mc_ag,
            out,
            self.max_ag_m,
        )
        return out

    def tp_argmax_bf16(self, local_logits: torch.Tensor, vocab_offset: int) -> torch.Tensor:
        """2-kernel zero-AllGather TP Argmax directly over ``[M, local_v]`` BF16 logits (~29 us at M=2304)."""
        assert self.gen is not None and self.device is not None
        assert self._ag_vals_buf is not None and self._ag_gidx_buf is not None
        m = int(local_logits.shape[0])
        out = torch.empty((m,), dtype=torch.int64, device=self.device)
        self.mod.launch_nvls_tp_argmax_bf16(
            self.uc_fl,
            self.mc_fl,
            self.gen,
            self.world,
            self.rank,
            local_logits if local_logits.is_contiguous() else local_logits.contiguous(),
            int(vocab_offset),
            self._ag_vals_buf[:m],
            self._ag_gidx_buf[:m],
            self.uc_ag,
            self.mc_ag,
            out,
            self.max_ag_m,
        )
        return out

    def close(self) -> None:
        self.br_uc = self.ox_uc = self.ox_fp8_uc = self.ox_sc_uc = self.ox_dequant_buf = self.aux_uc = self.gen = None
        self.aux_fp8_uc = self.aux_sc_uc = None
        self.aux_p2p_buf = self.aux_p2p_hdl = self.aux_p2p_ptrs_dev = None
        self.aux_p2p_ptrs_ptr = 0
        self.br_fp8_p2p_buf = self.br_fp8_p2p_hdl = self.br_fp8_p2p_ptrs_dev = None
        self.br_fp8_p2p_ptrs_ptr = 0
        self.br_sfd_p2p_buf = self.br_sfd_p2p_hdl = self.br_sfd_p2p_ptrs_dev = None
        self.br_sfd_p2p_ptrs_ptr = 0
        self.x_loc_buf = self.sh_xq_dp_buf = self.sh_sx_dp_buf = self.sh_up_dp_buf = self.sh_out_dp_buf = None
        self._ag_vals_buf = self._ag_gidx_buf = None
        self._ag_out_cache.clear()
        if self.mod is not None and hasattr(self.mod, "destroy_nvls_buf"):
            for h in self._handles:
                try:
                    self.mod.destroy_nvls_buf(*h)
                except Exception:
                    pass
        self._handles.clear()
        self.uc_br = self.mc_br = self.uc_ox = self.mc_ox = self.mc_ox_sc = 0
        self.uc_aux = self.mc_aux = self.mc_aux_sc = self.uc_fl = self.mc_fl = 0
        self.uc_ag = self.mc_ag = 0
        self.ready = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
