"""Amazon Ergo numeric formats and exact math helpers (shared library, not a unit).

Covers:
- MXFP4 (E2M1 nibble-packed uint8 + UE8M0 block-32 uint8 scales) quantize / dequantize.
- Numerically stable variance-preserving ``ErgoResidual`` (alpha, beta) computation in FP32.
- Interleaved adjacent-pair RoPE cos/sin table constructed in CPU FP64.
"""

from __future__ import annotations

import functools
import torch

FP4_MAX = 6.0
MXFP4_BLOCK = 32
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
FP4_POS_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _ue8m0_values() -> list[float]:
    return [float("nan") if b == 255 else float(2.0 ** (b - 127)) for b in range(256)]


@functools.lru_cache(maxsize=None)
def _table(name: str, device: torch.device) -> torch.Tensor:
    vals = _ue8m0_values() if name == "ue8m0" else list(FP4_VALUES)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def dequant_mxfp4(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    block: int = MXFP4_BLOCK,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize MXFP4 ``[..., N, K // 2]`` E2M1 bytes + ``[..., N, K // 32]`` UE8M0 scales."""
    fp4 = _table("fp4", weight_u8.device)
    ue8m0 = _table("ue8m0", weight_u8.device)
    w = weight_u8.to(torch.int32)
    vals = torch.stack((fp4[w & 0xF], fp4[(w >> 4) & 0xF]), dim=-1).flatten(-2)
    scales = ue8m0[scale_u8.to(torch.int32)].repeat_interleave(block, dim=-1)
    out = vals * scales
    return out if dtype == torch.float32 else out.to(dtype)


def quantize_mxfp4(weight: torch.Tensor, *, block: int = MXFP4_BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize float matrix ``[..., N, K]`` (``K % 32 == 0``) to MXFP4 ``(weight_u8, scale_ue8m0_u8)``."""
    x = weight.float()
    if x.shape[-1] % block != 0:
        raise ValueError(f"MXFP4 last dim {x.shape[-1]} must be divisible by {block}")
    blocks = x.unflatten(-1, (-1, block))
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(amax / FP4_MAX)).clamp(-127, 127)
    scale_u8 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    scale_f = torch.pow(2.0, scale_u8.float() - 127.0)
    scaled = (blocks / scale_f.unsqueeze(-1)).clamp(-FP4_MAX, FP4_MAX)
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs()
    levels = torch.tensor(FP4_POS_LEVELS, dtype=torch.float32, device=x.device)
    idx = (mag.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    nibbles = (sign_bit | idx).flatten(-2)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).contiguous()
    return packed, scale_u8.contiguous()


def ergo_residual_alpha_beta(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact variance-preserving ``(alpha, beta)`` in FP32 from ``scale`` (``[H]``).

    Matches Amazon Ergo / NeMo / SGLang ``ErgoResidual``:
    - ``beta = sigmoid(s)``
    - ``alpha = sqrt(1 - beta^2)`` using the numerically stable tail for ``s >= 1``:
      ``e = exp(-s); alpha = sqrt(e * (2 + e)) / (1 + e)``.
    """
    s = scale.float()
    beta = torch.sigmoid(s)
    e = torch.exp(-s.clamp_min(0.0))
    alpha_pos = torch.sqrt(e * (2.0 + e)) / (1.0 + e)
    alpha_neg = torch.sqrt((1.0 - beta * beta).clamp_min(0.0))
    alpha = torch.where(s >= 1.0, alpha_pos, alpha_neg)
    return alpha, beta


@functools.lru_cache(maxsize=16)
def _rope_inv_freq_cpu(head_dim: int, theta: float) -> torch.Tensor:
    """FP64 inverse frequencies for Interleaved RoPE (length ``head_dim // 2``)."""
    idx = torch.arange(0, head_dim, 2, dtype=torch.float64)
    return 1.0 / (float(theta) ** (idx / float(head_dim)))


def interleaved_rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 ``(cos, sin)`` of shape ``[T, head_dim // 2]`` from CPU FP64 inv_freq."""
    inv_freq = _rope_inv_freq_cpu(head_dim, theta).to(device=positions.device)
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)
    return torch.cos(angles).to(torch.float32), torch.sin(angles).to(torch.float32)


class PreallocatedRoPETable:
    """Device-resident FP32 Interleaved RoPE ``(cos, sin)`` table computed in CPU FP64 once.

    Eliminates per-step CPU->GPU transfers and FP64 trig, and is 100% CUDA-Graph capturable via
    ``index_select(0, positions)``.
    """

    def __init__(self, head_dim: int, theta: float, initial_len: int = 32768) -> None:
        self.head_dim = head_dim
        self.theta = float(theta)
        self._device: torch.device | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._initial_len = initial_len

    def ensure(self, max_pos_plus_one: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = max(self._initial_len, int(max_pos_plus_one))
        if self._cos is None or self._sin is None or self._device != device or self._cos.shape[0] < need:
            cap = self._initial_len
            while cap < need:
                cap *= 2
            pos = torch.arange(cap, dtype=torch.float64)
            inv_freq = _rope_inv_freq_cpu(self.head_dim, self.theta)
            angles = torch.outer(pos, inv_freq)
            self._cos = torch.cos(angles).to(dtype=torch.float32, device=device).contiguous()
            self._sin = torch.sin(angles).to(dtype=torch.float32, device=device).contiguous()
            self._device = device
        return self._cos, self._sin

    def lookup(self, positions: torch.Tensor, *, cap_hint: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        if cap_hint > 0 and self._cos is not None and self._device == positions.device and self._cos.shape[0] >= cap_hint:
            # Graph-safe path: zero host sync (.max().item()) when table already covers max_context_len
            return self._cos.index_select(0, positions), self._sin.index_select(0, positions)  # type: ignore[union-attr]
        need = cap_hint if cap_hint > 0 else (int(positions.max().item()) + 1 if positions.numel() else 1)
        cos, sin = self.ensure(need, positions.device)
        return cos.index_select(0, positions), sin.index_select(0, positions)
