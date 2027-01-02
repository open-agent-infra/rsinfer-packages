# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Byte formats shared by checkpoints, reference kernels and Blackwell TMA."""

from __future__ import annotations

import functools

import torch

NVFP4_BLOCK = 16
FP8_MAX = 448.0
FP4_MAX = 6.0
FP8_BLOCK = 128
MXFP4_BLOCK = 32
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _fp8_e4m3_values() -> list[float]:
    out: list[float] = []
    for b in range(256):
        sign = -1.0 if b >> 7 else 1.0
        exp = (b >> 3) & 0xF
        man = b & 7
        if exp == 15 and man == 7:
            out.append(float("nan"))
        elif exp == 0:
            out.append(sign * (man / 8.0) * 2.0 ** -6)
        else:
            out.append(sign * (1.0 + man / 8.0) * 2.0 ** (exp - 7))
    return out


def _ue8m0_values() -> list[float]:
    out: list[float] = []
    for b in range(256):
        out.append(float("nan") if b == 255 else float(2.0 ** (b - 127)))
    return out


@functools.lru_cache(maxsize=None)
def _table(name: str, device: torch.device) -> torch.Tensor:
    if name == "fp8":
        vals = _fp8_e4m3_values()
    elif name == "ue8m0":
        vals = _ue8m0_values()
    else:
        vals = list(FP4_VALUES)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def dequant_fp8_block(weight_u8: torch.Tensor, scale_inv: torch.Tensor, block: int = FP8_BLOCK) -> torch.Tensor:
    """Dequantize FP8 E4M3 ``[N, K]`` (stored as ``u8`` or ``float8_e4m3fn``) with ``[ceil(N/b), ceil(K/b)]`` f32 scales."""
    n, k = weight_u8.shape
    raw_u8 = weight_u8.view(torch.uint8)
    w = _table("fp8", raw_u8.device)[raw_u8.to(torch.int32)]
    s = scale_inv.float().repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:n, :k]
    return w * s


def quantize_fp8_block(weight: torch.Tensor, block: int = FP8_BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float matrix ``[N, K]`` into FP8 E4M3 ``u8`` bytes + f32 ``scale_inv``."""
    x = weight.float()
    n, k = x.shape
    nb, kb = -(-n // block), -(-k // block)
    pad_n, pad_k = nb * block - n, kb * block - k
    xp = torch.nn.functional.pad(x, (0, pad_k, 0, pad_n)) if (pad_n or pad_k) else x
    blocks = xp.view(nb, block, kb, block)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    scale_inv = (amax / FP8_MAX).to(torch.float32)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).reshape(nb * block, kb * block)[:n, :k]
    q_fp8 = q.to(torch.float8_e4m3fn)
    return q_fp8.view(torch.uint8).contiguous(), scale_inv.contiguous()


def pack_ue8m0_tma(sf_f32: torch.Tensor, mn: int, block_mn: int = FP8_BLOCK) -> torch.Tensor:
    """Pack ``[ceil(mn/block_mn), ceil(k/block_k)]`` UE8M0 power-of-2 float32 scales into SM100/103 TMA int32 layout."""
    # Expand block_mn rows -> mn rows (for weight scales where recipe is 128x128)
    if sf_f32.shape[-2] != mn:
        row_idx = torch.arange(mn, device=sf_f32.device) // block_mn
        sf_f32 = sf_f32.index_select(-2, row_idx)
    ue8m0 = (sf_f32.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    k_blocks = sf_f32.shape[-1]
    # DeepGEMM TMA alignment: 16 bytes = 4 int32 elements along mn, 4 uint8 per int32 along k
    aligned_mn = ((mn + 3) // 4) * 4
    aligned_k = ((k_blocks + 3) // 4) * 4
    padded = torch.zeros((aligned_mn, aligned_k), device=sf_f32.device, dtype=torch.uint8)
    padded[:mn, :k_blocks] = ue8m0
    packed = padded.view(torch.int32).view(aligned_mn, aligned_k // 4)
    # MN-major transposed layout: shape (mn, aligned_k // 4), stride (1, aligned_mn)
    transposed = torch.empty((aligned_k // 4, aligned_mn), device=sf_f32.device, dtype=torch.int32).mT
    transposed.copy_(packed)
    return transposed[:mn, :]


def requant_fp8_weight_ue8m0(
    weight_u8: torch.Tensor,
    scale_inv: torch.Tensor,
    block: int = FP8_BLOCK,
    *,
    inplace: bool = False,
    dequant_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Requantize FP8 block-128 weight + arbitrary f32 scales to exact UE8M0 scales + TMA-packed int32 scales.

    Matches SGLang's ``requant_weight_ue8m0`` for SM100/SM103 DeepGEMM.
    When ``inplace=True``, ``scale_inv`` is also updated in-place to ``ue8m0_s`` so
    repeated calls (e.g. across live hot-reloads where weight tensors persist in HBM)
    are strictly idempotent and bit-exact.
    """
    n, k = weight_u8.shape
    sc_f32 = scale_inv.float()
    if inplace:
        sc_i32 = sc_f32.contiguous().view(torch.int32)
        if bool(((sc_i32 & 0x007FFFFF) == 0).all().item()) and bool((sc_f32 > 0).all().item()):
            return weight_u8, pack_ue8m0_tma(sc_f32, mn=n, block_mn=block)
    nb, kb = -(-n // block), -(-k // block)
    w_deq = (
        weight_u8.view(torch.float8_e4m3fn).float()
        * sc_f32.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:n, :k]
    )
    if dequant_dtype is not None:
        # Production SGLang rounds dequantized checkpoint values to BF16 before
        # choosing UE8M0 scales. This runs once when preparing loaded weights.
        w_deq = w_deq.to(dequant_dtype).float()
    pad_n, pad_k = nb * block - n, kb * block - k
    wp = torch.nn.functional.pad(w_deq, (0, pad_k, 0, pad_n)) if (pad_n or pad_k) else w_deq
    blocks = wp.view(nb, block, kb, block)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4 if dequant_dtype is not None else 1e-10)
    exp = torch.ceil(torch.log2(amax / FP8_MAX)).clamp(-126, 127)
    ue8m0_s = torch.pow(2.0, exp).to(torch.float32)
    q = (blocks / ue8m0_s[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).reshape(nb * block, kb * block)[:n, :k]
    q_u8 = q.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    if inplace:
        weight_u8.copy_(q_u8)
        scale_inv.copy_(ue8m0_s.to(scale_inv.dtype))
        out_w = weight_u8
    else:
        out_w = q_u8
    return out_w, pack_ue8m0_tma(ue8m0_s, mn=n, block_mn=block)


def dequant_mxfp4(weight_u8: torch.Tensor, scale_u8: torch.Tensor, block: int = MXFP4_BLOCK) -> torch.Tensor:
    """Dequantize MXFP4 ``[..., N, K // 2]`` E2M1 bytes + ``[..., N, K // 32]`` UE8M0 scales to float32."""
    fp4 = _table("fp4", weight_u8.device)
    ue8m0 = _table("ue8m0", weight_u8.device)
    w = weight_u8.to(torch.int32)
    vals = torch.stack((fp4[w & 0xF], fp4[(w >> 4) & 0xF]), dim=-1).flatten(-2)
    scales = ue8m0[scale_u8.to(torch.int32)].repeat_interleave(block, dim=-1)
    return vals * scales


def swizzle_scale(scale: torch.Tensor) -> torch.Tensor:
    """ModelOpt's row-major E4M3 block scales to SM100's 128 x 4 scale layout."""
    rows, cols = scale.shape
    return scale.view(rows // 128, 4, 32, cols // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(rows, cols)


def unswizzle_scale(scale: torch.Tensor) -> torch.Tensor:
    """Inverse of ``swizzle_scale``."""
    rows, cols = scale.shape
    return scale.view(rows // 128, cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(rows, cols)


def dequant_nvfp4(weight: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 ``[..., N, K // 2]`` bytes + ``[..., N, K // 16]`` E4M3 scales + ``[...]`` fp32 global scale."""
    fp4 = _table("fp4", weight.device)
    fp8 = _table("fp8", weight.device)
    w = weight.to(torch.int32)
    values = torch.stack((fp4[w & 0xF], fp4[(w >> 4) & 0xF]), dim=-1).flatten(-2)
    scales = fp8[block_scale.to(torch.int32)].repeat_interleave(NVFP4_BLOCK, dim=-1)
    g = global_scale.float()
    while g.ndim < values.ndim:
        g = g.unsqueeze(-1)
    return values * scales * g


def quantize_nvfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a float matrix ``[..., N, K]`` (``K % 16 == 0``) to ModelOpt NVFP4 ``(weight_u8, scale_u8, scale_2_f32)``."""
    x = weight.float()
    amax = x.abs().amax(dim=(-2, -1)).clamp_min(1e-12)
    global_scale = amax / (FP4_MAX * FP8_MAX)
    blocks = x.unflatten(-1, (-1, NVFP4_BLOCK))
    block_amax = blocks.abs().amax(dim=-1)
    gs = global_scale.unsqueeze(-1).unsqueeze(-1)
    raw_scale = (block_amax / (FP4_MAX * gs)).clamp(max=FP8_MAX)
    scale_fp8 = raw_scale.to(torch.float8_e4m3fn)
    scale_f32 = (scale_fp8.float() * gs).unsqueeze(-1)
    scaled = torch.where(scale_f32 > 0, blocks / scale_f32.clamp_min(1e-30), torch.zeros_like(blocks))
    pos = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32, device=x.device)
    mag = scaled.abs().clamp(max=FP4_MAX)
    code = (mag.unsqueeze(-1) - pos).abs().argmin(dim=-1).to(torch.uint8)
    sign = (scaled < 0).to(torch.uint8) << 3
    nibbles = (code | sign).flatten(-2)
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    return packed.contiguous(), scale_fp8.view(torch.uint8).contiguous(), global_scale.to(torch.float32)


def round_scale(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    mantissa, exponent = torch.frexp(amax * max_inv)
    return torch.ldexp(torch.ones_like(mantissa), exponent - (mantissa == 0.5).to(exponent.dtype))


def to_fp4(v: torch.Tensor) -> torch.Tensor:
    a = v.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0)).to(a.dtype)
    return torch.copysign(torch.round(a / step) * step, v)


def _e8m0_bytes(scales: torch.Tensor) -> torch.Tensor:
    _, exponent = torch.frexp(scales)
    return (exponent - 1 + 127).to(torch.uint8)


def _fp4_bytes(q: torch.Tensor) -> torch.Tensor:
    a = q.abs()
    code = torch.where(a < 2, a * 2, torch.where(a < 4, a + 2, a / 2 + 4)).to(torch.int32) | (
        torch.signbit(q).to(torch.int32) << 3
    )
    return (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)


def dequant_rows_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    values = _table("fp8", weight.device)[weight.to(torch.int32)].unflatten(-1, (-1, MXFP4_BLOCK))
    return (values * _table("ue8m0", weight.device)[scale.to(torch.int32)].unsqueeze(-1)).flatten(-2)


def packed_shape(n: int, k: int) -> tuple[int, int, int]:
    return -(-k // (4 * MXFP4_BLOCK)), -(-n // 4) * 4, 4


def pack_scales(rows: torch.Tensor) -> torch.Tensor:
    n, k32 = rows.shape[-2:]
    padded = torch.nn.functional.pad(rows, (0, -k32 % 4, 0, -n % 4), value=127)
    return padded.unflatten(-1, (-1, 4)).transpose(-3, -2).contiguous()


def unpack_scales(packed: torch.Tensor, n: int, k32: int) -> torch.Tensor:
    return packed.transpose(-3, -2).flatten(-2)[..., :n, :k32]


def packed_words(packed: torch.Tensor, n: int) -> torch.Tensor:
    return packed.view(torch.int32).squeeze(-1).transpose(-2, -1)[..., :n, :]


def quantize_group32_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``[N, K]`` (``K % 128 == 0``) to E4M3 ``u8`` and MN-major packed int32 UE8M0 scales.

    Returns ``(values_fp8 [N, K] float8_e4m3fn, sf_int32 [N, K//128] int32 strided (1, aligned_N))``.
    """
    rows, width = weight.shape
    if width % 128:
        raise ValueError(f"quantize_group32_fp8 requires K % 128 == 0, got {width}")
    groups = weight.float().reshape(rows, width // 32, 32)
    raw_scale = groups.abs().amax(dim=-1).clamp_min(1e-4) / FP8_MAX
    bits = raw_scale.view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(1, 254)
    scale = (exponent << 23).view(torch.float32)
    values = (groups / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    packed = exponent.to(torch.uint8).contiguous().view(torch.int32)
    aligned_rows = (rows + 3) // 4 * 4
    sf = torch.empty_strided((rows, width // 128), (1, aligned_rows), dtype=torch.int32, device=weight.device)
    sf.copy_(packed)
    return values.reshape(rows, width).contiguous(), sf


def quantize_group32_fp8_bytes(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Same quantization as ``quantize_group32_fp8``, returning ``(values_u8 [N, K], packed_u8 [K//128, aligned_N, 4])``
    for storage inside ``state.weights@1``."""
    rows, width = weight.shape
    groups = weight.float().reshape(rows, width // 32, 32)
    raw_scale = groups.abs().amax(dim=-1).clamp_min(1e-4) / FP8_MAX
    bits = raw_scale.view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(1, 254)
    scale = (exponent << 23).view(torch.float32)
    values = (groups / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows, width).contiguous()
    exp_u8 = exponent.to(torch.uint8)
    packed = pack_scales(exp_u8)
    return values, packed


def quantize_mxfp4(weight: torch.Tensor, block: int = MXFP4_BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = weight.float().unflatten(-1, (-1, block))
    scale = round_scale(blocks.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0 ** -126), 1 / FP4_MAX)
    q = to_fp4((blocks / scale).clamp(-FP4_MAX, FP4_MAX)).flatten(-2)
    return _fp4_bytes(q), _e8m0_bytes(scale.squeeze(-1))
