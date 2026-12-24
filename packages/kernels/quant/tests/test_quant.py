"""Unit tests for ``kernels-quant`` (``kernels.quant`` and ``kernels.weight_rows``)."""

from __future__ import annotations

import pytest
import torch

from kernels.quant import dequant_fp8_block, quantize_fp8_block, requant_fp8_weight_ue8m0
from kernels.weight_rows import PackedRows


def test_fp8_block_quantize_dequantize_and_ue8m0_roundtrip() -> None:
    torch.manual_seed(0)
    w = torch.randn(128, 256, dtype=torch.float32) * 0.5
    q_u8, scale_inv = quantize_fp8_block(w)
    assert q_u8.dtype == torch.uint8 and q_u8.shape == (128, 256)
    recon = dequant_fp8_block(q_u8, scale_inv)
    assert torch.allclose(recon, w, atol=0.1, rtol=0.15)

    w_u8_2, tma_scales = requant_fp8_weight_ue8m0(q_u8, scale_inv)
    assert w_u8_2.shape == q_u8.shape and tma_scales.dtype == torch.int32 and tma_scales.shape[0] == 128


def test_packed_rows_tracks_completion_and_rejects_overlap() -> None:
    buf = torch.zeros(6, 4)
    packed = PackedRows({"w": buf})
    packed.put("w", 2, 2, torch.full((2, 4), 2.0))
    assert packed.complete() == set()
    with pytest.raises(ValueError, match="overlapping rows"):
        packed.put("w", 1, 2, torch.ones(2, 4))
    packed.put("w", 0, 2, torch.full((2, 4), 1.0))
    packed.put("w", 4, 2, torch.full((2, 4), 3.0))
    assert packed.complete() == {"w"}
    assert torch.equal(buf[:2], torch.full((2, 4), 1.0))
    assert torch.equal(buf[2:4], torch.full((2, 4), 2.0))
    assert torch.equal(buf[4:6], torch.full((2, 4), 3.0))
