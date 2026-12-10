"""Unit & mathematical parity tests for ``packages/models/ergo`` and ``packages/kernels/ergo``.

Verifies:
1. Package manifest & recipe discovery on ``ErgoForCausalLM``.
2. Exact numerical match of ``ErgoResidual`` (including large positive ``scale >= 1`` tail),
   Interleaved adjacent-pair RoPE (matching ``torch.view_as_complex``), MXFP4 round-trip,
   and 4-layer heterogeneous model (Layer 0 Dense SWA + Layer 1/2 MoE SWA + Layer 3 MoE Global NoPE)
   against an independent standalone PyTorch reference matching ``Amazon-FMR/Ergo`` / NeMo ``ergo.py``.
3. Multi-step prefill + decode across the sliding-window boundary (``pos >= local_attention_window``)
   with exact step-by-step match vs full-sequence reference forward!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import argparse
import importlib.util
import sys

from core.common.framework import FrameworkModules
from core.manifest.checks import check_tree
from tests.units.support.engine_tree import assembled_engine

PKG_DIR = Path(__file__).resolve().parents[1]
ENGINE = assembled_engine()
if str(PKG_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(PKG_DIR / "tests"))


def _ergo_recipe() -> Any:
    path = PKG_DIR / "recipe.py"
    spec = importlib.util.spec_from_file_location("ergo_pkg_recipe", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

from kernels import ergo_formats as formats  # noqa: E402
from kernels.ergo import ops as ergo_ops  # noqa: E402
from models.ergo_config import ErgoConfig  # noqa: E402


TINY_ERGO_CFG: dict[str, Any] = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "vocab_size": 128,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 6,
    "rope_theta": 1_000_000.0,
    "rms_norm_eps": 1e-12,
    "num_dense_blocks": 1,
    "first_dense_intermediate_size": 128,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_intermediate_size": 64,
    "moe_routed_scaling_factor": 2.0 * math.sqrt(2.0),
    "moe_expert_output_rms_norm": True,
    "tie_word_embeddings": False,
    "max_position_embeddings": 256,
}


def _standalone_ergo_forward(
    cfg: ErgoConfig,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Independent full-sequence reference implementing NeMo/SGLang ``ErgoForCausalLM`` from scratch."""
    seq = input_ids.shape[0]
    eps = cfg.rms_norm_eps
    hd = cfg.head_dim
    hq, hkv = cfg.num_attention_heads, cfg.num_key_value_heads

    def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()

    def apply_complex_rope(x: torch.Tensor) -> torch.Tensor:
        # Reference using torch.view_as_complex on CPU FP64 freqs
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        pos = torch.arange(seq, dtype=torch.float64)
        freqs = torch.outer(pos, inv_freq)
        cis = torch.polar(torch.ones_like(freqs), freqs)  # complex128 [seq, hd/2]
        xc = torch.view_as_complex(x.float().reshape(seq, -1, hd // 2, 2).to(torch.float64))
        out = torch.view_as_real(xc * cis.unsqueeze(1)).flatten(-2)
        return out.to(torch.bfloat16)

    res = F.embedding(input_ids, weights["tok_embeddings.weight"]).float()
    pos_idx = torch.arange(seq)
    delta = pos_idx.unsqueeze(1) - pos_idx.unsqueeze(0)

    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        x = rms(res, weights[p + "attention_norm.weight"]).to(torch.bfloat16)
        qkv = F.linear(x, weights[p + "attention.wqkv.weight"])
        q_f, k_f, v_f = qkv.split((hq * hd, hkv * hd, hkv * hd), dim=-1)
        q = rms(q_f.view(seq, hq, hd), weights[p + "attention.q_norm.weight"]).to(torch.bfloat16)
        k = rms(k_f.view(seq, hkv, hd), weights[p + "attention.k_norm.weight"]).to(torch.bfloat16)
        v = v_f.view(seq, hkv, hd)
        if cfg.is_local(i):
            q = apply_complex_rope(q)
            k = apply_complex_rope(k)
            mask = (delta >= 0) & (delta < cfg.local_attention_window)
        else:
            mask = delta >= 0

        qt = q.transpose(0, 1).float()
        kt = k.transpose(0, 1).float().repeat_interleave(hq // hkv, dim=0)
        vt = v.transpose(0, 1).float().repeat_interleave(hq // hkv, dim=0)
        sc = (qt @ kt.transpose(-1, -2)) * (hd ** -0.5)
        sc = sc.masked_fill(~mask.unsqueeze(0), float("-inf"))
        ao = (torch.softmax(sc, dim=-1) @ vt).transpose(0, 1).to(torch.bfloat16).reshape(seq, hq * hd)
        o = F.linear(ao, weights[p + "attention.wo.weight"])

        s = weights[p + "post_attention_residual.scale"].float()
        beta = torch.sigmoid(s)
        alpha = torch.sqrt((1.0 - beta * beta).clamp_min(0.0))
        res = rms(o, weights[p + "post_attention_norm.weight"]) * beta + res * alpha

        xf = rms(res, weights[p + "ffn_norm.weight"]).to(torch.bfloat16)
        if not cfg.is_moe(i):
            h_mid = F.relu(F.linear(xf, weights[p + "feed_forward.up.weight"]))
            ffn_out = F.linear(h_mid * h_mid, weights[p + "feed_forward.down.weight"])
        else:
            logits = xf.float() @ weights[p + "feed_forward.gate_kernel"].float()
            scores = torch.sigmoid(logits)
            biased = scores + weights[p + "feed_forward.router_bias"].float()
            _, topk_i = torch.topk(biased, k=cfg.num_experts_per_tok, dim=-1)
            topk_w = scores.gather(-1, topk_i)
            topk_w = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-20) * cfg.moe_routed_scaling_factor
            routed = torch.zeros((seq, cfg.hidden_size), dtype=torch.float32)
            for t in range(seq):
                for ki in range(cfg.num_experts_per_tok):
                    e = int(topk_i[t, ki])
                    w_up = formats.dequant_mxfp4(
                        weights[p + "feed_forward.up_proj"][e],
                        weights[p + "feed_forward.up_proj_scale"][e],
                        dtype=torch.bfloat16,
                    )
                    w_dn = formats.dequant_mxfp4(
                        weights[p + "feed_forward.down_proj"][e],
                        weights[p + "feed_forward.down_proj_scale"][e],
                        dtype=torch.bfloat16,
                    )
                    mid = F.relu(F.linear(xf[t : t + 1], w_up))
                    ye = F.linear(mid * mid, w_dn)
                    ye_n = rms(ye, weights[p + "feed_forward.expert_output_norm.scale"][e])
                    routed[t : t + 1] += ye_n * topk_w[t, ki]
            sh_mid = F.relu(F.linear(xf, weights[p + "feed_forward.shared_up_proj"].transpose(0, 1)))
            sh_out = F.linear(sh_mid * sh_mid, weights[p + "feed_forward.shared_down_proj"].transpose(0, 1))
            sh_n = rms(sh_out, weights[p + "feed_forward.shared_expert_output_norm.scale"])
            ffn_out = routed + sh_n

        s2 = weights[p + "post_ffn_residual.scale"].float()
        beta2 = torch.sigmoid(s2)
        alpha2 = torch.sqrt((1.0 - beta2 * beta2).clamp_min(0.0))
        res = rms(ffn_out, weights[p + "post_ffn_norm.weight"]) * beta2 + res * alpha2

    final = rms(res, weights["norm.weight"]).to(torch.bfloat16)
    return F.linear(final, weights["output.weight"])


def test_package_and_recipe_discovery(tmp_path: Path) -> None:
    import json

    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert errors == []

    recipe = _ergo_recipe()
    assert recipe.NAME == "ergo"
    assert recipe.matches(TINY_ERGO_CFG)

    # Verify CLI checkpoint(args) signature and kv_dtype=None handling
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps(TINY_ERGO_CFG))
    ckpt_out = tmp_path / "ckpt"
    ns = argparse.Namespace(config=cfg_dir, out=ckpt_out, layers=0, seed=11, tokenizer=None)
    assert recipe.checkpoint(ns) == 0
    assert (ckpt_out / "model.safetensors").is_file()
    assert (ckpt_out / "config.json").is_file()

    cfg = ErgoConfig.from_hf(TINY_ERGO_CFG)
    decls = cfg.states(page_size=4, tp_size=1, kv_dtype=None)
    assert all(all(dt == "bf16" for _, dt in d.tensors.values()) for d in decls)


def test_ergo_residual_alpha_beta_tail_stability() -> None:
    s = torch.tensor([-20.0, -2.0, 0.0, 1.0, 5.0, 15.0, 30.0], dtype=torch.float32)
    alpha, beta = formats.ergo_residual_alpha_beta(s)
    # Compare against FP64 exact calculation
    s64 = s.double()
    beta64 = torch.sigmoid(s64)
    alpha64 = torch.sqrt(1.0 - beta64 * beta64)
    torch.testing.assert_close(beta.double(), beta64, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(alpha.double(), alpha64, rtol=1e-5, atol=1e-7)
    assert torch.all(alpha > 0)


def test_interleaved_rope_matches_view_as_complex() -> None:
    torch.manual_seed(0)
    t, hq, hkv, hd = 11, 4, 2, 16
    q = torch.randn(t, hq, hd, dtype=torch.bfloat16)
    k = torch.randn(t, hkv, hd, dtype=torch.bfloat16)
    qw = torch.ones(hd, dtype=torch.float32)
    kw = torch.ones(hd, dtype=torch.float32)
    pos = torch.arange(t, dtype=torch.int64)

    q_out, k_out = ergo_ops.qk_norm_rope(q, k, qw, kw, pos, eps=1e-12, apply_rope=True, rope_theta=1e6)

    inv_freq = 1.0 / (1e6 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    cis = torch.polar(torch.ones(t, hd // 2, dtype=torch.float64), torch.outer(pos.double(), inv_freq))
    qf = ergo_ops.rms_norm(q, qw, 1e-12)
    kf = ergo_ops.rms_norm(k, kw, 1e-12)
    q_ref = torch.view_as_real(torch.view_as_complex(qf.double().reshape(t, hq, hd // 2, 2)) * cis.unsqueeze(1)).flatten(-2).to(torch.bfloat16)
    k_ref = torch.view_as_real(torch.view_as_complex(kf.double().reshape(t, hkv, hd // 2, 2)) * cis.unsqueeze(1)).flatten(-2).to(torch.bfloat16)
    torch.testing.assert_close(q_out, q_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_out, k_ref, atol=1e-2, rtol=1e-2)


def test_four_layer_heterogeneous_prefill_and_decode_across_swa_window() -> None:
    """Verify Layer 0 Dense SWA + Layer 1/2 MoE SWA + Layer 3 MoE Global NoPE across SWA wrap-around."""
    recipe = _ergo_recipe()
    cfg = ErgoConfig.from_hf(TINY_ERGO_CFG)
    weights = recipe.random_tensors(TINY_ERGO_CFG, seed=42)

    # Sequence of length 10 > local_attention_window (6) so ring buffer wraps around!
    tokens = torch.tensor([3, 17, 5, 99, 42, 8, 12, 64, 7, 23], dtype=torch.int64)
    ref_logits = _standalone_ergo_forward(cfg, weights, tokens)

    # Run via Ergo ops in 2 chunks: prefill [0:7] then decode tokens 7, 8, 9 one by one
    k_rings = {
        i: torch.zeros(2, cfg.local_attention_window, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.bfloat16)
        for i in range(cfg.num_hidden_layers) if cfg.is_local(i)
    }
    v_rings = {
        i: torch.zeros(2, cfg.local_attention_window, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.bfloat16)
        for i in range(cfg.num_hidden_layers) if cfg.is_local(i)
    }
    k_global: dict[int, list[torch.Tensor]] = {i: [] for i in range(cfg.num_hidden_layers) if cfg.is_global(i)}
    v_global: dict[int, list[torch.Tensor]] = {i: [] for i in range(cfg.num_hidden_layers) if cfg.is_global(i)}

    def run_step(step_tokens: torch.Tensor, start_pos: int) -> torch.Tensor:
        t = step_tokens.shape[0]
        pos = torch.arange(start_pos, start_pos + t, dtype=torch.int64)
        res = F.embedding(step_tokens, weights["tok_embeddings.weight"]).float()
        cs = formats.interleaved_rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta)
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}."
            x = ergo_ops.rms_norm(res, weights[p + "attention_norm.weight"], cfg.rms_norm_eps, torch.bfloat16)
            qkv = F.linear(x, weights[p + "attention.wqkv.weight"])
            qf, kf, vf = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = qf.view(t, cfg.num_attention_heads, cfg.head_dim)
            k = kf.view(t, cfg.num_key_value_heads, cfg.head_dim)
            v = vf.view(t, cfg.num_key_value_heads, cfg.head_dim)
            is_local = cfg.is_local(i)
            q, k = ergo_ops.qk_norm_rope(
                q, k, weights[p + "attention.q_norm.weight"], weights[p + "attention.k_norm.weight"],
                pos, eps=cfg.rms_norm_eps, apply_rope=is_local, cos_sin=cs if is_local else None,
            )
            if is_local:
                ao = ergo_ops.swa_ring_attn(
                    q, k, v, k_rings[i], v_rings[i], torch.tensor([1]), [t], [start_pos],
                    cfg.local_attention_window, cfg.head_dim ** -0.5,
                ).reshape(t, q_dim)
            else:
                k_global[i].append(k)
                v_global[i].append(v)
                ka = torch.cat(k_global[i], dim=0)
                va = torch.cat(v_global[i], dim=0)
                gqa = cfg.num_attention_heads // cfg.num_key_value_heads
                qt = q.transpose(0, 1).float()
                kt = ka.transpose(0, 1).float().repeat_interleave(gqa, dim=0)
                vt = va.transpose(0, 1).float().repeat_interleave(gqa, dim=0)
                qp = torch.arange(start_pos, start_pos + t).unsqueeze(1)
                kp = torch.arange(0, start_pos + t).unsqueeze(0)
                sc = (qt @ kt.transpose(-1, -2)) * (cfg.head_dim ** -0.5)
                sc = sc.masked_fill(~(qp >= kp).unsqueeze(0), float("-inf"))
                ao = (torch.softmax(sc, dim=-1) @ vt).transpose(0, 1).to(torch.bfloat16).reshape(t, q_dim)
            o = F.linear(ao, weights[p + "attention.wo.weight"])
            res = ergo_ops.residual_add(
                res, o, weights[p + "post_attention_norm.weight"],
                weights[p + "post_attention_residual.scale"], cfg.rms_norm_eps,
            )
            xf = ergo_ops.rms_norm(res, weights[p + "ffn_norm.weight"], cfg.rms_norm_eps, torch.bfloat16)
            if not cfg.is_moe(i):
                ffn = ergo_ops.relu2_dense(xf, weights[p + "feed_forward.up.weight"], weights[p + "feed_forward.down.weight"])
            else:
                ti, tw = ergo_ops.moe_route(
                    xf, weights[p + "feed_forward.gate_kernel"], weights[p + "feed_forward.router_bias"],
                    cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor,
                )
                routed = ergo_ops.moe_mxfp4_local(
                    xf, ti, tw,
                    weights[p + "feed_forward.up_proj"], weights[p + "feed_forward.up_proj_scale"],
                    weights[p + "feed_forward.down_proj"], weights[p + "feed_forward.down_proj_scale"],
                    weights[p + "feed_forward.expert_output_norm.scale"],
                    expert_offset=0, eps=cfg.rms_norm_eps,
                )
                sh = ergo_ops.relu2_dense(
                    xf,
                    weights[p + "feed_forward.shared_up_proj"].transpose(0, 1),
                    weights[p + "feed_forward.shared_down_proj"].transpose(0, 1),
                )
                sh_n = ergo_ops.rms_norm(sh, weights[p + "feed_forward.shared_expert_output_norm.scale"], cfg.rms_norm_eps)
                ffn = routed + sh_n
            res = ergo_ops.residual_add(
                res, ffn, weights[p + "post_ffn_norm.weight"],
                weights[p + "post_ffn_residual.scale"], cfg.rms_norm_eps,
            )
        final = ergo_ops.rms_norm(res, weights["norm.weight"], cfg.rms_norm_eps, torch.bfloat16)
        return F.linear(final, weights["output.weight"])

    out_prefill = run_step(tokens[:7], 0)
    out_d7 = run_step(tokens[7:8], 7)
    out_d8 = run_step(tokens[8:9], 8)
    out_d9 = run_step(tokens[9:10], 9)
    stepped = torch.cat((out_prefill, out_d7, out_d8, out_d9), dim=0)

    torch.testing.assert_close(stepped, ref_logits, atol=2e-2, rtol=2e-2)
    assert torch.equal(stepped.argmax(dim=-1), ref_logits.argmax(dim=-1))


# ---------------------------------------------------------------------------
# Full RSInfer Worker Runtime End-to-End Tests (models.ergo + layers.ergo +
# layers.attn + state.kv_paged + state.swa_slots + kernels.ergo + executor)
# ---------------------------------------------------------------------------

ERGO_WORKER_UNITS = (
    "core.kernels",
    "kernels.reference",
    "kernels.ergo",
    "core.state.weights",
    "core.state.holder",
    "state.kv_paged",
    "state.swa_slots",
    "worker.batch",
    "worker.comm",
    "layers.sampler",
    "layers.attn",
    "layers.ergo",
    "models.ergo",
    "core.plan",
    "executors.pytorch",
)


def _make_ergo_worker(tmp_path: Path, seed: int = 42):
    import json
    from safetensors.torch import save_file
    from _worker_support import Driver, Worker

    ckpt = tmp_path / "ergo_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(TINY_ERGO_CFG, indent=2))
    recipe = _ergo_recipe()
    weights = recipe.random_tensors(TINY_ERGO_CFG, seed=seed)
    save_file(weights, str(ckpt / "model.safetensors"))

    class ErgoWorker(Worker):
        UNITS = ERGO_WORKER_UNITS
        DEFAULTS: dict[str, Any] = {
            "model.dtype": "bf16",
            "state.kv.page_size": 4,
            "state.kv.pages": 64,
            "state.swa.slots": 8,
            "batch.max_rows": 8,
            "batch.max_context_len": 64,
            "ergo.backend": "reference",
        }

    w = ErgoWorker(TINY_ERGO_CFG, **{"weights.path": str(ckpt)})
    d = Driver(w, slot_kind="swa.slots", page_size=w.service("state.kv.paged@1").page_size)
    return w, d, weights


def test_rsinfer_worker_end_to_end_matches_standalone_and_chunked(tmp_path: Path) -> None:
    """Real RSInfer Worker running models.ergo + layers.ergo + layers.attn + swa.slots + kv.paged."""
    prompt = [3, 17, 5, 99, 42, 8, 12, 64, 7, 23]
    steps = 4
    w, d, weights = _make_ergo_worker(tmp_path / "whole", seed=42)
    try:
        d.add(0, prompt)
        whole_logits = d.generate([0], steps)
        whole_tokens = list(d.requests[0].outputs)
    finally:
        w.close()

    # 1. Verify against independent standalone NeMo/SGLang Ergo reference on full prompt + generated tokens
    cfg = ErgoConfig.from_hf(TINY_ERGO_CFG)
    full_seq = torch.tensor(prompt + whole_tokens[:-1], dtype=torch.int64)
    ref_all = _standalone_ergo_forward(cfg, weights, full_seq)
    for step_i in range(steps):
        ref_step = ref_all[len(prompt) - 1 + step_i].float()
        got_step = whole_logits[0][step_i].float()
        torch.testing.assert_close(got_step, ref_step, atol=2e-2, rtol=2e-2)
        assert int(got_step.argmax()) == int(ref_step.argmax())

    # 2. Chunked prefill (chunk=3 crossing SWA window=6) must agree bit-for-bit with whole prefill
    w2, d2, _ = _make_ergo_worker(tmp_path / "chunked", seed=42)
    try:
        d2.add(0, prompt)
        chunk_logits = d2.generate([0], steps, chunk=3)
        chunk_tokens = list(d2.requests[0].outputs)
    finally:
        w2.close()
    assert chunk_tokens == whole_tokens
    for a, b in zip(whole_logits[0], chunk_logits[0], strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    # 3. Multi-row mixed batching (prompt 0 + shorter prompt 1) must match solo row 0
    w3, d3, _ = _make_ergo_worker(tmp_path / "mixed", seed=42)
    try:
        d3.add(0, prompt)
        d3.add(1, [7, 11, 29, 4])
        mixed_logits = d3.generate([0, 1], steps)
        mixed_tokens = list(d3.requests[0].outputs)
    finally:
        w3.close()
    assert mixed_tokens == whole_tokens
    for a, b in zip(whole_logits[0], mixed_logits[0], strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_tp2_weight_sharding_and_stacked_moe_allreduce_parity() -> None:
    """Verify TP=2 weight slicing (wqkv, wo, dense L0, MoE EP2 + shared TP2, output) matches TP=1 exactly."""
    from models.ergo.unit import ErgoForCausalLM

    cfg = ErgoConfig.from_hf(TINY_ERGO_CFG)
    recipe = _ergo_recipe()
    full_w = recipe.random_tensors(TINY_ERGO_CFG, seed=7)

    class _DummyGroup:
        def __init__(self, size: int, rank: int) -> None:
            self.size, self.rank, self.device_group = size, rank, None

    def make_sharded(tp_size: int, tp_rank: int) -> dict[str, torch.Tensor]:
        decls = cfg.weights(tp_size=tp_size)
        dt_map = {"u8": torch.uint8, "bf16": torch.bfloat16, "f32": torch.float32}
        bufs = {d.name: torch.empty(d.shape, dtype=dt_map[d.format]) for d in decls}
        dummy_services = {
            "state.weights@1": None,
            "state.holder@1": None,
            "state.kv.paged@1": None,
            "state.swa.slots@1": None,
            "layers.attn@1": None,
            "layers.ergo@1": None,
            "comm.group@1": _DummyGroup(tp_size, tp_rank),
        }
        model = ErgoForCausalLM(cfg, page_size=4, kv_dtype="bf16", services=dummy_services)
        loaded = model.load_weights(full_w.items(), bufs)
        assert loaded == set(bufs.keys())
        return bufs

    r0 = make_sharded(2, 0)
    r1 = make_sharded(2, 1)

    # 1. Verify wqkv + wo attention linear reconstruction across TP=2
    x = torch.randn(5, cfg.hidden_size, dtype=torch.bfloat16)
    qkv_full = F.linear(x, full_w["layers.1.attention.wqkv.weight"])
    q_full, k_full, v_full = qkv_full.split((64, 32, 32), dim=-1)
    q0, k0, v0 = F.linear(x, r0["layers.1.attention.wqkv.weight"]).split((32, 16, 16), dim=-1)
    q1, k1, v1 = F.linear(x, r1["layers.1.attention.wqkv.weight"]).split((32, 16, 16), dim=-1)
    torch.testing.assert_close(torch.cat((q0, q1), dim=-1), q_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat((k0, k1), dim=-1), k_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat((v0, v1), dim=-1), v_full, atol=1e-5, rtol=1e-5)

    # 2. Verify Layer 0 Dense ReLU^2 TP=2 sum matches full
    d_full = ergo_ops.relu2_dense(x, full_w["layers.0.feed_forward.up.weight"], full_w["layers.0.feed_forward.down.weight"])
    d_tp = (
        ergo_ops.relu2_dense(x, r0["layers.0.feed_forward.up.weight"], r0["layers.0.feed_forward.down.weight"])
        + ergo_ops.relu2_dense(x, r1["layers.0.feed_forward.up.weight"], r1["layers.0.feed_forward.down.weight"])
    )
    torch.testing.assert_close(d_tp, d_full, atol=2e-2, rtol=2e-2)

    # 3. Verify MoE EP=2 + Shared TP=2 stacked AllReduce + shared_expert_output_norm matches full
    ti, tw = ergo_ops.moe_route(
        x, full_w["layers.1.feed_forward.gate_kernel"], full_w["layers.1.feed_forward.router_bias"],
        cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor,
    )
    routed_full = ergo_ops.moe_mxfp4_local(
        x, ti, tw,
        full_w["layers.1.feed_forward.up_proj"], full_w["layers.1.feed_forward.up_proj_scale"],
        full_w["layers.1.feed_forward.down_proj"], full_w["layers.1.feed_forward.down_proj_scale"],
        full_w["layers.1.feed_forward.expert_output_norm.scale"], expert_offset=0, eps=cfg.rms_norm_eps,
    )
    routed_r0 = ergo_ops.moe_mxfp4_local(
        x, ti, tw,
        r0["layers.1.feed_forward.up_proj"], r0["layers.1.feed_forward.up_proj_scale"],
        r0["layers.1.feed_forward.down_proj"], r0["layers.1.feed_forward.down_proj_scale"],
        r0["layers.1.feed_forward.expert_output_norm.scale"], expert_offset=0, eps=cfg.rms_norm_eps,
    )
    routed_r1 = ergo_ops.moe_mxfp4_local(
        x, ti, tw,
        r1["layers.1.feed_forward.up_proj"], r1["layers.1.feed_forward.up_proj_scale"],
        r1["layers.1.feed_forward.down_proj"], r1["layers.1.feed_forward.down_proj_scale"],
        r1["layers.1.feed_forward.expert_output_norm.scale"], expert_offset=cfg.num_experts // 2, eps=cfg.rms_norm_eps,
    )
    torch.testing.assert_close(routed_r0 + routed_r1, routed_full, atol=1e-4, rtol=1e-4)

    sh_full = ergo_ops.relu2_dense(
        x,
        full_w["layers.1.feed_forward.shared_up_proj"].transpose(0, 1),
        full_w["layers.1.feed_forward.shared_down_proj"].transpose(0, 1),
    )
    sh_tp = (
        ergo_ops.relu2_dense(x, r0["layers.1.feed_forward.shared_up_proj"], r0["layers.1.feed_forward.shared_down_proj"]).float()
        + ergo_ops.relu2_dense(x, r1["layers.1.feed_forward.shared_up_proj"], r1["layers.1.feed_forward.shared_down_proj"]).float()
    )
    sh_norm_full = ergo_ops.rms_norm(sh_full, full_w["layers.1.feed_forward.shared_expert_output_norm.scale"], cfg.rms_norm_eps)
    sh_norm_tp = ergo_ops.rms_norm(sh_tp, r0["layers.1.feed_forward.shared_expert_output_norm.scale"], cfg.rms_norm_eps)
    torch.testing.assert_close(sh_norm_tp, sh_norm_full, atol=2e-2, rtol=2e-2)

    # 4. Verify output.weight TP=2 all-gather logits match full
    l_full = F.linear(x, full_w["output.weight"])
    l_tp = torch.cat((F.linear(x, r0["output.weight"]), F.linear(x, r1["output.weight"])), dim=-1)
    torch.testing.assert_close(l_tp, l_full, atol=1e-5, rtol=1e-5)


def test_swa_ring_verify_and_commit_wraparound_rollback() -> None:
    """Read-only SWA verify must preserve wrap-around ring slots when tail tokens are rejected."""
    torch.manual_seed(123)
    window = 6
    hq, hkv, d = 4, 2, 16
    scale = d ** -0.5
    total = 16
    q = torch.randn(total, hq, d, dtype=torch.bfloat16)
    k = torch.randn(total, hkv, d, dtype=torch.bfloat16)
    v = torch.randn(total, hkv, d, dtype=torch.bfloat16)

    # Full prefill reference
    kr_ref = torch.zeros(2, window, hkv, d, dtype=torch.bfloat16)
    vr_ref = torch.zeros(2, window, hkv, d, dtype=torch.bfloat16)
    out_ref = ergo_ops.swa_ring_attn(
        q, k, v, kr_ref, vr_ref, torch.tensor([1]), [total], [0], window, scale
    )

    # Prefill 10 tokens (already past wrap-around window=6)
    kr = torch.zeros(2, window, hkv, d, dtype=torch.bfloat16)
    vr = torch.zeros(2, window, hkv, d, dtype=torch.bfloat16)
    ergo_ops.swa_ring_attn(q[:10], k[:10], v[:10], kr, vr, torch.tensor([1]), [10], [0], window, scale)
    kr_before = kr.clone()
    vr_before = vr.clone()

    # Speculative verify of 4 tokens at pos 10..13 with POISONED drafts at indices 1..3
    q_ver = q[10:14].clone().unsqueeze(0)
    k_ver = k[10:14].clone().unsqueeze(0)
    v_ver = v[10:14].clone().unsqueeze(0)
    k_ver[:, 1:].fill_(99.0)
    v_ver[:, 1:].fill_(-99.0)
    out_ver = ergo_ops.swa_ring_verify(
        q_ver, k_ver, v_ver, kr, vr, torch.tensor([1]), torch.tensor([10]), window, scale
    )
    # 1. Verify must NOT mutate k_ring/v_ring (slot 4..7 untouched!)
    assert torch.equal(kr, kr_before)
    assert torch.equal(vr, vr_before)
    # 2. Step 0 output matches exact reference at pos=10
    torch.testing.assert_close(out_ver[0, 0], out_ref[10], atol=1e-2, rtol=1e-2)

    # 3. Reject drafts 1..3: commit only step 0 (commit_steps=[0])
    ergo_ops.swa_ring_commit(
        kr, vr, k_ver, v_ver, torch.tensor([1]), torch.tensor([10]), torch.tensor([0]), window
    )
    # 4. Next verify step at pos 11..14 with TRUE tokens must match out_ref[11:15] (proving wrap-around history uncorrupted!)
    out_ver2 = ergo_ops.swa_ring_verify(
        q[11:15].unsqueeze(0),
        k[11:15].unsqueeze(0),
        v[11:15].unsqueeze(0),
        kr,
        vr,
        torch.tensor([1]),
        torch.tensor([11]),
        window,
        scale,
    )
    torch.testing.assert_close(out_ver2[0], out_ref[11:15], atol=1e-2, rtol=1e-2)


def test_rsinfer_worker_dspark_speculative_exact_greedy_parity(tmp_path: Path) -> None:
    """Full RSInfer Worker with ErgoDSparkRunner (block-draft + VanillaMarkov) matches non-spec greedy decode."""
    import json
    from safetensors.torch import save_file
    from _worker_support import Driver, Worker

    # 1. Build tiny synthetic Ergo + Ergo-dspark checkpoints
    ckpt = tmp_path / "ergo_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(TINY_ERGO_CFG, indent=2))
    recipe = _ergo_recipe()
    weights = recipe.random_tensors(TINY_ERGO_CFG, seed=42)
    save_file(weights, str(ckpt / "model.safetensors"))

    h = TINY_ERGO_CFG["hidden_size"]
    v = TINY_ERGO_CFG["vocab_size"]
    hq = TINY_ERGO_CFG["num_attention_heads"]
    hkv = TINY_ERGO_CFG["num_key_value_heads"]
    hd = TINY_ERGO_CFG["head_dim"]
    inter = 128
    target_layers = [0, 1, 2, 3]
    dspark_cfg = {
        "architectures": ["DSparkDraftModel"],
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": hq,
        "num_key_value_heads": hkv,
        "head_dim": hd,
        "vocab_size": v,
        "draft_vocab_size": v,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-12,
        "sliding_window": 32,
        "block_size": 4,
        "markov_rank": 16,
        "sample_from_anchor": True,
        "dflash_config": {
            "target_layer_ids": target_layers,
            "mask_token_id": 4,
            "block_size": 4,
            "markov_rank": 16,
            "sample_from_anchor": True,
        },
    }
    dspark_dir = tmp_path / "dspark_ckpt"
    dspark_dir.mkdir(parents=True, exist_ok=True)
    (dspark_dir / "config.json").write_text(json.dumps(dspark_cfg, indent=2))

    gen = torch.Generator().manual_seed(99)
    ds_tensors: dict[str, torch.Tensor] = {
        "fc.weight": torch.randn(h, len(target_layers) * h, generator=gen, dtype=torch.bfloat16) * 0.02,
        "hidden_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "markov_head.markov_w1.weight": torch.randn(v, 16, generator=gen, dtype=torch.bfloat16) * 0.02,
        "markov_head.markov_w2.weight": torch.randn(v, 16, generator=gen, dtype=torch.bfloat16) * 0.02,
        "confidence_head.proj.weight": torch.randn(1, h + 16, generator=gen, dtype=torch.bfloat16) * 0.02,
        "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
    }
    for li in range(2):
        p = f"layers.{li}."
        ds_tensors[p + "input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        ds_tensors[p + "post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        ds_tensors[p + "self_attn.q_proj.weight"] = torch.randn(hq * hd, h, generator=gen, dtype=torch.bfloat16) * 0.02
        ds_tensors[p + "self_attn.k_proj.weight"] = torch.randn(hkv * hd, h, generator=gen, dtype=torch.bfloat16) * 0.02
        ds_tensors[p + "self_attn.v_proj.weight"] = torch.randn(hkv * hd, h, generator=gen, dtype=torch.bfloat16) * 0.02
        ds_tensors[p + "self_attn.q_norm.weight"] = torch.ones(hd, dtype=torch.bfloat16)
        ds_tensors[p + "self_attn.k_norm.weight"] = torch.ones(hd, dtype=torch.bfloat16)
        ds_tensors[p + "self_attn.o_proj.weight"] = torch.randn(h, hq * hd, generator=gen, dtype=torch.bfloat16) * 0.02
        ds_tensors[p + "mlp.gate_proj.weight"] = torch.randn(inter, h, generator=gen, dtype=torch.bfloat16) * 0.02
        ds_tensors[p + "mlp.up_proj.weight"] = torch.randn(inter, h, generator=gen, dtype=torch.bfloat16) * 0.02
        ds_tensors[p + "mlp.down_proj.weight"] = torch.randn(h, inter, generator=gen, dtype=torch.bfloat16) * 0.02
    save_file(ds_tensors, str(dspark_dir / "model.safetensors"))

    class ErgoWorker(Worker):
        UNITS = ERGO_WORKER_UNITS
        DEFAULTS: dict[str, Any] = {
            "model.dtype": "bf16",
            "state.kv.page_size": 4,
            "state.kv.pages": 64,
            "state.swa.slots": 8,
            "batch.max_rows": 8,
            "batch.max_context_len": 64,
            "ergo.backend": "reference",
        }

    prompt = [3, 17, 5, 99, 42, 8, 12, 64]
    target_out_len = 12

    # 2. Baseline non-speculative greedy tokens
    w_base = ErgoWorker(TINY_ERGO_CFG, **{"weights.path": str(ckpt)})
    try:
        d_base = Driver(w_base, slot_kind="swa.slots", page_size=w_base.service("state.kv.paged@1").page_size)
        d_base.add(0, prompt)
        d_base.generate([0], target_out_len)
        base_tokens = list(d_base.requests[0].outputs)
    finally:
        w_base.close()

    # 3. Speculative DSpark greedy tokens (crosses SWA window=6 multiple times!)
    from core.contracts.columns import Column, ragged
    from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateOps
    from core.contracts.sampling import SamplingParams

    w_spec = ErgoWorker(
        TINY_ERGO_CFG,
        **{
            "weights.path": str(ckpt),
            "spec.algorithm": "dspark",
            "spec.num_draft_tokens": 4,
            "ergo.dspark_path": str(dspark_dir),
        },
    )
    try:
        ex = w_spec.service("executor@1")
        page_size = w_spec.service("state.kv.paged@1").page_size
        d = 4
        pages = list(range(-(-len(prompt) // page_size)))
        next_page = len(pages)
        epoch = 1

        # Prefill step
        delta0 = RowDelta([AddedRow(0, 100, SamplingParams(temperature=0.0, seed=0))], Column.of("i32", []), True)
        state0 = StateOps(
            [
                StateAssign("kv.paged", Column.of("i32", [0]), *ragged("i32", [pages])),
                StateAssign("swa.slots", Column.of("i32", [0]), *ragged("i32", [[0]])),
            ],
            [],
            [],
        )
        plan0 = BatchPlan(
            Column.of("i32", [0]),
            Column.of("i32", [len(prompt)]),
            Column.of("i32", [0]),
            Column.of("i64", prompt),
            Column.of("u8", [0]),
            "prefill",
            0,
            0,
            next_tokens=Column.of("i64", [-1]),
            prompt_lengths=Column.of("i32", [len(prompt)]),
        )
        res0 = ex.submit(epoch, delta0, plan0, state0).finish()
        spec_tokens: list[int] = [int(t) for t in res0.tokens.values()]
        computed = len(prompt)

        # Verify steps: also force exact oracle drafts on step 2 to exercise accept == 4 multi-token commit!
        step_idx = 0
        multi_accept_seen = False
        while len(spec_tokens) < target_out_len:
            epoch += 1
            step_idx += 1
            if step_idx == 2 and len(spec_tokens) + d - 1 < len(base_tokens):
                # Inject true future tokens into spec.drafts[row1] to verify multi-token acceptance & commit!
                batch_bufs = w_spec.service("worker.batch@1").binding.buffers()
                oracle_drafts = base_tokens[len(spec_tokens) : len(spec_tokens) + d - 1]
                batch_bufs["spec.drafts"][1] = torch.tensor(oracle_drafts, dtype=torch.int64)
            need = -(-(computed + d) // page_size) - len(pages)
            new_pages = list(range(next_page, next_page + max(need, 0)))
            next_page += len(new_pages)
            pages.extend(new_pages)
            assigns = (
                [StateAssign("kv.paged", Column.of("i32", [0]), *ragged("i32", [new_pages]))]
                if new_pages
                else []
            )
            plan_d = BatchPlan(
                Column.of("i32", [0]),
                Column.of("i32", [1]),
                Column.of("i32", [computed]),
                Column.of("i64", []),
                Column.of("u8", [1]),
                "decode",
                0,
                d,
                prompt_lengths=Column.of("i32", [len(prompt)]),
            )
            res_d = ex.submit(epoch, RowDelta([], Column.of("i32", []), False), plan_d, StateOps(assigns, [], [])).finish()
            new_toks = [int(t) for t in res_d.tokens.values()]
            if len(new_toks) > 1:
                multi_accept_seen = True
            spec_tokens.extend(new_toks)
            computed += len(new_toks)
    finally:
        w_spec.close()

    assert multi_accept_seen, "expected multi-token acceptance (accept == 4) on oracle draft step"
    assert spec_tokens[:target_out_len] == base_tokens, f"DSpark mismatch: {spec_tokens[:target_out_len]} != {base_tokens}"


def test_rsinfer_radix_cache_prefix_hit_parity(tmp_path: Path) -> None:
    """Mid-chunk StateTrack snapshot + StateCopy restore must match uncached full prefill bit-for-bit,
    even when plan.draft_tokens > 0 (speculation enabled on scheduler!)."""
    from core.contracts.columns import Column
    from core.contracts.records import StateCopy, StateTrack

    prompt = [3, 17, 5, 99, 42, 8, 12, 64, 7, 23, 11, 19, 25, 31, 44, 55, 66, 77, 88, 91]
    cutoff = 16
    w, d, _ = _make_ergo_worker(tmp_path / "radix", seed=42)
    try:
        # Request 0: full prefill with mid-chunk StateTrack snapshot at cutoff=16 into snapshot slot 5
        r0 = d.add(0, prompt)
        snap_slot = 5
        d.step(
            {0: len(prompt)},
            track=[StateTrack("swa.slots", Column.of("i32", [0]), Column.of("i32", [snap_slot]), Column.of("i32", [cutoff]))],
        )
        d.generate([0], 4)
        t0 = list(r0.outputs)

        # Request 1: shares KV pages for tokens 0..15 and restores SWA ring from snap_slot via StateCopy("before")
        r1 = d.add(1, prompt)
        r1.pages = list(r0.pages[: cutoff // d.page_size])
        r1.computed = cutoff
        restore = StateCopy("swa.slots", "before", Column.of("i32", [snap_slot]), Column.of("i32", [r1.slot]))
        d.step({1: len(prompt) - cutoff}, copies=[restore])
        d.generate([1], 4)
        t1 = list(r1.outputs)
    finally:
        w.close()

    assert t1 == t0, f"Radix cache prefix hit mismatch: {t1} != {t0}"


def test_fused_residual_add_norm_and_moe_residual_add_norm_parity() -> None:
    """Fused residual_add_norm & moe_residual_add_norm match unfused reference ops."""
    torch.manual_seed(123)
    t, h = 7, 64
    res = torch.randn(t, h, dtype=torch.float32)
    branch = torch.randn(t, h, dtype=torch.bfloat16)
    routed = torch.randn(t, h, dtype=torch.float32)
    shared = torch.randn(t, h, dtype=torch.bfloat16)
    sh_w = 1.0 + 0.1 * torch.randn(h, dtype=torch.float32)
    post_w = 1.0 + 0.1 * torch.randn(h, dtype=torch.float32)
    scale = -1.0 + 0.5 * torch.randn(h, dtype=torch.float32)
    next_w = 1.0 + 0.1 * torch.randn(h, dtype=torch.float32)

    r_ref = ergo_ops.residual_add(res, branch, post_w, scale, 1e-12)
    n_ref = ergo_ops.rms_norm(r_ref, next_w, 1e-12, out_dtype=torch.bfloat16)
    r_fus, n_fus = ergo_ops.residual_add_norm(res, branch, post_w, scale, next_w, 1e-12)
    torch.testing.assert_close(r_fus, r_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(n_fus, n_ref, atol=1e-6, rtol=1e-6)

    sh_n = ergo_ops.rms_norm(shared, sh_w, 1e-12, out_dtype=torch.float32)
    mr_ref = ergo_ops.residual_add(res, routed + sh_n, post_w, scale, 1e-12)
    mn_ref = ergo_ops.rms_norm(mr_ref, next_w, 1e-12, out_dtype=torch.bfloat16)
    mr_fus, mn_fus = ergo_ops.moe_residual_add_norm(res, routed, shared, sh_w, post_w, scale, next_w, 1e-12)
    torch.testing.assert_close(mr_fus, mr_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mn_fus, mn_ref, atol=1e-6, rtol=1e-6)


def test_dspark_paged_kv_radix_prefix_sharing_parity() -> None:
    """Radix-cached paged DSpark KV store + block attn matches contiguous ring buffer AND shares prefix pages."""
    torch.manual_seed(321)
    cfg = ErgoConfig.from_hf(TINY_ERGO_CFG)
    decls = cfg.states(page_size=4, tp_size=1, kv_dtype="bf16", num_dspark_layers=2)
    kv_layer_ids = [d.layer for d in decls if d.kind == "kv.paged"]
    assert kv_layer_ids == [3, 4, 5], f"Expected global layer 3 + DSpark layers 4,5; got {kv_layer_ids}"

    d_steps, q_len, hq, hkv, hd = 8, 4, 4, 2, 16
    k_pool = torch.zeros((64, hkv, hd), dtype=torch.bfloat16)
    v_pool = torch.zeros((64, hkv, hd), dtype=torch.bfloat16)
    k_ring = torch.zeros((4, 64, hkv, hd), dtype=torch.bfloat16)
    v_ring = torch.zeros((4, 64, hkv, hd), dtype=torch.bfloat16)

    # Row 1 has slots [4..15], Row 2 shares cached prefix [4..11] + new tail [16..19]
    req_to_token = torch.zeros((4, 32), dtype=torch.int32)
    req_to_token[1, :12] = torch.arange(4, 16, dtype=torch.int32)
    req_to_token[2, :8] = torch.arange(4, 12, dtype=torch.int32)
    req_to_token[2, 8:12] = torch.arange(16, 20, dtype=torch.int32)

    k_norm_w = 1.0 + 0.1 * torch.randn(hd, dtype=torch.float32)
    cos = torch.randn(64, hd // 2, dtype=torch.float32)
    sin = torch.randn(64, hd // 2, dtype=torch.float32)

    # Store 8-token prefix into Row 1 paged KV AND Row 2 ring (simulating full uncached reference)
    k_pre = torch.randn(1, d_steps, hkv, hd, dtype=torch.bfloat16)
    v_pre = torch.randn(1, d_steps, hkv, hd, dtype=torch.bfloat16)
    ergo_ops.dspark_store_paged_kv(
        k_pre, v_pre, k_pool, v_pool, req_to_token, k_norm_w, cos, sin,
        torch.tensor([1]), torch.tensor([0]), torch.tensor([8]), eps=1e-12,
    )
    ergo_ops.dspark_store_kv(
        k_pre, v_pre, k_ring, v_ring, k_norm_w, cos, sin,
        torch.tensor([2]), torch.tensor([0]), torch.tensor([8]), eps=1e-12,
    )

    # Row 2 ONLY stores 4-token tail (8..11) on top of Radix-shared prefix [0..7]!
    k_tail = torch.randn(1, 4, hkv, hd, dtype=torch.bfloat16)
    v_tail = torch.randn(1, 4, hkv, hd, dtype=torch.bfloat16)
    ergo_ops.dspark_store_paged_kv(
        k_tail, v_tail, k_pool, v_pool, req_to_token, k_norm_w, cos, sin,
        torch.tensor([2]), torch.tensor([8]), torch.tensor([4]), eps=1e-12,
    )
    ergo_ops.dspark_store_kv(
        k_tail, v_tail, k_ring, v_ring, k_norm_w, cos, sin,
        torch.tensor([2]), torch.tensor([8]), torch.tensor([4]), eps=1e-12,
    )

    q = torch.randn(1, q_len, hq, hd, dtype=torch.bfloat16)
    kb = torch.randn(1, q_len, hkv, hd, dtype=torch.bfloat16)
    vb = torch.randn(1, q_len, hkv, hd, dtype=torch.bfloat16)
    out_paged = ergo_ops.dspark_paged_block_attn(
        q, kb, vb, k_pool, v_pool, req_to_token, torch.tensor([2]), torch.tensor([12]), window=32, scale=hd ** -0.5
    )
    out_ring = ergo_ops.dspark_block_attn(
        q, kb, vb, k_ring, v_ring, torch.tensor([2]), torch.tensor([0]), torch.tensor([12]), scale=hd ** -0.5
    )
    torch.testing.assert_close(out_paged, out_ring, atol=1e-4, rtol=1e-4)

    # Causal mode: query s attends to full history [0..12) plus self-block [0..s] (never leaks j > s)
    out_paged_c = ergo_ops.dspark_paged_block_attn(
        q, kb, vb, k_pool, v_pool, req_to_token, torch.tensor([2]), torch.tensor([12]),
        window=32, scale=hd ** -0.5, causal=True,
    )
    out_ring_c = ergo_ops.dspark_block_attn(
        q, kb, vb, k_ring, v_ring, torch.tensor([2]), torch.tensor([0]), torch.tensor([12]),
        scale=hd ** -0.5, causal=True,
    )
    torch.testing.assert_close(out_paged_c, out_ring_c, atol=1e-4, rtol=1e-4)
    # Perturbing future block tokens (j >= 1) must not affect causal query s == 0
    kb_pert = kb.clone()
    vb_pert = vb.clone()
    kb_pert[:, 1:] = 9.0
    vb_pert[:, 1:] = -9.0
    out_paged_c_pert = ergo_ops.dspark_paged_block_attn(
        q, kb_pert, vb_pert, k_pool, v_pool, req_to_token, torch.tensor([2]), torch.tensor([12]),
        window=32, scale=hd ** -0.5, causal=True,
    )
    torch.testing.assert_close(out_paged_c_pert[:, 0], out_paged_c[:, 0], atol=1e-5, rtol=1e-5)


def test_reference_superops_parity() -> None:
    """Reference fused super-ops (swa_qkv_verify, global_nope_verify, residual_add_norm_mxfp8, commit_all, markov_step)."""
    torch.manual_seed(99)
    b, d_steps, hq, hkv, hd, window = 2, 4, 4, 2, 16, 8
    q_dim, kv_dim = hq * hd, hkv * hd
    qkv = torch.randn(b * d_steps, q_dim + 2 * kv_dim, dtype=torch.bfloat16)
    qn_w = 1.0 + 0.1 * torch.randn(hd, dtype=torch.float32)
    kn_w = 1.0 + 0.1 * torch.randn(hd, dtype=torch.float32)
    cos_t = torch.randn(64, hd // 2, dtype=torch.float32)
    sin_t = torch.randn(64, hd // 2, dtype=torch.float32)
    k_ring = torch.randn(4, window, hkv, hd, dtype=torch.bfloat16)
    v_ring = torch.randn(4, window, hkv, hd, dtype=torch.bfloat16)
    slot_ids = torch.tensor([1, 2], dtype=torch.int64)
    pos_ids = torch.tensor([5, 10], dtype=torch.int64)
    cand_k = torch.zeros(b, d_steps, hkv, hd, dtype=torch.bfloat16)
    cand_v = torch.zeros(b, d_steps, hkv, hd, dtype=torch.bfloat16)

    out_swa = ergo_ops.swa_qkv_verify(
        qkv, qn_w, kn_w, cos_t, sin_t, k_ring, v_ring, slot_ids, pos_ids,
        cand_k, cand_v, d_steps, hq, hkv, hd, window=window,
    )
    assert out_swa.shape == (b * d_steps, q_dim)

    kr2 = k_ring.clone()
    vr2 = v_ring.clone()
    commit_steps = torch.tensor([2, 1], dtype=torch.int64)
    ergo_ops.swa_ring_commit_all([k_ring], [v_ring], [cand_k], [cand_v], slot_ids, pos_ids, commit_steps, window)
    ergo_ops.swa_ring_commit(kr2, vr2, cand_k, cand_v, slot_ids, pos_ids, commit_steps, window)
    assert torch.equal(k_ring, kr2) and torch.equal(v_ring, vr2)

    k_pool = torch.randn(64, hkv, hd, dtype=torch.bfloat16)
    v_pool = torch.randn(64, hkv, hd, dtype=torch.bfloat16)
    r2t = torch.zeros(4, 32, dtype=torch.int32)
    r2t[1, :20] = torch.arange(1, 21, dtype=torch.int32)
    r2t[2, :20] = torch.arange(21, 41, dtype=torch.int32)
    out_glob = ergo_ops.global_nope_verify(
        qkv, qn_w, kn_w, k_pool, v_pool, r2t, torch.tensor([1, 2]), pos_ids, d_steps, hq, hkv, hd
    )
    assert out_glob.shape == (b * d_steps, q_dim)

    res = torch.randn(4, 32, dtype=torch.float32)
    br = torch.randn(4, 32, dtype=torch.bfloat16)
    pw = torch.ones(32, dtype=torch.float32)
    sc = torch.zeros(32, dtype=torch.float32)
    nw = torch.ones(32, dtype=torch.float32)
    r1, x1 = ergo_ops.residual_add_norm(res, br, pw, sc, nw)
    r2, x2, xq, xsf = ergo_ops.residual_add_norm_mxfp8(res, br, pw, sc, nw)
    assert xq is None and xsf is None
    torch.testing.assert_close(r1, r2)
    torch.testing.assert_close(x1, x2)

    base = torch.randn(2, 64, dtype=torch.bfloat16)
    emb = torch.randn(2, 16, dtype=torch.bfloat16)
    w2 = torch.randn(64, 16, dtype=torch.bfloat16)
    vals, gidx = ergo_ops.dspark_markov_step(base, emb, w2, lm_head_offset=128)
    ref_v, ref_i = (base + F.linear(emb, w2)).max(dim=-1)
    torch.testing.assert_close(vals, ref_v.float())
    assert torch.equal(gidx, (ref_i + 128).to(torch.int32))





