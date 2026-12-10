"""Amazon Ergo (``ErgoForCausalLM``) deploy recipe: worker units, TP=EP config keys,
and random-weight MXFP4 checkpoint generator for tests.
"""

from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from deploy.models.hf import TOKENIZER_FILES, cut, read_config

NAME = "ergo"
SERVED_NAME = "Amazon-Ergo-MXFP4"
PAGE_SIZE = 16
ARCHITECTURES = frozenset({"ErgoForCausalLM"})
MODEL_TYPES = frozenset({"ergo"})
WORKER_ONLY = frozenset({
    "models.ergo",
    "layers.ergo",
    "layers.attn",
    "state.swa_slots",
    "kernels.ergo",
    "kernels.ergo_gpu",
    "kernels.flashinfer",
    "kernels.triton",
    "kernels.cuda",
    "kernels.torch_graph",
})
WORKER_ENV = {"CUDA_SCALE_LAUNCH_QUEUES": "4x"}


def matches(cfg: dict[str, Any]) -> bool:
    return bool(ARCHITECTURES & set(cfg.get("architectures") or [])) or cfg.get("model_type") in MODEL_TYPES


def add_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--ergo-backend",
        default="auto",
        help="ergo.backend: Ergo layer kernels (auto, reference)",
    )
    group.add_argument(
        "--draft-model",
        default="",
        help="ergo.dspark_path: local path to Amazon Ergo-dspark draft checkpoint",
    )


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    """Config keys for Ergo units (``cfg`` already truncated to ``--layers`` if requested)."""
    import msgspec

    from models.ergo_config import ErgoConfig

    if args.dummy:
        raise SystemExit(
            "Ergo takes no dummy weights (routed MoE matrices are MXFP4 packed bytes): write random ones with "
            "`rsinfer checkpoint --config <model dir> [--layers N] --out <dir>` and serve that directory"
        )
    c = ErgoConfig.from_hf(cfg)
    ranks = len(args.rank_gpus)
    dspark_path = str(getattr(args, "draft_model", "") or "")
    spec_algo = str(getattr(args, "speculative_algorithm", "") or "")
    num_dspark_layers = 0
    if dspark_path and spec_algo:
        dspark_cfg = Path(dspark_path) / "config.json"
        if dspark_cfg.is_file():
            num_dspark_layers = int(json.loads(dspark_cfg.read_text()).get("num_hidden_layers", 5))
    decls = c.states(
        page_size=args.page_size,
        tp_size=ranks,
        kv_dtype=args.kv_dtype or "auto",
        num_dspark_layers=num_dspark_layers,
    )
    comm: dict[str, Any] = {}
    if ranks > 1:
        meet = args.run.resolve() / "comm"
        meet.mkdir(parents=True, exist_ok=True)
        own_cards = args.device == "cuda" and len(set(args.rank_gpus)) == ranks
        comm = {
            "comm.size": ranks,
            "comm.rendezvous": f"file://{meet / uuid.uuid4().hex}",
            "comm.device_backend": "nccl" if own_cards else "gloo",
            "sched.domains": 1,
        }
    return {
        "alloc.states": msgspec.json.decode(msgspec.json.encode(decls)),
        "model.dtype": "bf16",
        "ergo.backend": getattr(args, "ergo_backend", "auto"),
        "ergo.dspark_path": getattr(args, "draft_model", ""),
        "state.swa.cuda_copy": args.device == "cuda",
        **({"alloc.radix_cache": False} if not any(d.kind == "kv.paged" for d in decls) else {}),
        **comm,
        **({"model.hf_config": cfg} if args.layers else {"model.path": str(model)}),
    }


def random_tensors(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Generate random weights in exact ``Amazon-FMR/Ergo`` safetensors layout (BF16/F32/MXFP4 U8)."""
    import torch

    from kernels import ergo_formats as formats
    from models.ergo_config import ErgoConfig

    c = ErgoConfig.from_hf(cfg)
    c.check(1)
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    h = c.hidden_size
    q_dim = c.num_attention_heads * c.head_dim
    kv_dim = c.num_key_value_heads * c.head_dim

    def mat(n: int, k: int) -> torch.Tensor:
        return torch.randn(n, k, generator=g) * (k ** -0.5)

    def vec(n: int, mean: float = 1.0, std: float = 0.05) -> torch.Tensor:
        return (mean + std * torch.randn(n, generator=g)).to(torch.float32)

    out["tok_embeddings.weight"] = (torch.randn(c.vocab_size, h, generator=g) * 0.1).to(torch.float32)
    out["norm.weight"] = vec(h)
    if not c.tie_word_embeddings:
        out["output.weight"] = mat(c.vocab_size, h).to(torch.bfloat16)

    for i in range(c.num_hidden_layers):
        p = f"layers.{i}."
        out[p + "attention_norm.weight"] = vec(h)
        out[p + "attention.wqkv.weight"] = mat(q_dim + 2 * kv_dim, h).to(torch.bfloat16)
        out[p + "attention.q_norm.weight"] = vec(c.head_dim)
        out[p + "attention.k_norm.weight"] = vec(c.head_dim)
        out[p + "attention.wo.weight"] = mat(h, q_dim).to(torch.bfloat16)
        out[p + "post_attention_norm.weight"] = vec(h)
        out[p + "post_attention_residual.scale"] = vec(h, mean=-1.0, std=0.5)
        out[p + "ffn_norm.weight"] = vec(h)
        out[p + "post_ffn_norm.weight"] = vec(h)
        out[p + "post_ffn_residual.scale"] = vec(h, mean=-1.0, std=0.5)

        if not c.is_moe(i):
            out[p + "feed_forward.up.weight"] = mat(c.first_dense_intermediate_size, h).to(torch.bfloat16)
            out[p + "feed_forward.down.weight"] = mat(h, c.first_dense_intermediate_size).to(torch.bfloat16)
        else:
            mi = c.moe_intermediate_size
            out[p + "feed_forward.gate_kernel"] = mat(h, c.num_experts).to(torch.bfloat16)
            out[p + "feed_forward.router_bias"] = (0.05 * torch.randn(c.num_experts, generator=g)).to(torch.float32)
            up_w, up_s = formats.quantize_mxfp4(
                torch.randn(c.num_experts, mi, h, generator=g) * (h ** -0.5),
                block=c.mxfp4_block_size,
            )
            dn_w, dn_s = formats.quantize_mxfp4(
                torch.randn(c.num_experts, h, mi, generator=g) * (mi ** -0.5),
                block=c.mxfp4_block_size,
            )
            out[p + "feed_forward.up_proj"] = up_w
            out[p + "feed_forward.up_proj_scale"] = up_s
            out[p + "feed_forward.down_proj"] = dn_w
            out[p + "feed_forward.down_proj_scale"] = dn_s
            out[p + "feed_forward.expert_output_norm.scale"] = (
                1.0 + 0.05 * torch.randn(c.num_experts, h, generator=g)
            ).to(torch.float32)
            # Published checkpoint stores shared_up_proj [H, I] and shared_down_proj [I, H] transposed
            out[p + "feed_forward.shared_up_proj"] = mat(h, c.shared_intermediate_size).to(torch.bfloat16)
            out[p + "feed_forward.shared_down_proj"] = mat(c.shared_intermediate_size, h).to(torch.bfloat16)
            out[p + "feed_forward.shared_expert_output_norm.scale"] = vec(h)
    return out


def write_checkpoint(
    config_dir: Path,
    out: Path,
    layers: int | None = None,
    seed: int = 0,
    tokenizer_dir: Path | None = None,
) -> Path:
    """Write a random-weight Ergo checkpoint directory in exact safetensors layout."""
    from safetensors.torch import save_file

    raw_cfg = read_config(config_dir)
    cfg = cut(raw_cfg, layers) if layers else raw_cfg
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    tok = (tokenizer_dir or config_dir).resolve()
    for name in TOKENIZER_FILES:
        src = tok / name
        if src.is_file() and tok != out.resolve():
            shutil.copy2(src, out / name)
    save_file(random_tensors(cfg, seed), str(out / "model.safetensors"))
    return out


def checkpoint(args: argparse.Namespace) -> int:
    """CLI entry point for ``rsinfer checkpoint --workspace <ws> --config <dir> --out <dir>``."""
    import sys

    out = write_checkpoint(
        args.config.resolve(),
        args.out.resolve(),
        layers=getattr(args, "layers", 0) or None,
        seed=int(getattr(args, "seed", 0)),
        tokenizer_dir=getattr(args, "tokenizer", None),
    )
    size_mib = (out / "model.safetensors").stat().st_size / (2**20)
    print(f"{out}: {size_mib:.1f} MiB of random Ergo MXFP4 weights", file=sys.stderr)
    return 0
