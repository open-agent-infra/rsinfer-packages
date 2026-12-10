# Amazon Ergo (`packages/models/ergo`)

Modular RSInfer package for **Amazon Ergo** (`ErgoForCausalLM`, 64 layers, `H=8192`, `V=262144`):

- **Hybrid Attention (3:1)**:
  - 48 local SWA-512 layers (`(layer_id + 1) % 4 != 0`): per-head FP32 QK-norm (`eps=1e-12`) + Interleaved adjacent-pair RoPE (`theta=1e6`, FP64 table), stored in `state.swa.slots@1` ring buffers.
  - 16 global NoPE layers (`(layer_id + 1) % 4 == 0`, i.e. `layer_id % 4 == 3`): per-head FP32 QK-norm (`eps=1e-12`), no RoPE, delegated to `layers.attn@1` over `state.kv.paged@1` (inheriting FlashInfer PagedAttention, Radix Cache, HiCache, and CUDA Graphs).
- **FP32 Residual Stream & Sandwich Norm**:
  - `tok_embeddings.weight` is FP32, keeping the residual stream in FP32 across all 64 layers.
  - Every sublayer applies `pre_norm(F32, 1e-12) -> BF16 sublayer -> post_norm(F32, 1e-12) * beta + alpha * residual(F32)` with precomputed `ErgoResidual` `(alpha, beta)`.
- **FFN / MoE (TP=EP)**:
  - Layer 0: Dense non-gated `ReLU^2` (`I=32768`), TP-sharded.
  - Layers 1..63: 256×8 MXFP4 routed experts (`I=4096`, `ReLU^2`, per-expert output RMSNorm before top-k weighting) + BF16 shared expert (`I=8192`, `ReLU^2`, shared output RMSNorm).
  - Under TP=EP (`comm.size > 1`), routed partial sum and shared partial sum are combined into a single stacked `[2, T, H]` AllReduce so `shared_expert_output_norm` runs on exact full sums without an extra collective.
