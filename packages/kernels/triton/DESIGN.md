# kernels-triton Package Design

Provides Triton implementations registered into `kernels.catalog@1` for:
- Fused GDN gating, causal conv1d, chunked/recurrent GDN update, and mamba state tracking
- Fused QK RMSNorm + RoPE + gate
- KV page index preparation & EAGLE speculative post-accept

**Adapting to a new SM architecture**:
1. Update `units/kernels/triton/arch.py` and autotune configs for the new SM warp/shared-memory parameters.
2. Add the target arch to `[compat] archs` in `package.toml`.
3. Verify numerical parity against `kernels-reference` via `rsinfer pkg verify`.
