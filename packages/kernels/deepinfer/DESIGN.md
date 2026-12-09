# kernels-deepinfer Package Design

Integrates DeepInfer SM100 FP4/FP8 megakernels, fused EP MoE dispatch/combine, and NVLink Engram gather into RSInfer's `kernels.catalog@1`.

**Key Files**:
- `units/kernels/deepinfer/unit.py`: Registers DS1017 op solutions into `kernels.catalog@1`.
- `units/kernels/deepinfer/mega.py`: Fused MoE megakernel and NVLink symmetric Engram buffer management.
- `units/kernels/deepinfer/ops.py` & `sampling.py`: DeepInfer op wrappers and GPU sampling.

**Adapting to a new SM architecture (e.g. `sm103`)**:
1. Check `deepinfer` backend ABI / TMA / tcgen05 instructions and tile sizes in `mega.py` and `ops.py`.
2. Update `[compat] archs` in `package.toml`.
3. Run Gate 0–4 verification against `kernels-ds1017` reference outputs.
