# kernels-tilelang Package Design

Registers TileLang sparse attention and compressed-KV kernels into `kernels.catalog@1` for DS1017.

**Adapting to a new SM architecture**:
1. Inspect `units/kernels/tilelang/kernel.py` and `ops.py` for arch-specific shared-memory/WGMMA/TCGEN05 tile parameters.
2. Add the target arch to `[compat] archs` in `package.toml`.
3. Validate parity against `kernels-ds1017` reference kernels.
