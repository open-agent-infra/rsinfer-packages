# HiCache (`hicache`)

Worker-side hierarchical prefix cache tier (L2 host memory + optional L3 Mooncake Store), providing `state.host_cache@1`.

## Architecture

- Unit: `state.host_cache` (`kind = "state"`, `process = ["worker"]`, provides `state.host_cache@1`).
- Depends only on `state.weights@1` (and optional `proc.streams@1`), so hot-reloading models, layers, kernels, plans, executors, or the scheduler preserves host-cached KV pages, recurrent slot states, and Mooncake client connections.
- `executors.pytorch` optionally consumes `state.host_cache@1` and attaches the model's `StateStore` instances via `attach_stores(...)`.
- Controlled via `core.state.alloc` startup config (`hicache.capacity_bytes`, `hicache.storage`, `hicache.namespace`) and worker-side tuning keys (`hicache.direct_slot_ratio`, `hicache.io_threads`, `hicache.mooncake_*`).
