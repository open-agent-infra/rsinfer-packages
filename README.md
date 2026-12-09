# RSInfer Public Packages

Official open-source package catalog for [RSInfer](https://github.com/open-agent-infra/RSInfer).

Each package under `packages/` is a self-contained bundle (`package.toml`, `units/`, optional `recipe.py`, and bundled `tests/`) that installs cleanly onto a bare-core RSInfer engine workspace via `rsinfer pkg install`.

## Included Packages (20)

| Category | Packages |
| --- | --- |
| **Models (2)** | `qwen38`, `ds1017` |
| **Features (1)** | `hicache` (worker L2 CPU host prefix cache + Mooncake L3 store) |
| **States (4)** | `state-kv-paged`, `state-gdn-slots`, `state-swa-slots`, `state-expert-placement` |
| **Layers (2)** | `layers-common`, `layers-std` |
| **Policies (3)** | `policy-fcfs`, `policy-prefill-first`, `policy-eplb` |
| **Kernels (8)** | `kernels-reference`, `kernels-cuda`, `kernels-triton`, `kernels-flashinfer`, `kernels-torch-graph`, `kernels-ds1017`, `kernels-tilelang`, `kernels-deepinfer` |

## Usage

### Install directly from a local checkout

```sh
# From an RSInfer checkout:
deploy/bin/rsinfer pkg install qwen38 -w ./ws --registry /path/to/rsinfer-packages/packages
deploy/bin/rsinfer pkg verify -w ./ws --pyright --pytest
```

### Build and serve a static HTTP registry (GitHub Pages / CDN compatible)

```sh
# Self-contained static site (v1/index.json + tarballs + Web UI):
deploy/bin/rsinfer pkg build-static /path/to/rsinfer-packages/packages \
  --out ./_site \
  --public-url https://open-agent-infra.github.io/rsinfer-packages

# Preview locally:
python3 -m http.server 8900 --directory ./_site

# Install from the HTTP registry:
RSINFER_REGISTRY=http://127.0.0.1:8900 deploy/bin/rsinfer pkg install qwen38 hicache -w ./ws
deploy/bin/rsinfer pkg verify -w ./ws --pytest
```

### Multi-registry layering (private + public fallback)

```sh
# Private registry first, public GitHub Pages registry second:
rsinfer pkg config set-registry http://your-internal-registry:8900
rsinfer pkg config add-registry https://open-agent-infra.github.io/rsinfer-packages
```
