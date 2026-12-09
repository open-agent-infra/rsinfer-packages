# Contributing to RSInfer Public Packages

[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING_zh.md)

Thank you for contributing models, kernels, states, layers, scheduling policies, or optional features to the official [RSInfer](https://github.com/open-agent-infra/RSInfer) package catalog!

## Trust Model & Publishing Paths

RSInfer uses a two-tier package trust model (similar to Homebrew Core / Conda-forge + third-party registries):

1. **Official Curated Registry (`open-agent-infra/rsinfer-packages`)**
   - Published automatically as a read-only static registry at `https://open-agent-infra.github.io/rsinfer-packages` by GitHub Actions upon merge to `main`.
   - External contributors submit packages via **Pull Request**; direct pushes to `main` are restricted to repository maintainers and protected by branch rules + required CI gates.
   - **Published versions are strictly immutable.** Once `(name, version, variant)` is published, its tarball digest can never be overwritten—every modification to an existing package must bump `[package].version` in `package.toml`.
2. **Self-Hosted / Third-Party Registries (Open & Decentralized)**
   - Anyone can host their own static registry (`rsinfer pkg build-static`) on GitHub Pages/S3 or run an authenticated HTTP server (`rsinfer pkg serve-registry --auth-token ...`).
   - Users opt in explicitly via `rsinfer pkg config add-registry <url>` or install local directories directly (`rsinfer pkg install ./my-pkg -w ./ws`).

## Pull Request Checklist

Before opening a PR, verify your package locally against a bare-core `RSInfer` (`master`) checkout:

1. **Package Layout** — Place your package under `packages/<category>/<name>/` containing:
   - `package.toml` with valid semver (`[package].version`), accurate `[compat]`, `[provides]`, `[requires]`, `[recommends]`, and `[verify].pytest`.
   - `units/` overlay targeting `<workspace>/engine/` (**never** touching `engine/core/`, `engine/unit/`, or `engine/framework.toml`).
   - Optional `recipe.py` (recommended for `category = "model"` packages to provide CLI `serve`/`checkpoint` integration).
   - Self-contained `tests/` runnable in an isolated workspace via `rsinfer pkg verify -w ./ws --pytest`.
2. **Version Bump (Immutability)** — If modifying any existing package, bump `[package].version` in `package.toml` (e.g. `0.1.0` -> `0.1.1` or `0.2.0`). Modifying an existing version fails the CI immutability check.
3. **Local Verification** — Run:
   ```sh
   # From a bare-core RSInfer checkout:
   ./deploy/bin/rsinfer pkg install <your-pkg> -w /tmp/ws-test --registry /path/to/rsinfer-packages/packages --mode copy
   ./deploy/bin/rsinfer pkg verify -w /tmp/ws-test --pyright --pytest
   ```
4. **Security & Hygiene**:
   - No outbound HTTP/network clients (`urllib`, `http`, `requests`, `httpx`, `aiohttp`) or dynamic code/shell execution (`eval`, `exec`, `__import__`, `os.system`, `os.popen`, `os.exec*`, `os.spawn*`) in runtime units.
   - No symlinks anywhere inside packages, no hardcoded credentials/tokens/private keys, and retain upstream `LICENSE.*` files for any adapted third-party code.

## Automated CI Gates (`verify-packages`)

Every PR automatically runs `.github/workflows/verify-pr.yml` with read-only permissions:

1. **Manifest & Boundary Safety** — Schema validation, core-path protection, symlink rejection, duplicate release detection, and deterministic tarball packing.
2. **Version Immutability** — Compares canonical package digests and full archived tar contents (including `tests/`, `DESIGN.md`, `LICENSE*`, and file modes) against both `origin/main` and the live published `v1/index.json`.
3. **Static Security & Hygiene Audit** — Blocks high-risk runtime imports/calls and credential/secret patterns; posts low-level primitive notices (`subprocess`, `socket`, `ctypes`, `pickle`, `marshal`, `base64`, non-literal `import_module`) to the GitHub Actions Job Step Summary for human review.
4. **Bare-Core Integration (100% Variant Coverage)** — Installs and verifies every package variant in the catalog (models, features, and standalone policies/kernels/states/layers) onto bare-core `RSInfer` (`master`) via `pkg verify --pyright --pytest` (Gates 0–3).
5. **Static Registry Build Dry-Run** — Verifies the full catalog packs cleanly into `v1/index.json`.
