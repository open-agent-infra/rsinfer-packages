"""CI verification and supply-chain security gate for ``rsinfer-packages``.

Runs five checks on every PR and push:
1. Manifest, layout, symlink rejection, duplicate variant detection, and deterministic
   tarball packing for every package.
2. Version immutability against both the published live index and the git base ref:
   changing any archived file (including ``tests/``, ``DESIGN.md``, ``LICENSE*``, or
   file modes) without bumping ``[package].version`` fails CI.
3. Static security and hygiene audit (blocks HTTP/network client imports, dynamic
   ``eval``/``exec``/``__import__``/``os.system``/``os.exec*``/``os.spawn*`` calls,
   blocked literal ``importlib.import_module`` targets, and credential/secret patterns;
   surfaces low-level primitives in runtime code for human reviewer inspection).
4. Bare-core integration verification (``pkg install`` + ``pkg verify`` with optional
   ``--pyright`` and ``--pytest``) achieving 100% variant coverage across every package
   in the catalog (models, features, and standalone/multi-variant catch-all scenarios).
5. Static registry build dry-run (verifying deterministic catalog serialization into
   ``v1/index.json`` and tarball emission with zero errors).
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BLOCKED_RUNTIME_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
    }
)
BLOCKED_RUNTIME_BUILTINS: frozenset[str] = frozenset({"eval", "exec", "__import__"})
BLOCKED_RUNTIME_OS_CALLS: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "posix_spawn",
        "posix_spawnp",
    }
)
REVIEW_NOTICE_IMPORTS: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "pickle",
        "marshal",
        "base64",
    }
)
SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("credential path (~/.ssh)", re.compile(r"~/\.ssh|/\.ssh/")),
    ("credential path (~/.aws)", re.compile(r"~/\.aws|/\.aws/")),
    ("credential path (~/.netrc)", re.compile(r"~/\.netrc|/\.netrc\b")),
    ("system shadow file", re.compile(r"/etc/shadow\b")),
    ("registry token env", re.compile(r"\bRSINFER_REGISTRY_TOKEN\b")),
    ("GitHub token env", re.compile(r"\b(?:GITHUB_TOKEN|GH_TOKEN)\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key header", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
)
TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py", ".pyi", ".toml", ".md", ".txt", ".sh", ".json", ".yaml", ".yml",
        ".cfg", ".ini", ".cu", ".cuh", ".cpp", ".hpp", ".h",
    }
)
MAX_SCAN_TEXT_BYTES = 1024 * 1024


@dataclass
class AuditReport:
    errors: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    scenarios: list[tuple[str, bool, str]] = field(default_factory=list)
    packages_checked: int = 0
    releases_packed: int = 0
    variants_integrated: int = 0


def _ensure_rsinfer_on_path(rsinfer_repo: Path) -> None:
    repo = rsinfer_repo.resolve()
    for p in (str(repo / "engine"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _tar_content_sha256(tar_gz_bytes: bytes) -> str:
    """Canonical SHA-256 of the uncompressed tar stream (covers all files, tests, and modes)."""
    return hashlib.sha256(gzip.decompress(tar_gz_bytes)).hexdigest()


def _discover_package_tomls(packages_dir: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(packages_dir.rglob("package.toml")):
        rel_parts = p.relative_to(packages_dir).parts
        if any(part == "__pycache__" or part.startswith(".") for part in rel_parts):
            continue
        out.append(p)
    return out


def _check_no_symlinks(pkg_root: Path) -> list[str]:
    errors: list[str] = []
    for entry in pkg_root.rglob("*"):
        if entry.is_symlink():
            errors.append(f"{pkg_root.name}: forbidden symlink {entry.relative_to(pkg_root)}")
    return errors


def _load_baseline_from_index(index_path: Path) -> dict[tuple[str, str, str], tuple[str, str, str]]:
    """Map ``(name, version, variant_key) -> (content_digest, sha256, tar_sha256)`` from an index."""
    data = json.loads(index_path.read_text(encoding="utf-8"))
    base_dir = index_path.resolve().parent.parent if index_path.parent.name == "v1" else index_path.resolve().parent
    out: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for name, recs in (data.get("packages") or {}).items():
        if not isinstance(recs, list):
            continue
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            key = (str(name), str(rec.get("version") or ""), str(rec.get("variant_key") or ""))
            tar_sha = ""
            art_path = str(rec.get("artifact_path") or "").strip()
            if art_path and not art_path.lower().startswith(("http://", "https://")):
                cand = (base_dir / art_path.lstrip("/")).resolve()
                if cand.is_relative_to(base_dir) and cand.is_file():
                    tar_sha = _tar_content_sha256(cand.read_bytes())
            out[key] = (str(rec.get("content_digest") or ""), str(rec.get("sha256") or ""), tar_sha)
    return out


def _load_baseline_from_git(
    packages_dir: Path, base_ref: str
) -> dict[tuple[str, str, str], tuple[str, str, str]]:
    """Extract ``packages_dir`` from ``base_ref`` via ``git archive``; fails closed on bad ref."""
    from deploy.pkg.manifest import discover_variants
    from deploy.pkg.registry import pack_package
    from deploy.pkg.registry_server import make_variant_key

    top_proc = subprocess.run(
        ["git", "-C", str(packages_dir), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if top_proc.returncode != 0:
        raise RuntimeError(f"cannot determine git repository root for {packages_dir}: {top_proc.stderr.strip()}")
    repo_root = Path(top_proc.stdout.strip()).resolve()
    rel_pkgs = packages_dir.resolve().relative_to(repo_root).as_posix()

    check = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode != 0:
        raise RuntimeError(
            f"--base-ref {base_ref!r} could not be resolved in {repo_root} "
            f"(ensure fetch-depth: 0 in CI): {check.stderr.strip()}"
        )

    exists_at_base = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{base_ref}:{rel_pkgs}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if exists_at_base.returncode != 0:
        return {}

    with tempfile.TemporaryDirectory(prefix="rsinfer-base-ref-") as tmp:
        tmp_path = Path(tmp)
        tar_path = tmp_path / "base.tar"
        arch = subprocess.run(
            ["git", "-C", str(repo_root), "archive", "--format=tar", "-o", str(tar_path), base_ref, rel_pkgs],
            capture_output=True,
            text=True,
            check=False,
        )
        if arch.returncode != 0 or not tar_path.is_file():
            raise RuntimeError(f"git archive failed for {base_ref}:{rel_pkgs}: {arch.stderr.strip()}")
        extract_dir = tmp_path / "tree"
        extract_dir.mkdir()
        with tarfile.open(tar_path, "r:") as tf:
            tf.extractall(extract_dir, filter="data")
        pkg_root = extract_dir / rel_pkgs
        if not pkg_root.is_dir():
            return {}
        out: dict[tuple[str, str, str], tuple[str, str, str]] = {}
        for name, variants in discover_variants([pkg_root]).items():
            for pkg in variants:
                tar_bytes, sha256, packed = pack_package(pkg.root)
                vkey = make_variant_key(packed.compat.archs, packed.compat.cuda)
                out[(name, packed.version, vkey)] = (
                    packed.content_digest(),
                    sha256,
                    _tar_content_sha256(tar_bytes),
                )
        return out


def _is_scannable_text(path: Path) -> bool:
    if path.suffix.lower() in TEXT_SUFFIXES:
        return True
    if path.suffix == "" and path.stat().st_size <= MAX_SCAN_TEXT_BYTES:
        head = path.read_bytes()[:4096]
        return b"\x00" not in head
    return False


def _audit_security(
    packages_dir: Path,
    pkg_specs: dict[Path, tuple[Path, Path | None]],
    report: AuditReport,
) -> None:
    resolved_roots = sorted(pkg_specs.keys(), key=lambda p: len(p.parts), reverse=True)

    def _owning_pkg_root(file_path: Path) -> Path | None:
        fp = file_path.resolve()
        for root in resolved_roots:
            if fp.is_relative_to(root):
                return root
        return None

    for path in sorted(packages_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(packages_dir)
        if not _is_scannable_text(path):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")

        for label, pat in SENSITIVE_PATTERNS:
            for match in pat.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                report.errors.append(f"[security.hygiene] {rel}:{lineno}: disallowed {label} ({match.group(0)!r})")

        if path.suffix != ".py":
            continue

        # Only exempt `<pkg>/tests/...` when NOT configured as `[entry].units_root` or `[entry].recipe`.
        fp = path.resolve()
        owner = _owning_pkg_root(fp)
        is_test = False
        if owner is not None:
            units_dir, recipe_path = pkg_specs[owner]
            pkg_rel = fp.relative_to(owner)
            is_test = (
                len(pkg_rel.parts) >= 2
                and pkg_rel.parts[0] == "tests"
                and not fp.is_relative_to(units_dir)
                and (recipe_path is None or fp != recipe_path)
            )

        try:
            tree = ast.parse(text, filename=str(rel))
        except SyntaxError as exc:
            report.errors.append(f"[security.syntax] {rel}:{exc.lineno}: {exc.msg}")
            continue
        if is_test:
            continue

        os_aliases: set[str] = {"os"}
        builtins_aliases: set[str] = {"builtins"}
        importlib_aliases: set[str] = {"importlib"}
        import_module_aliases: set[str] = set()
        blocked_imported_names: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    top = mod.split(".")[0]
                    if mod == "os" and alias.asname:
                        os_aliases.add(alias.asname)
                    elif mod == "builtins" and alias.asname:
                        builtins_aliases.add(alias.asname)
                    elif mod == "importlib" and alias.asname:
                        importlib_aliases.add(alias.asname)
                    if top in BLOCKED_RUNTIME_IMPORT_ROOTS:
                        report.errors.append(
                            f"[security.network] {rel}:{node.lineno}: blocked runtime import {mod!r}"
                        )
                    elif top in REVIEW_NOTICE_IMPORTS:
                        report.notices.append(f"{rel}:{node.lineno}: `import {mod}`")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mod = node.module
                top = mod.split(".")[0]
                if top in BLOCKED_RUNTIME_IMPORT_ROOTS:
                    report.errors.append(
                        f"[security.network] {rel}:{node.lineno}: blocked runtime import from {mod!r}"
                    )
                elif top in REVIEW_NOTICE_IMPORTS:
                    report.notices.append(f"{rel}:{node.lineno}: `from {mod} import ...`")
                elif mod == "os":
                    for alias in node.names:
                        if alias.name == "*":
                            report.errors.append(
                                f"[security.exec] {rel}:{node.lineno}: wildcard `from os import *` is disallowed"
                            )
                        elif alias.name in BLOCKED_RUNTIME_OS_CALLS:
                            report.errors.append(
                                f"[security.exec] {rel}:{node.lineno}: blocked shell import `from os import {alias.name}`"
                            )
                            blocked_imported_names.add(alias.asname or alias.name)
                elif mod == "builtins":
                    for alias in node.names:
                        if alias.name == "*":
                            report.errors.append(
                                f"[security.exec] {rel}:{node.lineno}: wildcard `from builtins import *` is disallowed"
                            )
                        elif alias.name in BLOCKED_RUNTIME_BUILTINS:
                            report.errors.append(
                                f"[security.exec] {rel}:{node.lineno}: blocked builtin import `from builtins import {alias.name}`"
                            )
                            blocked_imported_names.add(alias.asname or alias.name)
                elif mod == "importlib":
                    for alias in node.names:
                        if alias.name == "import_module":
                            import_module_aliases.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Name) and (
                fn.id in BLOCKED_RUNTIME_BUILTINS or fn.id in blocked_imported_names
            ):
                report.errors.append(f"[security.exec] {rel}:{node.lineno}: blocked call `{fn.id}()`")
            elif (
                isinstance(fn, ast.Attribute)
                and fn.attr in BLOCKED_RUNTIME_OS_CALLS
                and isinstance(fn.value, ast.Name)
                and fn.value.id in os_aliases
            ):
                report.errors.append(
                    f"[security.exec] {rel}:{node.lineno}: blocked shell call `{fn.value.id}.{fn.attr}()`"
                )
            elif (
                isinstance(fn, ast.Attribute)
                and fn.attr in BLOCKED_RUNTIME_BUILTINS
                and isinstance(fn.value, ast.Name)
                and fn.value.id in builtins_aliases
            ):
                report.errors.append(
                    f"[security.exec] {rel}:{node.lineno}: blocked builtin call `{fn.value.id}.{fn.attr}()`"
                )
            elif (
                (isinstance(fn, ast.Name) and fn.id in import_module_aliases)
                or (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "import_module"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in importlib_aliases
                )
            ):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    target_mod = node.args[0].value
                    if target_mod.split(".")[0] in BLOCKED_RUNTIME_IMPORT_ROOTS:
                        report.errors.append(
                            f"[security.network] {rel}:{node.lineno}: blocked dynamic import `import_module({target_mod!r})`"
                        )
                else:
                    report.notices.append(f"{rel}:{node.lineno}: non-literal `import_module(...)`")


def _pick_cuda_version(spec: str) -> str:
    """Choose a synthetic CUDA version satisfying ``compat.cuda`` (default ``13.0``)."""
    if not spec.strip():
        return "13.0"
    from deploy.pkg.env import _version_matches

    candidates = ["13.0", "12.9", "12.8", "12.6", "12.4", "12.1", "11.8", "13.2"]
    m = re.search(r"(\d+\.\d+)", spec)
    if m:
        candidates.insert(0, m.group(1))
    for ver in candidates:
        if _version_matches(ver, spec):
            return ver
    return "13.0"


def _run_integration_scenarios(
    packages_dir: Path,
    rsinfer_repo: Path,
    *,
    run_pyright: bool,
    run_pytest: bool,
    report: AuditReport,
) -> None:
    from deploy.pkg.env import TargetProfile
    from deploy.pkg.manifest import PackageManifest, discover_variants
    from deploy.pkg.resolver import resolve_packages
    from deploy.pkg.verify import verify_workspace
    from deploy.pkg.workspace import assemble_workspace

    catalog = discover_variants([packages_dir])
    all_runtimes = frozenset(
        dep
        for vs in catalog.values()
        for v in vs
        for dep in v.compat.python_packages
    )
    all_variants: list[PackageManifest] = [v for name in sorted(catalog) for v in catalog[name]]
    models = sorted(name for name, vs in catalog.items() if any(v.category == "model" for v in vs))
    features = sorted(name for name, vs in catalog.items() if any(v.category == "feature" for v in vs))

    cpu_profile = TargetProfile(device="cpu", arch="", cuda_version="", runtimes=frozenset())

    def _profile_for(pkg: PackageManifest, *, prefer_cuda: bool = False) -> TargetProfile:
        devices = pkg.compat.devices
        if prefer_cuda and (not devices or "cuda" in devices):
            dev = "cuda"
        elif "cuda" in devices and "cpu" not in devices:
            dev = "cuda"
        else:
            dev = devices[0] if devices else "cpu"
        arch = pkg.compat.archs[0] if pkg.compat.archs else ("sm100" if dev == "cuda" else "")
        cuda_ver = _pick_cuda_version(pkg.compat.cuda) if dev == "cuda" else ""
        return TargetProfile(
            device=dev,
            arch=arch,
            cuda_version=cuda_ver,
            runtimes=frozenset(pkg.compat.python_packages) | all_runtimes,
        )

    covered_roots: set[Path] = set()

    def _run_one(
        label: str,
        requested: list[str],
        profile: TargetProfile,
        *,
        include_recommends: bool,
    ) -> bool:
        res = resolve_packages(requested, catalog, profile, include_recommends=include_recommends)
        if not res.ok:
            msg = "; ".join(res.errors)
            report.scenarios.append((label, False, f"resolve failed: {msg}"))
            report.errors.append(f"[integration.{label}] resolve failed: {msg}")
            return False
        with tempfile.TemporaryDirectory(prefix="rsinfer-pkg-ci-") as tmp:
            ws = Path(tmp) / "ws"
            assemble_workspace(ws, rsinfer_repo, res.packages, profile, mode="symlink", requested=requested)
            vrep = verify_workspace(
                ws,
                run_pyright=run_pyright,
                run_pytest=run_pytest,
                repo_root=rsinfer_repo,
            )
            gate_summary = ", ".join(
                f"{g.gate}={'PASS' if g.ok else 'FAIL'}({g.summary})" for g in vrep.gates
            )
            report.scenarios.append((label, vrep.ok, gate_summary))
            if vrep.ok:
                covered_roots.update(p.root.resolve() for p in res.packages)
            else:
                report.errors.append(f"[integration.{label}] verify failed: {gate_summary}")
                for g in vrep.gates:
                    if not g.ok:
                        for d in g.details[:10]:
                            report.errors.append(f"  {g.gate}: {d}")
            return vrep.ok

    # 1. Every model package: CPU-minimal (when CPU-compatible) + full recommended stack.
    for m in models:
        for variant in catalog[m]:
            if not variant.compat.devices or "cpu" in variant.compat.devices:
                _run_one(f"model-cpu:{m}", [f"{m}=={variant.version}"], cpu_profile, include_recommends=False)
            _run_one(
                f"model-full:{m}",
                [f"{m}=={variant.version}"],
                _profile_for(variant, prefer_cuda=True),
                include_recommends=True,
            )

    # 2. Every feature package layered onto a compatible base model.
    for feat in features:
        for variant in catalog[feat]:
            prof = _profile_for(variant)
            paired_model = ""
            preferred = ["qwen38", *[m for m in models if m != "qwen38"]] if "qwen38" in models else models
            for m in preferred:
                if resolve_packages([m, f"{feat}=={variant.version}"], catalog, prof, include_recommends=False).ok:
                    paired_model = m
                    break
            if paired_model:
                _run_one(
                    f"feature:{paired_model}+{feat}",
                    [paired_model, f"{feat}=={variant.version}"],
                    prof,
                    include_recommends=False,
                )
            else:
                _run_one(f"feature:{feat}", [f"{feat}=={variant.version}"], prof, include_recommends=False)

    # 3. Catch-all: guarantee 100% coverage of every remaining package variant
    #    (standalone policies, kernels, states, layers, or alternate-arch variants).
    for variant in all_variants:
        if variant.root.resolve() in covered_roots:
            continue
        spec = f"{variant.name}=={variant.version}"
        prof = _profile_for(variant)
        if resolve_packages([spec], catalog, prof, include_recommends=False).ok:
            _run_one(f"pkg:{variant.name}", [spec], prof, include_recommends=False)
            continue
        paired = False
        for m in models:
            if resolve_packages([m, spec], catalog, prof, include_recommends=False).ok:
                _run_one(f"pkg:{m}+{variant.name}", [m, spec], prof, include_recommends=False)
                paired = True
                break
        if not paired:
            _run_one(f"pkg:{variant.name}", [spec], prof, include_recommends=False)

    report.variants_integrated = len(covered_roots)
    uncovered = sorted(
        f"{v.name}@{v.version} ({v.root.relative_to(packages_dir)})"
        for v in all_variants
        if v.root.resolve() not in covered_roots
    )
    if uncovered:
        report.errors.append(f"[integration.coverage] uncovered variant(s) not verified by Gate 0-3: {uncovered}")


def _write_summary(summary_path: Path, report: AuditReport) -> None:
    status = "PASS" if not report.errors else "FAIL"
    lines: list[str] = [
        f"## RSInfer Package Registry Verification: **{status}**",
        "",
        f"- Packages checked: **{report.packages_checked}** ({report.releases_packed} release variant(s))",
        f"- Variants verified in bare-core Gate 0–3: **{report.variants_integrated} / {report.releases_packed}**",
        f"- Blocking errors: **{len(report.errors)}**",
        f"- Security review notices: **{len(report.notices)}**",
        "",
    ]
    if report.scenarios:
        lines.extend(["### Bare-Core Integration Gates", "", "| Scenario | Result | Gates |", "| --- | --- | --- |"])
        for label, ok, summary in report.scenarios:
            lines.append(f"| `{label}` | {'PASS' if ok else 'FAIL'} | {summary} |")
        lines.append("")
    if report.notices:
        lines.extend(
            [
                "### Security Review Notices (Informational — Human Reviewer Checklist)",
                "",
                "Low-level imports or dynamic imports detected in runtime package units (please verify during review):",
                "",
            ]
        )
        for notice in report.notices[:50]:
            lines.append(f"- {notice}")
        if len(report.notices) > 50:
            lines.append(f"- ... (+{len(report.notices) - 50} more)")
        lines.append("")
    if report.errors:
        lines.extend(["### Blocking Errors", ""])
        for err in report.errors[:50]:
            lines.append(f"- `{err}`")
        if len(report.errors) > 50:
            lines.append(f"- ... (+{len(report.errors) - 50} more)")
        lines.append("")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify RSInfer packages for PR and publish gates.")
    parser.add_argument("--packages-dir", type=Path, default=Path("packages"))
    parser.add_argument("--rsinfer-repo", type=Path, required=True)
    parser.add_argument("--published-index", type=Path, default=None)
    parser.add_argument("--base-ref", type=str, default="")
    parser.add_argument("--run-pyright", action="store_true")
    parser.add_argument("--run-pytest", action="store_true")
    parser.add_argument("--summary-file", type=Path, default=None)
    args = parser.parse_args(argv)

    packages_dir = args.packages_dir.resolve()
    rsinfer_repo = args.rsinfer_repo.resolve()
    _ensure_rsinfer_on_path(rsinfer_repo)

    from deploy.pkg.manifest import load_package
    from deploy.pkg.registry import pack_package
    from deploy.pkg.registry_server import make_variant_key
    from deploy.pkg.static_registry import build_static_registry

    report = AuditReport()

    # Check 1: Manifest, layout, symlink rejection, duplicate variant detection, and packing.
    toml_files = _discover_package_tomls(packages_dir)
    if not toml_files:
        report.errors.append(f"[layout] no package.toml files found under {packages_dir}")

    pkg_specs: dict[Path, tuple[Path, Path | None]] = {}
    current_digests: dict[tuple[str, str, str], tuple[str, str, str, Path]] = {}
    seen_names: set[str] = set()
    for tf in toml_files:
        pkg_root = tf.parent.resolve()
        report.errors.extend(_check_no_symlinks(pkg_root))
        try:
            pkg = load_package(pkg_root)
            tar_bytes, sha256, packed = pack_package(pkg.root)
        except Exception as exc:
            report.errors.append(f"[manifest] {pkg_root.relative_to(packages_dir)}: {exc}")
            continue
        pkg_specs[pkg_root] = (
            pkg.units_dir.resolve(),
            pkg.recipe_path.resolve() if pkg.recipe_path is not None else None,
        )
        seen_names.add(packed.name)
        vkey = make_variant_key(packed.compat.archs, packed.compat.cuda)
        key = (packed.name, packed.version, vkey)
        if key in current_digests:
            report.errors.append(
                f"[manifest.duplicate] duplicate release {packed.name}@{packed.version} [{vkey}]"
            )
            continue
        current_digests[key] = (packed.content_digest(), sha256, _tar_content_sha256(tar_bytes), pkg_root)

    report.packages_checked = len(seen_names)
    report.releases_packed = len(current_digests)

    # Check 2: Version immutability against published live index and git base ref.
    baselines: list[tuple[str, dict[tuple[str, str, str], tuple[str, str, str]]]] = []
    if args.published_index is not None and args.published_index.is_file():
        baselines.append(("published index", _load_baseline_from_index(args.published_index)))
    if args.base_ref:
        try:
            git_baseline = _load_baseline_from_git(packages_dir, args.base_ref)
        except Exception as exc:
            report.errors.append(f"[immutability.base_ref] {exc}")
        else:
            if git_baseline:
                baselines.append((f"git {args.base_ref}", git_baseline))

    for source_label, baseline in baselines:
        for key, (new_dig, new_sha, new_tar_sha, pkg_root) in sorted(current_digests.items()):
            if key not in baseline:
                continue
            old_dig, old_sha, old_tar_sha = baseline[key]
            dig_mismatch = bool(old_dig) and old_dig != new_dig
            tar_mismatch = bool(old_tar_sha) and old_tar_sha != new_tar_sha
            sha_mismatch = bool(old_sha) and old_sha != new_sha
            if tar_mismatch or dig_mismatch or (not old_dig and not old_tar_sha and sha_mismatch):
                name, ver, vkey = key
                rel_dir = pkg_root.relative_to(packages_dir)
                old_ref = (old_tar_sha if tar_mismatch else (old_dig or old_sha))[:12]
                new_ref = (new_tar_sha if tar_mismatch else (new_dig or new_sha))[:12]
                kind = "archived content" if tar_mismatch else "digest"
                report.errors.append(
                    f"[immutability] {name}@{ver} [{vkey}] ({rel_dir}) {kind} changed vs {source_label} "
                    f"(old {old_ref} != new {new_ref}): "
                    "published versions are immutable; bump [package].version in package.toml"
                )

    # Check 3: Static security & hygiene audit.
    _audit_security(packages_dir, pkg_specs, report)

    # Check 4: Bare-core integration verification (100% variant coverage through Gate 0-3).
    if not report.errors:
        _run_integration_scenarios(
            packages_dir,
            rsinfer_repo,
            run_pyright=args.run_pyright,
            run_pytest=args.run_pytest,
            report=report,
        )

    # Check 5: Static registry build dry-run.
    if not report.errors:
        with tempfile.TemporaryDirectory(prefix="rsinfer-static-dryrun-") as tmp:
            try:
                build_static_registry(
                    [packages_dir],
                    Path(tmp) / "_site",
                    public_url="https://open-agent-infra.github.io/rsinfer-packages",
                )
            except Exception as exc:
                report.errors.append(f"[static_build] {exc}")

    # Emit terminal output & optional GitHub Step Summary.
    print(
        f"Checked {report.packages_checked} package(s) ({report.releases_packed} variant(s)); "
        f"integrated {report.variants_integrated}/{report.releases_packed}."
    )
    for label, ok, summary in report.scenarios:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {summary}")
    if report.notices:
        print(f"Security review notices ({len(report.notices)}):")
        for n in report.notices:
            print(f"  [NOTICE] {n}")
    if report.errors:
        print(f"Verification FAILED with {len(report.errors)} error(s):", file=sys.stderr)
        for err in report.errors:
            print(f"  [FAIL] {err}", file=sys.stderr)
    else:
        print("All package registry verification gates PASSED.")

    if args.summary_file is not None:
        _write_summary(args.summary_file, report)

    return 0 if not report.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
