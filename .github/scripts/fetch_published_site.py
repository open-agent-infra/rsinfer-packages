"""Fetch the currently published static RSInfer package registry for immutable merges.

Downloads ``<base_url>/v1/index.json`` (with cache-busting headers/query to bypass
CDN staleness) and, unless ``--index-only`` is set, every relative ``.tar.gz`` artifact
referenced under ``/v1/artifacts/``, enforcing a mandatory 64-hex SHA-256 check on each
tarball and bounded download sizes.

By default, HTTP 404 on ``v1/index.json`` fails closed to prevent transient Pages 404s
from wiping historical releases; pass ``--allow-bootstrap`` only when initializing a
brand-new empty registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MAX_INDEX_BYTES = 32 * 1024 * 1024
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_base_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"base_url must use http:// or https:// with a host: {base_url!r}")
    return base


def _read_bounded(resp: Any, max_bytes: int, url: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"response from {url} exceeded limit of {max_bytes} bytes")
        chunks.append(bytes(chunk))
    return b"".join(chunks)


def _download(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 30.0,
    no_cache: bool = False,
    retries: int = 3,
) -> bytes | None:
    headers = {"User-Agent": "rsinfer-packages-ci/1.0"}
    if no_cache:
        headers["Cache-Control"] = "no-cache"
        headers["Pragma"] = "no-cache"
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _read_bounded(resp, max_bytes, url)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if 500 <= exc.code < 600 and attempt + 1 < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt + 1 < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return None


def _validate_relative_artifact(art_path: str) -> str:
    if "\\" in art_path:
        raise ValueError(f"refusing backslash in artifact_path: {art_path!r}")
    unquoted = urllib.parse.unquote(art_path)
    if "\\" in unquoted:
        raise ValueError(f"refusing encoded backslash in artifact_path: {art_path!r}")
    rel = art_path.lstrip("/")
    rel_unquoted = unquoted.lstrip("/")
    if not rel.startswith("v1/artifacts/") or not rel.endswith(".tar.gz"):
        raise ValueError(f"refusing artifact_path outside v1/artifacts/*.tar.gz: {art_path!r}")
    for candidate in (rel, rel_unquoted):
        parts = Path(candidate).parts
        if ".." in parts or "." in parts:
            raise ValueError(f"refusing path traversal in artifact_path: {art_path!r}")
    return rel


def fetch_published_site(
    base_url: str,
    out_dir: Path,
    *,
    index_only: bool = False,
    allow_bootstrap: bool = False,
    timeout: float = 30.0,
) -> bool:
    base = _validate_base_url(base_url)
    out = out_dir.resolve()
    bust = int(time.time() * 1000)
    index_url = f"{base}/v1/index.json?_ci={bust}"
    raw = _download(index_url, max_bytes=MAX_INDEX_BYTES, timeout=timeout, no_cache=True)
    if raw is None:
        if allow_bootstrap:
            print(f"No existing published index at {base}/v1/index.json (HTTP 404); bootstrapping fresh.", file=sys.stderr)
            return False
        raise RuntimeError(
            f"published index returned HTTP 404 at {base}/v1/index.json "
            "(refusing to wipe historical releases; pass --allow-bootstrap only for initial publish)"
        )

    data: Any = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("packages"), dict):
        raise ValueError(f"invalid published index format at {base}/v1/index.json")

    v1_index = out / "v1" / "index.json"
    v1_index.parent.mkdir(parents=True, exist_ok=True)
    v1_index.write_bytes(raw)

    packages: dict[str, Any] = data["packages"]
    total_releases = sum(len(v) for v in packages.values() if isinstance(v, list))
    print(f"Fetched published index from {base}/v1/index.json: {len(packages)} package(s), {total_releases} release(s).")

    if index_only:
        return True

    fetched_artifacts = 0
    for pkg_name, recs in sorted(packages.items()):
        if not isinstance(recs, list):
            continue
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            art_path = str(rec.get("artifact_path") or "").strip()
            expected_sha = str(rec.get("sha256") or "").strip().lower()
            if not art_path or art_path.lower().startswith(("http://", "https://")):
                continue
            rel = _validate_relative_artifact(art_path)
            if not SHA256_RE.match(expected_sha):
                raise ValueError(
                    f"published release {pkg_name}@{rec.get('version')} is missing a valid 64-hex sha256: {expected_sha!r}"
                )
            dst = (out / rel).resolve()
            if not dst.is_relative_to(out / "v1" / "artifacts"):
                raise ValueError(f"artifact path escapes v1/artifacts: {art_path!r}")
            art_url = f"{base}/{rel}"
            blob = _download(art_url, max_bytes=MAX_ARTIFACT_BYTES, timeout=timeout)
            if blob is None:
                raise RuntimeError(f"published artifact missing (HTTP 404): {art_url} for {pkg_name}@{rec.get('version')}")
            actual_sha = hashlib.sha256(blob).hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for published artifact {art_url}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(blob)
            fetched_artifacts += 1
    print(f"Downloaded and verified {fetched_artifacts} published artifact(s) into {out}.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch live published RSInfer static registry for immutable merges.")
    parser.add_argument("--base-url", required=True, help="Public registry base URL (https://.../rsinfer-packages)")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for fetched site mirror")
    parser.add_argument("--index-only", action="store_true", help="Only fetch v1/index.json (skip tarballs)")
    parser.add_argument(
        "--allow-bootstrap",
        action="store_true",
        help="Treat HTTP 404 on v1/index.json as first-ever bootstrap instead of an error",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)
    try:
        fetch_published_site(
            args.base_url,
            args.out,
            index_only=args.index_only,
            allow_bootstrap=args.allow_bootstrap,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"error: failed to fetch published registry: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
