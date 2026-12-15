"""Deterministic JSON reports with run metadata (spec section 2.7, AGENTS.md Rules 1 and 8).

A report is `{"metadata": {...}, "results": {...}}`. Everything in `results` except its
`timing` block depends only on the inputs and the seed; the metadata carries the git SHA, the config
and manifest hashes, the seed, the mode and the timestamp. `results_sha256`
hashes the canonical results without the `timing` block (wall-clock values), so two runs of
the same inputs and seed can be compared without the timestamp or the machine's speed. Files are written canonically (sorted keys,
two-space indent, ASCII, no NaN) through a temporary file and an atomic
replace, so a crashed run never leaves a half-written report.

Reports are written under `results/` (git-ignored runs and PS-5-exempt, Rule 11)
or any directory given with `--output-dir`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from contracts.hashing import canonical_hash

REPORT_FORMAT = 1
BLAS_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
REPO_ROOT = Path(__file__).resolve().parent.parent


def canonical_json_text(payload: Any) -> str:
    """Canonical JSON text of a report payload: sorted keys, indent 2, ASCII only, finite numbers only."""
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


TIMING_KEY = "timing"


def deterministic_results(results: Mapping[str, Any]) -> dict[str, Any]:
    """The results without the wall-clock `timing` block, which differs between runs of identical inputs."""
    return {k: v for k, v in results.items() if k != TIMING_KEY}


def results_hash(results: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical deterministic results (everything except `timing`): equal for equal inputs and seed."""
    return canonical_hash(deterministic_results(results))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(root: Path = REPO_ROOT) -> dict[str, Any]:
    """The commit SHA and whether the tree is dirty, or `unknown` when git is unavailable (never raises)."""
    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(  # noqa: S603 - fixed argument list, no shell
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=15, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    sha = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"sha": sha or "unknown", "dirty": None if status is None else bool(status)}


def blas_thread_environment(env: Mapping[str, str] | None = None) -> dict[str, str | None]:
    """The BLAS thread variables as set in the process (None when unset), recorded with every latency run (E4)."""
    source = os.environ if env is None else env
    return {name: source.get(name) for name in BLAS_THREAD_VARIABLES}


def manifest_hashes(paths: Mapping[str, Path]) -> dict[str, str | None]:
    """SHA-256 of each named file (None when it does not exist), so a report names the exact data it ran on."""
    return {name: (file_sha256(p) if Path(p).is_file() else None) for name, p in sorted(paths.items())}


def run_metadata(
    *,
    experiment: str,
    seed: int,
    mode: str,
    config: Mapping[str, Any],
    manifests: Mapping[str, Path] | None = None,
    dev_slice: bool = False,
    timestamp_utc: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run metadata: experiment, git SHA, config hash, manifest hashes, seed, gateway mode, timestamp, environment."""
    meta: dict[str, Any] = {
        "report_format": REPORT_FORMAT,
        "experiment": experiment,
        "git": git_state(),
        "seed": int(seed),
        "gateway_mode": mode,
        "dev_slice": bool(dev_slice),
        "config": dict(config),
        "config_sha256": canonical_hash(dict(config)),
        "manifest_file_sha256": manifest_hashes(manifests or {}),
        "timestamp_utc": timestamp_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "blas_threads": blas_thread_environment(),
        },
    }
    if extra:
        meta.update(dict(extra))
    return meta


def build_report(metadata: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble the report and add the results hash to the metadata."""
    meta = dict(metadata)
    meta["results_sha256"] = results_hash(results)
    return {"metadata": meta, "results": dict(results)}


def write_report(path: Path, report: Mapping[str, Any]) -> Path:
    """Write `report` canonically, flushed to disk, and atomically; returns the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json_text(report)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())  # the report is on disk before the caller removes any temporary directory (audit L-3)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def report_filename(experiment: str, *, dev_slice: bool, seed: int) -> str:
    return f"{experiment}{'_devslice' if dev_slice else ''}_seed{seed}.json"

