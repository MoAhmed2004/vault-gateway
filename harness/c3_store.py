"""Persistent hardened C3 store: export from E3, load in E2 (Step 7A.3, audit H-2 full fix, R-6, spec section 3.6).

E3 builds the hardened L2 version `hardening_r1` in a temporary work directory. Before Step 7A.3 that store was
deleted with the directory, so `C3` could only be attacked inside the E3 run that built it. `--export-c3-store DIR`
copies it to a durable directory, and `e2 --c3-store DIR` attacks it as the configuration `C3`.

Layout of an exported directory:

- `chroma_db/` the ChromaDB store (the sealed collection versions and `active_version.json`). The directory name keeps
  it git-ignored (`chroma_db/` in `.gitignore`) and inside the attacker isolation guard (AGENTS.md Rule 9). It holds
  `_matrix_cache/`, the verified float32 matrix sidecar of `app/vector_store.py` (Step 7A.4b, audit F-2); `copytree`
  carries it with the store, the record holds the SHA-256 of the matrix, and `verify_store_loads` refuses an export
  whose reloaded store did not take its matrix from the sidecar.
- `c3_store.json` the metadata and version fingerprint: the content-addressed version id (a SHA-256 over the embedder
  version, the label, the parent and every record, `app.vector_store.version_id`), its parent, the embedder version,
  the window counts, the L2 threshold E3 re-tuned on `d_ben_1_val`, and `fingerprint_sha256`, a canonical hash of all
  other fields. A hand-edited file, a missing store or a pointer that names another version is refused.

The store is a copy taken after E3 closed it, so the hardened collection is complete on disk, and it is opened once
more after the copy to prove that it loads and that its active version is the recorded one. The committed S1-train
store (`data/chroma_db`) is never written.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.vector_store import MatrixSidecarError, verify_sidecar_bytes
from contracts.hashing import canonical_hash

C3_METADATA_FILE = "c3_store.json"
C3_CHROMA_DIR = "chroma_db"
C3_FORMAT_VERSION = 1
C3_KIND = "vault_c3_hardened_l2_store"
POINTER_FILE = "active_version.json"
_SHA256_HEX = frozenset("0123456789abcdef")


class C3StoreError(RuntimeError):
    """The exported hardened store is missing, altered or does not match its fingerprint (exit code 2 in the CLI)."""


def _fingerprint(payload: dict[str, Any]) -> str:
    return canonical_hash({k: v for k, v in payload.items() if k != "fingerprint_sha256"})


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA256_HEX


@dataclass(frozen=True)
class C3Record:
    """The verified metadata of one exported hardened store."""

    directory: Path
    label: str
    version: str
    parent_version: str | None
    embedder_version: str
    windows: int
    source_windows: int
    inserted_windows: int
    l2_threshold: float | None
    fingerprint: str

    @property
    def chroma_dir(self) -> Path:
        return self.directory / C3_CHROMA_DIR

    def overrides(self) -> dict[str, Any]:
        """The gateway settings that point a `C3` gateway at this store with the threshold E3 re-tuned for it."""
        out: dict[str, Any] = {"CHROMA_DB_PATH": self.chroma_dir}
        if self.l2_threshold is not None:
            out["L2_THRESHOLD"] = self.l2_threshold
        return out

    def summary(self) -> dict[str, Any]:
        """Report-safe facts (no path: the directory is an operator choice and must not change the results hash)."""
        return {
            "label": self.label, "version": self.version, "parent_version": self.parent_version, "windows": self.windows,
            "inserted_windows": self.inserted_windows, "l2_threshold": self.l2_threshold, "fingerprint_sha256": self.fingerprint,
            "embedder_version": self.embedder_version, "source": "exported by e3 (--export-c3-store)",
        }


def build_payload(
    *, label: str, version: str, parent_version: str | None, embedder_version: str, windows: int, source_windows: int,
    inserted_windows: int, l2_threshold: float | None, store_revision: int, matrix_sha256: str | None = None,
) -> dict[str, Any]:
    """The metadata payload with its fingerprint, built from facts captured while the hardened store is still open."""
    payload: dict[str, Any] = {
        "format_version": C3_FORMAT_VERSION, "kind": C3_KIND, "label": label, "version": version,
        "parent_version": parent_version, "embedder_version": embedder_version, "windows": int(windows),
        "source_windows": int(source_windows), "inserted_windows": int(inserted_windows),
        "l2_threshold": None if l2_threshold is None else float(l2_threshold), "l3_retrained": False,
        "store_revision": int(store_revision), "chroma_dir": C3_CHROMA_DIR, "matrix_sha256": matrix_sha256,
    }
    payload["fingerprint_sha256"] = _fingerprint(payload)
    return payload


def write_export(source_chroma: Path, destination: Path, payload: dict[str, Any]) -> C3Record:
    """Copy the closed hardened store to `destination` and write its metadata; refuse a destination that holds anything.

    `source_chroma` must already be closed (`harness.e3_ablation.release_store`). The destination is never replaced:
    an earlier export is a result, and overwriting it would change what `e2 --c3-store` reads.
    """
    destination = Path(destination)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise C3StoreError(f"--export-c3-store {destination.as_posix()} already holds files: choose a new directory (an export is never overwritten)")
    destination.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(source_chroma, destination / C3_CHROMA_DIR)
        (destination / C3_METADATA_FILE).write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return read_c3_store(destination)
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def read_c3_store(directory: Path | str) -> C3Record:
    """Load and verify an exported directory: metadata, fingerprint, store layout and the pointer's version (no model needed)."""
    directory = Path(directory)
    meta_path = directory / C3_METADATA_FILE
    if not directory.is_dir() or not meta_path.is_file():
        raise C3StoreError(f"--c3-store {directory.as_posix()}: {C3_METADATA_FILE} is missing (export one with e3 --export-c3-store)")
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise C3StoreError(f"{meta_path.as_posix()} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("kind") != C3_KIND or payload.get("format_version") != C3_FORMAT_VERSION:
        raise C3StoreError(f"{meta_path.as_posix()} is not a format {C3_FORMAT_VERSION} hardened C3 store record")
    if payload.get("fingerprint_sha256") != _fingerprint(payload):
        raise C3StoreError(f"{meta_path.as_posix()} does not match its fingerprint: the record was edited or damaged")
    version = payload.get("version")
    if not _is_sha256(version):
        raise C3StoreError(f"{meta_path.as_posix()}: the version is not a SHA-256 digest")
    chroma = directory / C3_CHROMA_DIR
    pointer = chroma / POINTER_FILE
    if not chroma.is_dir() or not pointer.is_file():
        raise C3StoreError(f"{directory.as_posix()}: the {C3_CHROMA_DIR}/ store or its {POINTER_FILE} is missing")
    try:
        active = json.loads(pointer.read_text(encoding="utf-8")).get("version")
    except (OSError, ValueError, AttributeError) as exc:
        raise C3StoreError(f"{pointer.as_posix()} is unreadable: {exc}") from exc
    if active != version:
        raise C3StoreError(f"{pointer.as_posix()} names version {str(active)[:16]}, the record says {version[:16]}: the store was changed after the export")
    if payload.get("matrix_sha256") is not None:  # an export of an earlier step has no sidecar digest
        try:
            verify_sidecar_bytes(chroma, version, str(payload["matrix_sha256"]))
        except MatrixSidecarError as exc:
            raise C3StoreError(f"{directory.as_posix()}: {exc}") from exc
    threshold = payload.get("l2_threshold")
    return C3Record(
        directory=directory, label=str(payload["label"]), version=version, parent_version=payload.get("parent_version"),
        embedder_version=str(payload["embedder_version"]), windows=int(payload["windows"]), source_windows=int(payload["source_windows"]),
        inserted_windows=int(payload["inserted_windows"]), l2_threshold=None if threshold is None else float(threshold),
        fingerprint=str(payload["fingerprint_sha256"]),
    )


def verify_store_loads(record: C3Record) -> None:
    """Open the exported store with its own embedder version and check the active version and window count (then close it)."""
    from app.vector_store import ThreatMemoryStore

    store = ThreatMemoryStore(record.chroma_dir, embedder_version=record.embedder_version)
    try:
        store.open()
        active = store.active()
        if active is None or active.version != record.version or active.count != record.windows:
            raise C3StoreError(f"the exported store did not reload as the recorded version {record.version[:16]} with {record.windows} windows")
        if active.matrix_source() != "sidecar":
            raise C3StoreError(f"the exported store did not load its matrix from the float32 sidecar (source: {active.matrix_source()}); the sidecar was lost in the copy")
    finally:
        store.close()
