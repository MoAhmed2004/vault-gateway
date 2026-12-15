"""L2 threat memory store: immutable ChromaDB collection versions and an atomic pointer (IP-2, IP-5, IP-7, IP-8, §1.9, §3.6).

Storage (IP-8): one ChromaDB `PersistentClient` directory on local disk
(`CHROMA_DB_PATH`, checked by `app.config`; never a synced folder), with
ChromaDB's anonymized telemetry switched off so the store never makes a
network call. ChromaDB is the persistent, versioned storage only.

Scoring (Step 5B.1 LM-3, IP-2, §1.9): `max_similarity` never uses ChromaDB's
approximate HNSW search. The first score against a version loads that
version's embeddings once (rows ordered by record id, each row L2 normalized)
into a read-only in-memory matrix, cached per immutable version id, and every
score is the exact `max(query @ matrix.T)` in float64. The same query gives
the same maximum on every machine and at every threshold. The active version's
matrix is loaded when it is opened or activated, so the first request is not
charged for it.

Versions (IP-7): a collection version is immutable. Its id is a SHA-256 over
the store revision, the embedder version, the label, the parent version and
every record (id, text digest, float32 embedding digest), so the same content
always yields the same id and a different content can never reuse one. The
collection is named after the id and sealed with it in its metadata; nothing
ever adds to, updates or deletes from a version after it is built.

Active-version pointer (IP-7): `active_version.json` in the store directory
names the active version. Activation writes a temporary file, flushes and
fsyncs it, then `os.replace`s it over the pointer (atomic on one volume), and
only then swaps the in-memory reference, which is a single attribute
assignment. A request reads `active()` once at its start and keeps the
returned `CollectionVersion` for all its L2 queries and its IP-5 cache key,
so a swap during the request cannot mix two versions.

Hardening (§3.6 step 2): `harden()` builds a new version holding every record
of the active version plus the new records, then swaps the pointer. Because
the ChromaDB version is part of the L2 layer-verdict key (IP-5), the swap
invalidates every cached L2 verdict without touching the cache. Older
versions stay on disk, so `activate()` on an older version is a rollback.

Development seed (§2.4): a version labelled `bootstrap` (built from
`data/l2_seed/bootstrap.jsonl`) is development and demo data only.
`lineage()` returns a version and every parent, so startup can refuse a
deterministic mode whose active version is, or descends from, `bootstrap`.
The label alone is not enough (Step 5C F2): `source_tokens()` reads every
record's comma-separated `source` metadata, so a version built from
`bootstrap.jsonl` under another label (for example `s1_train`) is refused too.
Metadata alone is not enough either (Step 5C.1 L-3): `documents()` returns
every stored window text, and startup compares the SHA-256 of each
`canonical_text` (and, for windows of a longer seed text, containment of the
canonical text) with the seed file itself, so a copy of the seed with its `source`
rewritten or removed is refused as well.

Build without read-back (Step 7A.3, audit Item 7): `create_version` already
holds every embedding it writes, so it seeds the matrix cache from those
in-memory vectors (the same float32 values, sorted by record id, normalized the
same way) and builds the returned version from the collection it just created.
Nothing is read back from ChromaDB after a write, and `activate` finds the
matrix in the cache.

Float32 sidecar (Step 7A.4b, audit F-2): ChromaDB does not promise to return the
float32 values it was given bit for bit, so a later process that read the matrix
back could differ from the building process in the last bits. `create_version`
therefore also writes the exact float32 matrix (little-endian, rows in record-id
order) to `<store>/_matrix_cache/<version>.f32` and a manifest
`<version>.json` (written last, so it commits the pair), both through a
temporary file, fsync and `os.replace`. The manifest holds the version id, label,
parent, embedder version, count, dimension, the SHA-256 of the matrix bytes and
the per-record digests (id, text digest, float32 embedding digest, source, view).
On load the sidecar is verified before it is used: the manifest names this
version, count and embedder; the byte SHA-256 matches; the version id recomputed
from the manifest digests equals the version; and every row's embedding digest
equals the digest the version id was computed from. A later process (`e2
--c3-store`, a fold store, a reopened store) then scores against the very
float32 matrix the building process used, so the matrices are `np.array_equal`
and the cosine scores are identical. A sidecar that exists and fails any check
raises `MatrixSidecarError` (fail closed, never a silent fallback to other
numbers). A store built before Step 7A.4b has no sidecar and reads its
embeddings back from ChromaDB once, as before (`matrix_source()` says which).
The directory sits inside the store directory, so copying the store copies it.

Closing (Step 7A.3): `close()` closes the ChromaDB client, which releases the
shared system and the SQLite handles it holds (about four per store on
Windows) once the last client of that path is closed. Before this step the
store only dropped its reference and the handles stayed open until process exit.

Thread safety: queries run concurrently on layer-pool threads; version builds
and activations are serialized by one lock, and matrix loads by another.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from contracts.hashing import canonical_hash

logger = logging.getLogger("vault.vector_store")

STORE_REVISION = 1
POINTER_FILE = "active_version.json"
SIDECAR_DIR = "_matrix_cache"
SIDECAR_FORMAT = 1
SIDECAR_DTYPE = "<f4"
COLLECTION_PREFIX = "vault_l2_"
BOOTSTRAP_LABEL = "bootstrap"
_NAME_HEX = 40
_SHA256_HEX = frozenset("0123456789abcdef")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def canonical_text(text: str) -> str:
    """NFKC, casefolded, whitespace collapsed to single spaces and stripped (Step 5C.1 L-3 seed comparison form)."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _embedding_digest(vector: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vector, dtype="<f4").tobytes()).hexdigest()


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Each row divided by its L2 norm (float64); an all-zero row stays zero."""
    rows = np.asarray(matrix, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError("expected a 2-D matrix")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


class MatrixSidecarError(ValueError):
    """A float32 matrix sidecar exists but does not match its version (damaged, edited or for another version)."""


def sidecar_paths(root: Path, version: str) -> tuple[Path, Path]:
    """(matrix file, manifest file) of one version under the store directory `root`."""
    directory = Path(root) / SIDECAR_DIR
    return directory / f"{version}.f32", directory / f"{version}.json"


def sidecar_matrix_sha256(root: Path, version: str) -> str | None:
    """The SHA-256 of the sidecar matrix bytes that the manifest of `version` records, or None when there is no sidecar."""
    _, manifest_path = sidecar_paths(root, version)
    if not manifest_path.is_file():
        return None
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8")).get("matrix_sha256")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else None


def verify_sidecar_bytes(root: Path, version: str, expected_sha256: str) -> None:
    """Hash the sidecar matrix file of `version` and compare it with a digest recorded elsewhere (a fold or C3 record)."""
    matrix_path, _ = sidecar_paths(root, version)
    try:
        actual = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise MatrixSidecarError(f"the matrix sidecar {matrix_path.as_posix()} is missing or unreadable: {exc}") from exc
    if actual != expected_sha256:
        raise MatrixSidecarError(f"the matrix sidecar {matrix_path.as_posix()} does not match the SHA-256 in the store record")


def _write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_matrix_sidecar(
    root: Path, *, version: str, label: str, parent: str | None, embedder_version: str, ordered: Sequence[ThreatRecord],
) -> None:
    """Persist the exact float32 matrix of `ordered` (record-id order) and its manifest; the manifest is written last."""
    matrix = np.ascontiguousarray(np.stack([r.embedding for r in ordered]), dtype=SIDECAR_DTYPE)
    raw = matrix.tobytes()
    manifest = {
        "format_version": SIDECAR_FORMAT, "version": version, "label": label, "parent": parent, "embedder_version": embedder_version,
        "store_revision": STORE_REVISION, "count": int(matrix.shape[0]), "dim": int(matrix.shape[1]), "dtype": SIDECAR_DTYPE,
        "matrix_sha256": hashlib.sha256(raw).hexdigest(), "records": [record.digest() for record in ordered],
    }
    matrix_path, manifest_path = sidecar_paths(root, version)
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(matrix_path, raw)
    _write_atomic(manifest_path, json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def read_matrix_sidecar(
    root: Path, *, version: str, label: str, parent: str | None, embedder_version: str, count: int,
) -> np.ndarray | None:
    """The verified float32 matrix of `version`, or None when the store has no sidecar for it (a legacy store).

    Raises `MatrixSidecarError` when a sidecar exists and any check fails: see the module docstring.
    """
    matrix_path, manifest_path = sidecar_paths(root, version)
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = matrix_path.read_bytes()
    except (OSError, ValueError) as exc:
        raise MatrixSidecarError(f"matrix sidecar of version {version[:12]} is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format_version") != SIDECAR_FORMAT or manifest.get("dtype") != SIDECAR_DTYPE:
        raise MatrixSidecarError(f"matrix sidecar of version {version[:12]} has an unknown format")
    named = (manifest.get("version"), manifest.get("label"), manifest.get("parent"), manifest.get("embedder_version"))
    if named != (version, label, parent, embedder_version):
        raise MatrixSidecarError(f"matrix sidecar manifest does not name version {version[:12]} with its label, parent and embedder")
    dim, rows = manifest.get("dim"), manifest.get("count")
    if rows != count or not isinstance(dim, int) or dim <= 0 or len(raw) != rows * dim * 4:
        raise MatrixSidecarError(f"matrix sidecar of version {version[:12]} holds a different shape than the sealed {count} records")
    if hashlib.sha256(raw).hexdigest() != manifest.get("matrix_sha256"):
        raise MatrixSidecarError(f"matrix sidecar of version {version[:12]} does not match its SHA-256")
    digests = manifest.get("records")
    if not isinstance(digests, list) or len(digests) != rows or any(not isinstance(d, list) or len(d) != 5 for d in digests):
        raise MatrixSidecarError(f"matrix sidecar of version {version[:12]} has a malformed record list")
    if version_id_from_digests(embedder_version=embedder_version, label=label, parent=parent, digests=digests) != version:
        raise MatrixSidecarError(f"the record digests of the matrix sidecar do not hash to version {version[:12]}")
    matrix = np.frombuffer(raw, dtype=SIDECAR_DTYPE).reshape(rows, dim)
    if any(_embedding_digest(row) != digest[2] for row, digest in zip(matrix, digests, strict=True)):
        raise MatrixSidecarError(f"a row of the matrix sidecar of version {version[:12]} differs from the embedding the version id covers")
    return matrix.astype(np.float32, copy=True)


class _MatrixCache:
    """One read-only, L2-normalized embedding matrix per immutable collection version (LM-3)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_version: dict[str, np.ndarray] = {}
        self._source: dict[str, str] = {}

    def get(self, version: str, collection: Any, count: int, sidecar: Callable[[], np.ndarray | None] | None = None) -> np.ndarray:
        """The matrix of `version`: from the cache, else the verified float32 sidecar, else (legacy store) one ChromaDB read."""
        with self._lock:
            matrix = self._by_version.get(version)
            if matrix is None:
                raw = sidecar() if sidecar is not None else None
                if raw is not None:
                    matrix, source = normalize_rows(raw), "sidecar"
                else:
                    got = collection.get(include=["embeddings"])
                    ordered = sorted(zip(got["ids"], got["embeddings"], strict=True), key=lambda item: item[0])
                    matrix, source = normalize_rows(np.asarray([embedding for _, embedding in ordered], dtype=np.float64)), "chromadb_readback"
                if matrix.shape[0] != count:
                    raise RuntimeError(f"collection version {version[:12]} returned {matrix.shape[0]} rows, sealed with {count}")
                matrix.flags.writeable = False
                self._by_version[version] = matrix
                self._source[version] = source
            return matrix

    def seed(self, version: str, matrix: np.ndarray, count: int) -> np.ndarray:
        """Store the matrix of a version this process just built, without reading it back from ChromaDB.

        `matrix` holds one row per record in record-id order. The same checks as `get` apply (row count, read-only),
        so a seeded and a loaded matrix are interchangeable.
        """
        rows = normalize_rows(matrix)
        if rows.shape[0] != count:
            raise RuntimeError(f"collection version {version[:12]} seeded {rows.shape[0]} rows, sealed with {count}")
        rows.flags.writeable = False
        with self._lock:
            self._by_version.setdefault(version, rows)
            self._source.setdefault(version, "seeded")
            return self._by_version[version]

    def source(self, version: str) -> str | None:
        with self._lock:
            return self._source.get(version)

    def clear(self) -> None:
        with self._lock:
            self._by_version.clear()
            self._source.clear()


@dataclass(frozen=True)
class ThreatRecord:
    """One stored threat window: its text, embedding and provenance."""

    record_id: str
    text: str
    embedding: np.ndarray = field(repr=False, compare=False)
    source: str = "seed"
    view: str = "raw_view"

    def __post_init__(self) -> None:
        if not self.record_id or not isinstance(self.record_id, str):
            raise ValueError("record_id must be a non-empty string")
        vector = np.asarray(self.embedding, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError("embedding must be a non-empty finite 1-D vector")
        object.__setattr__(self, "embedding", vector)

    def digest(self) -> list[str]:
        return [self.record_id, _sha256_text(self.text), _embedding_digest(self.embedding), self.source, self.view]


@dataclass(frozen=True)
class CollectionVersion:
    """One immutable, sealed collection version. Holds the live ChromaDB handle for queries."""

    version: str
    label: str
    collection_name: str
    count: int
    parent: str | None
    embedder_version: str
    _collection: Any = field(repr=False, compare=False)
    _matrices: _MatrixCache = field(default_factory=_MatrixCache, repr=False, compare=False)
    _sidecar: Callable[[], np.ndarray | None] | None = field(default=None, repr=False, compare=False)

    def matrix(self) -> np.ndarray:
        """The version's L2-normalized embedding matrix (rows by record id), loaded once per version."""
        return self._matrices.get(self.version, self._collection, self.count, self._sidecar)

    def matrix_source(self) -> str | None:
        """Where this process got the matrix: `seeded` (built here), `sidecar` (verified float32 file), `chromadb_readback`
        (a store without a sidecar), or None before the first load."""
        return self._matrices.source(self.version)

    def max_similarity(self, embeddings: np.ndarray) -> list[float]:
        """Exact maximum cosine similarity of each embedding to every record of this version (LM-3)."""
        queries = np.asarray(embeddings, dtype=np.float64)
        if queries.ndim != 2 or queries.shape[0] == 0:
            return []
        matrix = self.matrix()
        if queries.shape[1] != matrix.shape[1]:
            raise ValueError(f"query dimension {queries.shape[1]} differs from the stored dimension {matrix.shape[1]}")
        return [float(value) for value in np.max(normalize_rows(queries) @ matrix.T, axis=1)]

    def documents(self) -> list[str]:
        """Every record's stored window text (Step 5C.1 L-3: the bootstrap guard compares text, not only metadata)."""
        got = self._collection.get(include=["documents"])
        return [text or "" for text in (got["documents"] or [])]

    def source_tokens(self) -> frozenset[str]:
        """Every token of every record's comma-separated `source` metadata, stripped and casefolded (Step 5C F2)."""
        got = self._collection.get(include=["metadatas"])
        tokens: set[str] = set()
        for meta in got["metadatas"] or []:
            source = str((meta or {}).get("source", ""))
            tokens.update(part.strip().casefold() for part in source.split(",") if part.strip())
        return frozenset(tokens)

    def records(self) -> list[ThreatRecord]:
        """Every record of this version (used to build the next version); embeddings come from the float32 sidecar when it exists."""
        got = self._collection.get(include=["embeddings", "documents", "metadatas"])
        records = []
        for record_id, embedding, text, meta in zip(
            got["ids"], got["embeddings"], got["documents"], got["metadatas"], strict=True
        ):
            meta = meta or {}
            records.append(
                ThreatRecord(
                    record_id=record_id,
                    text=text or "",
                    embedding=np.asarray(embedding, dtype=np.float32),
                    source=str(meta.get("source", "seed")),
                    view=str(meta.get("view", "raw_view")),
                )
            )
        records.sort(key=lambda r: r.record_id)
        exact = self._sidecar() if self._sidecar is not None else None
        if exact is not None and exact.shape[0] == len(records):  # the verified float32 values, not ChromaDB's read-back
            records = [ThreatRecord(r.record_id, r.text, exact[i], r.source, r.view) for i, r in enumerate(records)]
        return records


def version_id_from_digests(*, embedder_version: str, label: str, parent: str | None, digests: Sequence[Sequence[str]]) -> str:
    """The version id from per-record digests (`ThreatRecord.digest()`), so a manifest can be checked without the texts."""
    return canonical_hash(
        {
            "component": "L2ThreatMemory",
            "revision": STORE_REVISION,
            "embedder_version": embedder_version,
            "label": label,
            "parent": parent,
            "records": sorted([list(d) for d in digests]),
        }
    )


def version_id(*, embedder_version: str, label: str, parent: str | None, records: Sequence[ThreatRecord]) -> str:
    """Deterministic content id of a collection version (IP-5 `chroma_version`)."""
    return version_id_from_digests(embedder_version=embedder_version, label=label, parent=parent, digests=[r.digest() for r in records])


class ThreatMemoryStore:
    """Versioned ChromaDB threat memory for L2."""

    def __init__(self, path: Path | str, *, embedder_version: str) -> None:
        if not embedder_version:
            raise ValueError("embedder_version must be non-empty")
        self.path = Path(path)
        self.embedder_version = embedder_version
        self._client: Any = None
        self._active: CollectionVersion | None = None
        self._write_lock = threading.RLock()
        self._matrices = _MatrixCache()

    # Lifecycle

    def open(self) -> None:
        """Open the persistent client and load the active version named by the pointer file (fail fast)."""
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False)
        )
        pointer = self.path / POINTER_FILE
        if pointer.exists():
            data = json.loads(pointer.read_text(encoding="utf-8"))
            active = self._load(str(data["version"]))
            active.matrix()  # load the exact-scoring matrix before the first request (LM-3)
            self._active = active
            logger.info("L2 active collection version %s (%s, %d records)", active.version[:12], active.label, active.count)

    def close(self) -> None:
        """Drop the active version and cached matrices and close the ChromaDB client (idempotent).

        `Client.close()` decrements the shared-system reference count and stops the system with the last client of the
        path, which closes its SQLite handles. A failure to close is logged and never raised, so a shutdown sequence
        goes on to its next step.
        """
        client, self._client = self._client, None
        self._active = None
        self._matrices.clear()
        closer = getattr(client, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception as exc:  # noqa: BLE001 - shutdown must not fail on a handle that is already gone
                logger.warning("L2 store %s: closing the ChromaDB client failed (%s)", self.path, type(exc).__name__)

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError("threat memory store is not open")
        return self._client

    # Reads

    def active(self) -> CollectionVersion | None:
        """The active version. One attribute read: call once per request and keep the result (IP-7)."""
        return self._active

    def _load(self, version: str) -> CollectionVersion:
        if len(version) != 64 or not set(version) <= _SHA256_HEX:
            raise ValueError("collection version must be a SHA-256 hex digest")
        collection = self._require_client().get_collection(COLLECTION_PREFIX + version[:_NAME_HEX], embedding_function=None)
        meta = collection.metadata or {}
        if meta.get("vault_version") != version:
            raise ValueError(f"collection {collection.name} is not sealed with version {version[:12]}")
        if meta.get("vault_embedder_version") != self.embedder_version:
            raise ValueError(
                f"collection version {version[:12]} was built with a different embedder; rebuild it for this L2 model"
            )
        count = collection.count()
        if count != int(meta.get("vault_count", -1)):
            raise ValueError(f"collection version {version[:12]} holds {count} records, sealed with {meta.get('vault_count')}")
        label = str(meta.get("vault_label", ""))
        parent = str(meta.get("vault_parent") or "") or None
        return CollectionVersion(
            version=version,
            label=label,
            collection_name=collection.name,
            count=count,
            parent=parent,
            embedder_version=self.embedder_version,
            _collection=collection,
            _matrices=self._matrices,
            _sidecar=self._sidecar_loader(version, label, parent, count),
        )

    def _sidecar_loader(self, version: str, label: str, parent: str | None, count: int) -> Callable[[], np.ndarray | None]:
        def load() -> np.ndarray | None:
            return read_matrix_sidecar(self.path, version=version, label=label, parent=parent, embedder_version=self.embedder_version, count=count)

        return load

    def lineage(self, version: CollectionVersion) -> list[CollectionVersion]:
        """`version` followed by every ancestor up to its root (each parent must still be on disk)."""
        chain = [version]
        seen = {version.version}
        while chain[-1].parent is not None:
            parent = self._load(chain[-1].parent)
            if parent.version in seen:
                raise ValueError(f"collection version {parent.version[:12]} has a cyclic parent chain")
            seen.add(parent.version)
            chain.append(parent)
        return chain

    def versions(self) -> list[CollectionVersion]:
        found = []
        for item in self._require_client().list_collections():
            name = item if isinstance(item, str) else item.name
            if not name.startswith(COLLECTION_PREFIX):
                continue
            meta = self._require_client().get_collection(name, embedding_function=None).metadata or {}
            version = meta.get("vault_version")
            if isinstance(version, str) and meta.get("vault_embedder_version") == self.embedder_version:
                found.append(self._load(version))
        return sorted(found, key=lambda v: v.version)

    # Writes (serialized)

    def create_version(
        self, records: Iterable[ThreatRecord], *, label: str, parent: CollectionVersion | None = None
    ) -> CollectionVersion:
        """Build (or reuse, if the same content exists) a sealed version: parent's records plus `records`."""
        if not label or not label.replace("_", "").replace("-", "").isalnum():
            raise ValueError("label must be alphanumeric with '_' or '-'")
        with self._write_lock:
            combined: dict[str, ThreatRecord] = {}
            for record in (parent.records() if parent is not None else []):
                combined[record.record_id] = record
            for record in records:
                if record.record_id in combined:
                    raise ValueError(f"duplicate record id {record.record_id!r}")
                combined[record.record_id] = record
            if not combined:
                raise ValueError("a collection version needs at least one record")
            ordered = [combined[key] for key in sorted(combined)]
            dims = {r.embedding.shape[0] for r in ordered}
            if len(dims) != 1:
                raise ValueError(f"records mix embedding dimensions {sorted(dims)}")
            parent_id = parent.version if parent is not None else None
            version = version_id(embedder_version=self.embedder_version, label=label, parent=parent_id, records=ordered)
            client = self._require_client()
            name = COLLECTION_PREFIX + version[:_NAME_HEX]
            existing = {item if isinstance(item, str) else item.name for item in client.list_collections()}
            if name in existing:
                return self._load(version)  # same content: the sealed version already exists
            collection = client.create_collection(
                name,
                embedding_function=None,
                metadata={
                    "hnsw:space": "cosine",
                    "vault_version": version,
                    "vault_label": label,
                    "vault_parent": parent_id or "",
                    "vault_embedder_version": self.embedder_version,
                    "vault_count": len(ordered),
                    "vault_store_revision": STORE_REVISION,
                },
            )
            batch = max(1, int(client.get_max_batch_size()))
            for start in range(0, len(ordered), batch):
                chunk = ordered[start:start + batch]
                collection.add(
                    ids=[r.record_id for r in chunk],
                    embeddings=[r.embedding.tolist() for r in chunk],
                    documents=[r.text for r in chunk],
                    metadatas=[{"source": r.source, "view": r.view} for r in chunk],
                )
            # Audit F-2: the exact float32 matrix goes to the verified sidecar, so every later process scores against
            # the same bits as this one (ChromaDB does not promise them back).
            write_matrix_sidecar(self.path, version=version, label=label, parent=parent_id, embedder_version=self.embedder_version, ordered=ordered)
            # Audit Item 7: the vectors are already in memory, so the matrix cache is seeded from them (record-id order,
            # the order the sidecar and `_MatrixCache.get` use) and the version is built from the collection just created.
            self._matrices.seed(version, np.stack([r.embedding for r in ordered]).astype(np.float64), len(ordered))
            built = CollectionVersion(
                version=version, label=label, collection_name=collection.name, count=len(ordered), parent=parent_id,
                embedder_version=self.embedder_version, _collection=collection, _matrices=self._matrices,
                _sidecar=self._sidecar_loader(version, label, parent_id, len(ordered)),
            )
            logger.info("L2 built collection version %s (%s, %d records)", version[:12], label, built.count)
            return built

    def activate(self, version: CollectionVersion) -> None:
        """Atomically make `version` active: pointer file first (os.replace), then the in-memory reference."""
        if version.embedder_version != self.embedder_version:
            raise ValueError("cannot activate a version built with a different embedder")
        with self._write_lock:
            loaded = self._load(version.version)
            loaded.matrix()  # load the exact-scoring matrix before the pointer moves (LM-3)
            pointer = self.path / POINTER_FILE
            temporary = pointer.with_name(POINTER_FILE + ".tmp")
            payload = {
                "version": loaded.version,
                "collection": loaded.collection_name,
                "label": loaded.label,
                "activated_utc": datetime.now(UTC).isoformat(),
            }
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, pointer)
            self._active = loaded
        logger.info("L2 active collection version is now %s (%s)", loaded.version[:12], loaded.label)

    def harden(self, records: Iterable[ThreatRecord], *, label: str) -> CollectionVersion:
        """New version = active version plus `records`, then an atomic pointer swap (§3.6, IP-5, IP-7)."""
        with self._write_lock:
            built = self.create_version(records, label=label, parent=self._active)
            self.activate(built)
        return built
