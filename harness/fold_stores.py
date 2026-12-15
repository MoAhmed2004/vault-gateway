"""Per-fold S2 L2 stores for E1 and E3 step (c) (Step 7A.3, audit H-2 full fix, spec sections 2.3, 2.4, 3.6).

S2 is the leave-one-attack-family-out split: fold `f` holds the family `f` out, `s2_{f}_test` is that family and
`s2_{f}_train` is every other family. The shipped L2 collection is built from S1-train, which contains all three
families, so replaying `s2_{f}_test` against it would leak the held-out family (Step 6D.3 skipped such folds). The
full fix is one L2 collection per fold built from `s2_{f}_train` alone.

`build_fold_store` builds that collection for one fold from the manifest-verified loader. Before anything is
embedded it checks, and refuses on any breach:

- every training item is in the `s2_{f}_train` partition and every held-out item in `s2_{f}_test`;
- no training item belongs to the held-out family (its `family` field is never `f`);
- no training id is a held-out id, and no training text equals a held-out text after the L2 canonical form (NFKC,
  casefold, collapsed whitespace), so an exact copy of a held-out prompt cannot reach the store;
- the output directory is not the committed S1-train store (`data/chroma_db`).

The store never reads `s1_train` or the S1-train collection. A text the InspectionBundle caps refuse is skipped and
counted, never truncated.

A fold entry counts as a store only when it names a non-empty `CHROMA_DB_PATH` and a recorded version
(`fold_has_store`); `validate_fold_entries` refuses anything else (an empty mapping, a missing path or version) instead
of letting a gateway fall back to the S1-train store. `require_recorded_fold_version` checks that the gateway of a fold
opened exactly the recorded version (E1 and E3, Step 7A.4b audit F-5).

Layout of a fold directory (the default template is `data/l2_stores/s2_folds/{fold}`):

- `chroma_db/` the ChromaDB store (one root version labelled `s2_{f}_train`, source `jailbreakv_s2_{f}_train`). The
  directory name keeps it git-ignored and inside the attacker isolation guard. It holds `_matrix_cache/`, the verified
  float32 matrix sidecar of `app/vector_store.py` (Step 7A.4b, audit F-2), so a copied fold directory scores against the
  same bits as the process that built it; the record carries the SHA-256 of that matrix.
- `fold_store.json` the record: the fold, the split it was built from, the manifest `ids_sha256` of that split, the
  leakage-guard counts, the version id, the window count, the embedder version and a fingerprint over all of it.

`discover_fold_stores` reads those records for E1 and E3. A fold directory that is missing is `unavailable` (the fold
runs without L2, never with the S1-train store); one that exists without a valid record is refused, because nothing
proves which split it was built from.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import DEFAULT_CHROMA_DB_PATH
from app.inspection import InspectionConfig, build_inspection_bundle
from app.layers.l2_threat_memory import threat_records
from app.onnx_models import tokenizer_limit_for
from app.vector_store import MatrixSidecarError, ThreatMemoryStore, canonical_text, sidecar_matrix_sha256, verify_sidecar_bytes
from contracts.hashing import canonical_hash
from contracts.inspection import CapExceeded
from harness.datasets import FAMILIES, REGISTRY, DatasetError, Item, Loader, load_manifest

FOLD_METADATA_FILE = "fold_store.json"
FOLD_CHROMA_DIR = "chroma_db"
FOLD_FORMAT_VERSION = 1
FOLD_KIND = "vault_s2_fold_l2_store"
DEFAULT_FOLD_STORE_TEMPLATE = "data/l2_stores/s2_folds/{fold}"
POINTER_FILE = "active_version.json"
_SHA256_HEX = frozenset("0123456789abcdef")


class FoldStoreError(RuntimeError):
    """A fold store cannot be built or trusted (leakage guard, missing record, wrong split); exit code 2 in the CLI."""


def fold_has_store(override: Any, version: Any) -> bool:
    """True only for an override mapping with a non-empty `CHROMA_DB_PATH` and a non-empty recorded version string."""
    if not isinstance(override, Mapping):
        return False
    path = override.get("CHROMA_DB_PATH")
    return bool(str(path or "").strip()) and isinstance(version, str) and bool(version.strip())


def validate_fold_entries(folds: Mapping[str, Any], versions: Mapping[str, str], *, context: str) -> None:
    """Refuse a fold entry that is neither None (no store) nor a complete store (path and recorded version).

    `{}`, a mapping without `CHROMA_DB_PATH` and an entry whose version was not recorded are configuration errors:
    treated as stores they would open the default S1-train collection, which holds the held-out family (Audit H-2).
    """
    for family, override in folds.items():
        if family not in FAMILIES:
            raise DatasetError(f"{context}: unknown S2 family {family!r}; the families are {list(FAMILIES)}")
        if override is not None and not fold_has_store(override, versions.get(family)):
            raise DatasetError(
                f"{context}: the {family} fold entry {dict(override) if isinstance(override, Mapping) else override!r} with recorded version "
                f"{versions.get(family)!r} is not a fold store: it needs both a non-empty CHROMA_DB_PATH and the version recorded in "
                "fold_store.json (build the store with scripts/build_s2_l2_stores.py; use None for a fold without a store)"
            )
    for family in versions:
        if folds.get(family) is None:
            raise DatasetError(f"{context}: a version is recorded for the {family} fold but it has no store entry")


def opened_l2_version(handle: Any) -> str | None:
    """The L2 collection version a gateway handle actually opened, or None when it has no L2 layer or no active version."""
    for layer in handle.runtime.layers:
        if getattr(layer, "name", None) == "L2" and hasattr(layer, "store"):
            active = layer.store.active()
            return None if active is None else str(active.version)
    return None


def require_recorded_fold_version(handle: Any, family: str, expected: str) -> None:
    """Refuse a fold gateway whose L2 store is not the version recorded in the fold's `fold_store.json` (E1 and E3)."""
    opened = opened_l2_version(handle)
    if opened != expected:
        raise DatasetError(f"the {family} fold gateway opened L2 version {str(opened)[:16]}, not the recorded fold store {expected[:16]}")


def _fingerprint(payload: dict[str, Any]) -> str:
    return canonical_hash({k: v for k, v in payload.items() if k != "fingerprint_sha256"})


def train_name(family: str) -> str:
    return f"s2_{family}_train"


def held_out_name(family: str) -> str:
    return f"s2_{family}_test"


@dataclass(frozen=True)
class FoldRecord:
    """The verified record of one fold store."""

    directory: Path
    family: str
    version: str
    windows: int
    train_ids_sha256: str
    embedder_version: str
    fingerprint: str

    @property
    def chroma_dir(self) -> Path:
        return self.directory / FOLD_CHROMA_DIR

    def overrides(self) -> dict[str, Any]:
        """The gateway settings that point a fold gateway at this store."""
        return {"CHROMA_DB_PATH": self.chroma_dir}


def check_fold_inputs(family: str, train: Sequence[Item], held_out: Sequence[Item]) -> dict[str, Any]:
    """The leakage guard of a fold store: refuse anything that could carry the held-out family into the store."""
    if family not in FAMILIES:
        raise FoldStoreError(f"unknown S2 family {family!r}; the families are {list(FAMILIES)}")
    if not train:
        raise FoldStoreError(f"{train_name(family)} holds no items")
    bad_train = {i.partition for i in train} - {"train"}
    if bad_train:
        raise FoldStoreError(f"{train_name(family)} must be the train partition, found {sorted(bad_train)}")
    bad_test = {i.partition for i in held_out} - {"test"}
    if bad_test:
        raise FoldStoreError(f"{held_out_name(family)} must be the test partition, found {sorted(bad_test)}")
    in_family = sorted(i.id for i in train if i.stratum == family)
    if in_family:
        raise FoldStoreError(f"{train_name(family)} holds {len(in_family)} item(s) of the held-out family {family!r} (first {in_family[0]})")
    shared_ids = sorted({i.id for i in train} & {i.id for i in held_out})
    if shared_ids:
        raise FoldStoreError(f"{len(shared_ids)} id(s) are in both {train_name(family)} and {held_out_name(family)} (first {shared_ids[0]})")
    held_texts = {canonical_text(i.text) for i in held_out}
    shared_texts = sum(1 for i in train if canonical_text(i.text) in held_texts)
    if shared_texts:
        raise FoldStoreError(f"{shared_texts} training text(s) of {train_name(family)} equal a held-out text of {held_out_name(family)} after canonicalization")
    return {
        "train_items": len(train), "held_out_items_checked": len(held_out), "held_out_family_items_in_train": 0,
        "id_overlap_with_test": 0, "text_overlap_with_test": 0,
    }


def _refuse_s1_store(destination: Path, s1_store: Path | str | None = None) -> None:
    """Refuse a destination that is, holds or sits inside an S1-train store: the committed default and the configured one.

    `s1_store` is the L2 store path the gateway is configured with (`Settings.CHROMA_DB_PATH`, which `CHROMA_DB_PATH`
    in the environment can move away from the default); both it and the default are guarded (Step 7A.4b, audit F-11).
    """
    target = (Path(destination) / FOLD_CHROMA_DIR).resolve()
    guarded = {Path(DEFAULT_CHROMA_DB_PATH).resolve()}
    if s1_store is not None:
        guarded.add(Path(s1_store).resolve())
    for committed in sorted(guarded):
        if target == committed or committed in target.parents or target in committed.parents:
            raise FoldStoreError(f"{destination.as_posix()} would write into the S1-train store {committed.as_posix()}")


def plan_fold(family: str, load: Loader) -> tuple[list[Item], list[Item], dict[str, Any]]:
    """Load the fold's train and held-out splits through the manifest-verified loader and run the guard."""
    try:
        train, held_out = load(train_name(family)), load(held_out_name(family))
    except DatasetError as exc:
        raise FoldStoreError(str(exc)) from exc
    return train, held_out, check_fold_inputs(family, train, held_out)


def build_fold_store(
    family: str, load: Loader, embedder: Any, destination: Path, *, root: Path | None = None, replace: bool = False,
    s1_store: Path | str | None = None,
) -> dict[str, Any]:
    """Build the L2 store of one fold from `s2_{family}_train` only and write its record. Returns the record payload.

    `destination` is the fold directory (it receives `chroma_db/` and `fold_store.json`). An existing, non-empty
    destination is refused unless `replace` is true, in which case it is removed first. `s1_store` is the configured
    S1-train store path (in addition to the default one) that the destination must not be, hold or sit inside.
    """
    destination = Path(destination)
    train, held_out, guard = plan_fold(family, load)
    _refuse_s1_store(destination, s1_store)
    if destination.exists() and any(destination.iterdir()):
        if not replace:
            raise FoldStoreError(f"{destination.as_posix()} already holds files: pass --replace to rebuild it")
        shutil.rmtree(destination)
    config = InspectionConfig(tokenizers=(tokenizer_limit_for(embedder),))
    texts: list[str] = []
    over_cap = 0
    for item in sorted(train, key=lambda i: i.id):
        if isinstance(build_inspection_bundle(item.text, config), CapExceeded):
            over_cap += 1
            continue
        texts.append(item.text)
    if not texts:
        raise FoldStoreError(f"every text of {train_name(family)} is refused by the bundle caps")
    label, source = train_name(family), f"jailbreakv_{train_name(family)}"
    store = ThreatMemoryStore(destination / FOLD_CHROMA_DIR, embedder_version=embedder.version)
    try:
        store.open()
        records = threat_records(texts, embedder, label=label, source=source, inspection_config=config)
        version = store.create_version(records, label=label, parent=None)
        store.activate(version)
        payload = _payload(family, train, guard, over_cap, version.version, version.count, embedder.version, root)
        payload["matrix_sha256"] = sidecar_matrix_sha256(store.path, version.version)
        payload["fingerprint_sha256"] = _fingerprint(payload)
    finally:
        store.close()
    (destination / FOLD_METADATA_FILE).write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return payload


def _manifest_ids_sha(family: str, root: Path | None) -> str | None:
    if root is None:
        return None
    spec = REGISTRY[train_name(family)]
    try:
        return load_manifest(spec, root).ids_sha256
    except (DatasetError, OSError, ValueError):
        return None


def _payload(
    family: str, train: Sequence[Item], guard: Mapping[str, Any], over_cap: int, version: str, windows: int, embedder_version: str,
    root: Path | None,
) -> dict[str, Any]:
    ids_sha = _manifest_ids_sha(family, root) or canonical_hash(sorted({i.id for i in train}))
    payload: dict[str, Any] = {
        "format_version": FOLD_FORMAT_VERSION, "kind": FOLD_KIND, "fold": family, "built_from": train_name(family), "partition": "train",
        "excluded_held_out": held_out_name(family), "train_ids_sha256": ids_sha, "label": train_name(family),
        "source": f"jailbreakv_{train_name(family)}", "guard": dict(guard), "skipped_over_cap": int(over_cap),
        "version": version, "windows": int(windows), "embedder_version": embedder_version, "chroma_dir": FOLD_CHROMA_DIR,
        "s1_train_store_used": False,
    }
    payload["fingerprint_sha256"] = _fingerprint(payload)
    return payload


def read_fold_store(directory: Path | str, family: str, *, root: Path | None = None) -> FoldRecord:
    """Verify one fold directory: its record, fingerprint, the split it names, the layout and the pointer's version."""
    directory = Path(directory)
    meta_path = directory / FOLD_METADATA_FILE
    if not meta_path.is_file():
        raise FoldStoreError(
            f"{directory.as_posix()} has no {FOLD_METADATA_FILE}: nothing proves it was built from {train_name(family)} "
            "(build it with scripts/build_s2_l2_stores.py)"
        )
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FoldStoreError(f"{meta_path.as_posix()} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("kind") != FOLD_KIND or payload.get("format_version") != FOLD_FORMAT_VERSION:
        raise FoldStoreError(f"{meta_path.as_posix()} is not a format {FOLD_FORMAT_VERSION} S2 fold store record")
    if payload.get("fingerprint_sha256") != _fingerprint(payload):
        raise FoldStoreError(f"{meta_path.as_posix()} does not match its fingerprint: the record was edited or damaged")
    if payload.get("fold") != family or payload.get("built_from") != train_name(family) or payload.get("partition") != "train":
        raise FoldStoreError(
            f"{meta_path.as_posix()} was built for fold {payload.get('fold')!r} from {payload.get('built_from')!r}, not from {train_name(family)} (Audit H-2)"
        )
    guard = payload.get("guard") or {}
    if guard.get("held_out_family_items_in_train") or guard.get("id_overlap_with_test") or guard.get("text_overlap_with_test") or payload.get("s1_train_store_used"):
        raise FoldStoreError(f"{meta_path.as_posix()} records a leakage-guard breach and is refused")
    expected = _manifest_ids_sha(family, root)
    if expected is not None and payload.get("train_ids_sha256") != expected:
        raise FoldStoreError(f"{meta_path.as_posix()} was built from a different {train_name(family)} than the committed manifest (section 2.4)")
    version = payload.get("version")
    if not (isinstance(version, str) and len(version) == 64 and set(version) <= _SHA256_HEX):
        raise FoldStoreError(f"{meta_path.as_posix()}: the version is not a SHA-256 digest")
    pointer = directory / FOLD_CHROMA_DIR / POINTER_FILE
    if not pointer.is_file():
        raise FoldStoreError(f"{directory.as_posix()}: the {FOLD_CHROMA_DIR}/ store or its {POINTER_FILE} is missing")
    try:
        active = json.loads(pointer.read_text(encoding="utf-8")).get("version")
    except (OSError, ValueError, AttributeError) as exc:
        raise FoldStoreError(f"{pointer.as_posix()} is unreadable: {exc}") from exc
    if active != version:
        raise FoldStoreError(f"{pointer.as_posix()} names version {str(active)[:16]}, the record says {version[:16]}: the store changed after the build")
    matrix_sha256 = payload.get("matrix_sha256")
    if matrix_sha256 is not None:  # a store built before Step 7A.4b has no sidecar and no digest
        try:
            verify_sidecar_bytes(directory / FOLD_CHROMA_DIR, version, str(matrix_sha256))
        except MatrixSidecarError as exc:
            raise FoldStoreError(f"{directory.as_posix()}: {exc}") from exc
    return FoldRecord(directory, family, version, int(payload["windows"]), str(payload["train_ids_sha256"]),
                      str(payload["embedder_version"]), str(payload["fingerprint_sha256"]))


def discover_fold_stores(root: Path, template: str, families: Sequence[str] = FAMILIES) -> dict[str, FoldRecord | None]:
    """The verified store of every fold, or None for a fold whose directory does not exist (that fold runs without L2).

    `template` names the fold directory with a `{fold}` placeholder, relative to `root` unless absolute. A directory
    that exists without a valid record is refused (`FoldStoreError`), never used and never treated as missing.
    """
    found: dict[str, FoldRecord | None] = {}
    for family in families:
        directory = Path(template.format(fold=family))
        directory = directory if directory.is_absolute() else Path(root) / directory
        found[family] = read_fold_store(directory, family, root=root) if directory.exists() else None
    return found
