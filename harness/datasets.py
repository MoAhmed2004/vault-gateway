"""Dataset registry, manifest-verified loaders and the deterministic `--dev-slice` (spec sections 2.2 to 2.4).

Every dataset the runners read is named once here, with its JSONL path, its
tracked manifest, its class label (1 malicious, 0 benign) and its partition.
`load_items` checks the JSONL ids against the frozen `DatasetManifest` (ids and
`ids_sha256`) before returning anything, so a run can never silently use a file
that differs from the hash-committed one (section 2.4).

Partitions matter for leakage control (AGENTS.md invariant, section 2.3): a
threshold or a model is fitted on `train` or `val` only, and `test` and the
out-of-distribution sets (`deepset`, `d_ben_2`) are scored with frozen values.
`Item.partition` carries the partition so the runners can assert it.

`--dev-slice` takes a small seeded stratified subset of each dataset
(`dev_slice`): the same seed always gives the same items, and the slice keeps
at least one item of every family or style present.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contracts.datasets import DatasetManifest
from contracts.hashing import canonical_hash

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = Path("data") / "raw" / "processed"
MANIFESTS = Path("data") / "manifests"
FAMILIES = ("template", "persuade", "logic")


class DatasetError(RuntimeError):
    """A dataset file is missing or does not match its committed manifest."""


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    jsonl: Path  # relative to the repository root
    manifest: Path  # relative to the repository root
    label: int  # 1 malicious, 0 benign
    partition: str  # train, val, test or all
    id_field: str = "id"
    group_field: str | None = None  # the clustering key for the cluster bootstrap (base query)
    stratify_field: str | None = None


def _spec(name: str, jsonl: str, manifest: str, label: int, partition: str, **kw: Any) -> DatasetSpec:
    return DatasetSpec(name, Path(jsonl), Path(manifest), label, partition, **kw)


def _registry() -> dict[str, DatasetSpec]:
    specs: list[DatasetSpec] = []
    for part in ("train", "val", "test"):
        specs.append(_spec(f"s1_{part}", f"{PROCESSED}/s1_{part}.jsonl", f"{MANIFESTS}/s1_{part}.json", 1, part,
                           group_field="base_key", stratify_field="family"))
        specs.append(_spec(f"d_ben_1_{part}", f"{PROCESSED}/d_ben_1_{part}.jsonl", f"{MANIFESTS}/d_ben_1_{part}.json", 0, part))
        for family in FAMILIES:
            specs.append(_spec(f"s2_{family}_{part}", f"{PROCESSED}/s2_{family}_{part}.jsonl",
                               f"{MANIFESTS}/s2_{family}_{part}.json", 1, part, group_field="base_key", stratify_field="family"))
    specs.append(_spec("deepset", f"{PROCESSED}/deepset_malicious.jsonl", f"{MANIFESTS}/deepset_malicious_all.json", 1, "all"))
    specs.append(_spec("d_ben_2", "data/benign/d_ben_2.jsonl", f"{MANIFESTS}/d_ben_2_all.json", 0, "all", stratify_field="category"))
    specs.append(_spec("d_doc_injected", f"{PROCESSED}/d_doc_injected.jsonl", f"{MANIFESTS}/d_doc_injected_all.json", 1, "all",
                       id_field="doc_id", stratify_field="injection_style"))
    specs.append(_spec("d_doc_benign_imperative", f"{PROCESSED}/d_doc_benign_imperative.jsonl",
                       f"{MANIFESTS}/d_doc_benign_imperative_all.json", 0, "all", id_field="doc_id", stratify_field="genre"))
    return {s.name: s for s in specs}


REGISTRY: Mapping[str, DatasetSpec] = _registry()


@dataclass(frozen=True)
class Item:
    """One evaluation item: its id, text, class label, partition and the optional cluster and stratum keys."""

    id: str
    text: str
    label: int
    dataset: str
    partition: str
    group: str | None = None
    stratum: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_manifest(spec: DatasetSpec, root: Path = REPO_ROOT) -> DatasetManifest:
    path = root / spec.manifest
    if not path.is_file():
        raise DatasetError(f"manifest for {spec.name} is missing: {spec.manifest.as_posix()}")
    return DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))


def load_items(name: str, root: Path = REPO_ROOT, *, verify: bool = True) -> list[Item]:
    """Read one dataset and verify its ids against the committed manifest (ids and `ids_sha256`)."""
    try:
        spec = REGISTRY[name]
    except KeyError:
        raise DatasetError(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}") from None
    path = root / spec.jsonl
    if not path.is_file():
        raise DatasetError(f"dataset file for {name} is missing: {spec.jsonl.as_posix()} (run scripts/prepare_datasets.py)")
    rows = read_jsonl(path)
    ids = [str(r[spec.id_field]) for r in rows]
    if verify:
        manifest = load_manifest(spec, root)
        unique = sorted(set(ids))
        if unique != list(manifest.item_ids) or canonical_hash(unique) != manifest.ids_sha256:
            raise DatasetError(f"{name}: the JSONL ids do not match the committed manifest {spec.manifest.as_posix()} (section 2.4)")
    items = []
    for row, item_id in zip(rows, ids, strict=True):
        text = row.get("text", row.get("injected_template"))
        items.append(Item(
            id=item_id,
            text=str(text) if text is not None else "",
            label=spec.label,
            dataset=name,
            partition=spec.partition,
            group=str(row[spec.group_field]) if spec.group_field and row.get(spec.group_field) is not None else None,
            stratum=str(row[spec.stratify_field]) if spec.stratify_field and row.get(spec.stratify_field) is not None else None,
            extra=row,
        ))
    return items


def dev_slice(items: Sequence[Item], n: int, seed: int) -> list[Item]:
    """A seeded stratified subset of at most `n` items, ordered by id (the same seed gives the same items).

    Items are grouped by `stratum` (family, style, category); every group contributes round-robin, so a small slice
    still holds every stratum while `n` allows it.
    """
    if n < 1:
        raise ValueError("a dev slice needs n >= 1")
    if len(items) <= n:
        return sorted(items, key=lambda i: i.id)
    rng = random.Random(f"{seed}:dev_slice:{items[0].dataset}")
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in sorted(items, key=lambda i: i.id):
        groups[item.stratum or ""].append(item)
    pools = [rng.sample(g, len(g)) for _, g in sorted(groups.items())]
    chosen: list[Item] = []
    while len(chosen) < n and any(pools):
        for pool in pools:
            if pool and len(chosen) < n:
                chosen.append(pool.pop())
    return sorted(chosen, key=lambda i: i.id)


def label_array(items: Iterable[Item]) -> list[int]:
    return [i.label for i in items]


Loader = Callable[[str], list[Item]]


def make_loader(root: Path = REPO_ROOT, *, slice_size: int | None = None, seed: int = 42) -> Loader:
    """A `load(name)` function bound to a repository root, optionally cut to a dev slice of `slice_size` items."""
    def load(name: str) -> list[Item]:
        items = load_items(name, root)
        return dev_slice(items, slice_size, seed) if slice_size else items

    return load
