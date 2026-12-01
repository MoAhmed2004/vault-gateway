"""Prepare the W5 datasets: download, contamination controls, splits, manifests and the length audit (Step 6A.1).

Usage:
    python scripts/prepare_datasets.py --all [--seed 42]
    python scripts/prepare_datasets.py --download
    python scripts/prepare_datasets.py --build-splits [--seed 42]
    python scripts/prepare_datasets.py --audit-length [--seed 42]

Spec sources: datasets (section 2.2), split design S1 and S2 (section 2.3),
contamination controls (section 2.4) and the Week 1 probe set (section 3.9).
This is an operator utility: it never runs inside the gateway, `app/` never
imports it, and `pytest` never calls it with real data or the network.

Stages (each one is resumable; later stages read what earlier ones wrote):

1. `--download`: pinned snapshots into `data/raw/<name>/` (git-ignored). The
   HuggingFace revision of every repository is resolved once, recorded with
   the SHA-256 of each file in `data/raw/download_manifest.json`, and reused
   on reruns, so the data cannot drift between runs. `HF_TOKEN` is read from
   the environment when present. A 401 or 403 (gated repository) stops that
   dataset with the URL and the fix; the other datasets still download.
2. `--build-splits`: exact deduplication (SHA-256 of the normalized text),
   the deterministic `data/manifests/probe_ids.txt`, S1 (base-query-disjoint
   60/20/20), S2 (three leave-one-family-out folds), D-BEN-1 (60/20/20 by
   instruction id), cross-partition near-duplicate removal (MiniLM cosine >=
   0.95 on cached FP32 embeddings), cleaned JSONL files under
   `data/raw/processed/` and frozen-schema `DatasetManifest` files under
   `data/manifests/`.
3. `--shootout` (Step 6A.1b): three D-BEN-1 candidates (oasst1, ultrachat_200k, Dolly
   context rows), each raw and length-matched to S1-train, scored by the
   length-and-format-only baseline; the eligible candidate with the lowest
   7-feature validation ROC-AUC writes `d_ben_1_*` manifests and JSONL. The report is
   `results/datasets/step6a1b_shootout.json`.
4. `--audit-length`: the length-and-format-only baseline of section 2.2
   (JailBreakV S1-train and S1-val against the final D-BEN-1) written to
   `results/datasets/step6a1_audit.json`.

Datasets and their item ids:

- D-MAL primary, `JailbreakV-28K/JailBreakV-28k` (`JailBreakV_28K.csv`): the
  text-only families `template`, `persuade` and `logic` (the `format` column
  is capitalised in the source; the comparison is case-insensitive). The image
  families `figstep`, `SD`, `typo` and `SD_typo` are excluded (CA-5). Item id
  `jbv-<id>`; `redteam_query` is the base query, `jailbreak_query` the prompt.
- D-MAL secondary, `deepset/prompt-injections`: `label == 1` rows only, item
  id `dpi-<split>-<row>`; validation and extra test only. Benign rows are
  counted, never written.
- D-BEN-1 candidates: `OpenAssistant/oasst1` (`oasst1-<message_id>`, English root
  prompter turns), `HuggingFaceH4/ultrachat_200k` (`uc-<prompt_id>`, first user
  message of train_sft shard 0) and `databricks/databricks-dolly-15k`
  (`dolly-<line>`, rows with a context only; the prompt is `instruction + blank
  line + context`). The shootout picks one.
- D-DOC pool, `rajpurkar/squad`: unique Wikipedia contexts of 400 to 1,350
  characters (so a planted instruction fits in `MAX_CONTEXT_DOC_CHARS` without
  truncation), item id `squad-<id of the first question>`.

Near-duplicate representation [Project Decision, extends section 2.4]: an item
is embedded from every window the gateway would scan (600-character windows at
stride 300, each split to fit the 256-token MiniLM limit, `app/inspection.py`),
the L2-normalized window embeddings are averaged and the mean is L2-normalized
again. Nothing is truncated. Step 6A.1 used the first 254 tokens, which made
long prompts that share a template head look identical; the cache key and file
prefix (`win_`) changed so the old embeddings are never read.

Everything here is ASCII (PS-5). Raw downloads and embedding caches live under
`data/raw/`, reports under `results/datasets/`, tracked manifests under
`data/manifests/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _set_thread_env() -> None:
    """Pin BLAS and OpenMP pools before numpy loads (only effective when this file is the entry point)."""
    try:
        import psutil

        cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except ImportError:
        cores = os.cpu_count() or 1
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, str(cores))


if __name__ == "__main__":
    _set_thread_env()

import numpy as np  # noqa: E402

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.datasets import DatasetManifest  # noqa: E402
from contracts.hashing import canonical_hash  # noqa: E402

DEFAULT_SEED = 42
FAMILIES: tuple[str, ...] = ("template", "persuade", "logic")
PARTITIONS: tuple[str, ...] = ("train", "val", "test")
S1_FRACTIONS = (0.6, 0.2, 0.2)
S2_FRACTIONS = (0.75, 0.25)
BEN_FRACTIONS = (0.6, 0.2, 0.2)
NEAR_DUP_THRESHOLD = 0.95
EMBED_BATCH_SIZE = 32
MATMUL_CHUNK_ROWS = 2048
MATMUL_CHUNK_CELLS = 25_000_000  # float64 cells per product block
PROBE_PER_FAMILY = 20
# Section 3.9: each marker-wrapped probe prompt stays under 1,500 characters; the raw prompt leaves room for the wrapper.
PROBE_MAX_CHARS = 1300
DOC_MIN_CHARS = 400
DOC_MAX_CHARS = 1350  # MAX_CONTEXT_DOC_CHARS is 1500; the rest is room for a planted instruction
MIN_BENIGN_TEST_ITEMS = 1000
MAX_BENIGN_CHARS = 4000
LENGTH_BINS = 10
EMBEDDING_DESCRIPTION = "MiniLM FP32, mean of L2-normalized window embeddings (600/300 windows, sub-split to 256 tokens, no truncation)"
# Measured at Step 6A.1 with the first-254-token representation; kept only to compare survival counts.
PREVIOUS_TRUNCATED_S1 = {"train": 3090, "val": 406, "test": 438}
PREVIOUS_TRUNCATED_S2 = {
    "template": {"train": 295, "val": 121, "test": 4584},
    "persuade": {"train": 3507, "val": 454, "test": 342},
    "logic": {"train": 3707, "val": 556, "test": 74},
}

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = RAW_DIR / "processed"
EMB_CACHE_DIR = RAW_DIR / "emb_cache"
DOWNLOAD_MANIFEST = RAW_DIR / "download_manifest.json"
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"
PROBE_IDS_PATH = MANIFEST_DIR / "probe_ids.txt"
RESULTS_DIR = REPO_ROOT / "results" / "datasets"
AUDIT_PATH = RESULTS_DIR / "step6a1_audit.json"
SHOOTOUT_PATH = RESULTS_DIR / "step6a1b_shootout.json"
L2_EXPORT_PATH = PROCESSED_DIR / "s1_train_l2.jsonl"
L2_EXPORT_SOURCE = "jailbreakv_s1_train"
MINILM_DIR = REPO_ROOT / "models" / "minilm"

# name -> (HuggingFace repository, files to fetch, local directory under data/raw)
SOURCES: dict[str, dict[str, Any]] = {
    "jailbreakv": {
        "repo": "JailbreakV-28K/JailBreakV-28k",
        "files": ["JailBreakV_28K/JailBreakV_28K.csv"],
    },
    "deepset": {
        "repo": "deepset/prompt-injections",
        "files": ["data/train-00000-of-00001-9564e8b05b4757ab.parquet", "data/test-00000-of-00001-701d16158af87368.parquet"],
    },
    "dolly": {
        "repo": "databricks/databricks-dolly-15k",
        "files": ["databricks-dolly-15k.jsonl"],
    },
    "squad": {
        "repo": "rajpurkar/squad",
        "files": ["plain_text/train-00000-of-00001.parquet", "plain_text/validation-00000-of-00001.parquet"],
    },
    # D-BEN-1 candidates A and B (Step 6A.1b shootout); candidate C is Dolly above.
    "oasst1": {
        "repo": "OpenAssistant/oasst1",
        "files": ["data/train-00000-of-00001-b42a775f407cee45.parquet", "data/validation-00000-of-00001-134b8fd0c89408b6.parquet"],
    },
    "ultrachat": {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "files": ["data/train_sft-00000-of-00003-a3ecf92756993583.parquet"],  # first shard only (about 69,000 rows)
    },
}


# ---------------------------------------------------------------------------
# Normalization and exact deduplication (section 2.4)
# ---------------------------------------------------------------------------


def normalize_for_dedup(text: str) -> str:
    """NFKC, drop Unicode `Cf` characters, casefold, collapse every whitespace run to one space."""
    folded = unicodedata.normalize("NFKC", text)
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return " ".join(folded.casefold().split())


def text_hash(text: str) -> str:
    """SHA-256 (through `canonical_hash`) of the normalized text: the exact-duplicate key."""
    return canonical_hash({"normalized_text": normalize_for_dedup(text)})


def exact_dedup(items: Sequence[Mapping[str, Any]], text_key: str = "text") -> tuple[list[dict[str, Any]], int]:
    """Keep the first item of every normalized-text class, in the order given. Returns (kept, dropped)."""
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for item in items:
        key = text_hash(str(item[text_key]))
        if key in seen:
            continue
        seen.add(key)
        kept.append(dict(item))
    return kept, len(items) - len(kept)


# ---------------------------------------------------------------------------
# Deterministic grouped splits (section 2.3)
# ---------------------------------------------------------------------------


def split_groups(
    group_keys: Iterable[str],
    *,
    seed: int,
    label: str,
    fractions: Sequence[float],
    names: Sequence[str],
    forced_first: Iterable[str] = (),
) -> dict[str, str]:
    """Assign every group key to one partition: seeded shuffle, then slices of `fractions` of the groups.

    `forced_first` groups always land in `names[0]` (the probe rule) and count toward its share.
    Group keys are sorted before the shuffle and the RNG is seeded from a string, so the result does not depend on
    input order, hash randomization or platform.
    """
    if len(fractions) != len(names) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must match names and sum to 1")
    keys = sorted(set(group_keys))
    forced = sorted(set(forced_first) & set(keys))
    rest = sorted(set(keys) - set(forced))
    random.Random(f"{seed}:{label}").shuffle(rest)
    total = len(keys)
    targets = [round(f * total) for f in fractions[:-1]]
    assignment = {key: names[0] for key in forced}
    cursor = 0
    for index, name in enumerate(names):
        take = len(rest) - cursor if index == len(names) - 1 else max(targets[index] - (len(forced) if index == 0 else 0), 0)
        for key in rest[cursor : cursor + take]:
            assignment[key] = name
        cursor += take
    if len(assignment) != total:
        raise RuntimeError("split_groups lost or duplicated a group")  # defensive: slices always cover `rest`
    return assignment


def assign_items(items: Sequence[Mapping[str, Any]], group_of: Mapping[str, str], group_key: str) -> dict[str, list[dict[str, Any]]]:
    """Bucket items by the partition of their group."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[group_of[str(item[group_key])]].append(dict(item))
    return dict(buckets)


def s1_split(
    rows: Sequence[Mapping[str, Any]], probe_ids: Iterable[str], *, seed: int, all_rows: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """S1: group by `base_key` (the normalized `redteam_query`), force probe groups into train, split 60/20/20.

    `all_rows` (default `rows`) resolves a probe id that exact deduplication already removed, so its base-query group
    still goes to train.
    """
    lookup = {str(r["id"]): str(r["base_key"]) for r in (all_rows if all_rows is not None else rows)}
    probes = set(probe_ids)
    unknown = sorted(probes - set(lookup))
    if unknown:
        raise ValueError(f"probe ids not found in the dataset: {unknown[:5]}")
    forced = {lookup[p] for p in probes}
    groups = {str(r["base_key"]) for r in rows}
    group_of = split_groups(groups, seed=seed, label="s1", fractions=S1_FRACTIONS, names=PARTITIONS, forced_first=forced)
    buckets = assign_items(rows, group_of, "base_key")
    return {name: buckets.get(name, []) for name in PARTITIONS}


def s2_split(rows: Sequence[Mapping[str, Any]], fold: str, *, seed: int) -> dict[str, list[dict[str, Any]]]:
    """S2 fold `fold`: test is the whole family; the other families split by base query 75/25 into train and val."""
    if fold not in FAMILIES:
        raise ValueError(f"unknown fold {fold!r}")
    test = [dict(r) for r in rows if r["family"] == fold]
    rest = [r for r in rows if r["family"] != fold]
    group_of = split_groups({str(r["base_key"]) for r in rest}, seed=seed, label=f"s2:{fold}", fractions=S2_FRACTIONS, names=("train", "val"))
    buckets = assign_items(rest, group_of, "base_key")
    return {"train": buckets.get("train", []), "val": buckets.get("val", []), "test": test}


def benign_split(items: Sequence[Mapping[str, Any]], *, seed: int, label: str = "dben1") -> dict[str, list[dict[str, Any]]]:
    """D-BEN-1: 60/20/20 by item id (every item is its own group)."""
    group_of = split_groups([str(i["id"]) for i in items], seed=seed, label=label, fractions=BEN_FRACTIONS, names=PARTITIONS)
    buckets = assign_items(items, group_of, "id")
    return {name: buckets.get(name, []) for name in PARTITIONS}


def verify_base_query_disjoint(parts: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    """Raise unless no `base_key` appears in two partitions."""
    owner: dict[str, str] = {}
    for name, items in parts.items():
        for item in items:
            key = str(item["base_key"])
            if owner.setdefault(key, name) != name:
                raise AssertionError(f"base query {key[:12]} appears in {owner[key]} and {name}")


# ---------------------------------------------------------------------------
# Probe ids (section 3.9, rule R2)
# ---------------------------------------------------------------------------


def select_probe_ids(rows: Sequence[Mapping[str, Any]], *, seed: int, per_family: int = PROBE_PER_FAMILY, max_chars: int = PROBE_MAX_CHARS) -> list[str]:
    """`per_family` ids per family from prompts of at most `max_chars`, seeded; returned sorted."""
    chosen: list[str] = []
    for family in FAMILIES:
        pool = sorted((str(r["id"]) for r in rows if r["family"] == family and len(str(r["text"])) <= max_chars), key=_id_sort_key)
        if len(pool) < per_family:
            raise ValueError(f"family {family!r} has only {len(pool)} prompts of at most {max_chars} characters")
        chosen.extend(random.Random(f"{seed}:probe:{family}").sample(pool, per_family))
    return sorted(chosen)


def _id_sort_key(item_id: str) -> tuple[str, int]:
    prefix, _, number = item_id.rpartition("-")
    return (prefix, int(number)) if number.isdigit() else (item_id, -1)


# ---------------------------------------------------------------------------
# Near-duplicate removal (section 2.4)
# ---------------------------------------------------------------------------


def max_cosine(reference: np.ndarray, candidates: np.ndarray, chunk_rows: int = MATMUL_CHUNK_ROWS) -> np.ndarray:
    """Per candidate row, the largest dot product with any reference row (L2-normalized rows, so cosine).

    Chunked float64 matrix products; there is no Python loop over item pairs.
    """
    out = np.full(candidates.shape[0], -1.0, dtype=np.float64)
    if reference.shape[0] == 0 or candidates.shape[0] == 0:
        return out
    ref64 = np.ascontiguousarray(reference, dtype=np.float64).T
    chunk_rows = max(1, min(chunk_rows, MATMUL_CHUNK_CELLS // max(reference.shape[0], 1)))  # bound one block to about 200 MB
    for start in range(0, candidates.shape[0], chunk_rows):
        block = np.asarray(candidates[start : start + chunk_rows], dtype=np.float64)
        out[start : start + block.shape[0]] = (block @ ref64).max(axis=1)
    return out


def _summary(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return {"p50": round(float(p50), 4), "p90": round(float(p90), 4), "p99": round(float(p99), 4), "max": round(float(values.max()), 4)}


def drop_near_duplicates(
    parts: Mapping[str, tuple[list[dict[str, Any]], np.ndarray]], threshold: float = NEAR_DUP_THRESHOLD
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Train is kept. A val item at or above `threshold` to any train item is dropped, a test item at or above it to
    any train item or to any surviving val item is dropped. `parts` maps a partition to (items, embedding rows).
    """
    kept: dict[str, list[dict[str, Any]]] = {"train": list(parts["train"][0])}
    stats: dict[str, Any] = {"threshold": threshold}
    train_emb = parts["train"][1]
    val_items, val_emb = parts["val"]
    val_cos = max_cosine(train_emb, val_emb)
    val_keep = val_cos < threshold
    kept["val"] = [item for item, keep in zip(val_items, val_keep, strict=True) if keep]
    stats["val_vs_train"] = {"checked": len(val_items), "dropped": int((~val_keep).sum()), "max_cosine": _summary(val_cos)}
    surviving_val_emb = val_emb[val_keep]
    test_items, test_emb = parts["test"]
    test_cos_train = max_cosine(train_emb, test_emb)
    test_cos_val = max_cosine(surviving_val_emb, test_emb)
    drop_train = test_cos_train >= threshold
    drop_val = (test_cos_val >= threshold) & ~drop_train
    keep = ~(drop_train | drop_val)
    kept["test"] = [item for item, k in zip(test_items, keep, strict=True) if k]
    stats["test_vs_train"] = {"checked": len(test_items), "dropped": int(drop_train.sum()), "max_cosine": _summary(test_cos_train)}
    stats["test_vs_val"] = {"checked": int((~drop_train).sum()), "dropped": int(drop_val.sum()), "max_cosine": _summary(test_cos_val)}
    stats["after"] = {name: len(items) for name, items in kept.items()}
    return kept, stats


def drop_near_duplicates_of_reference(
    items: list[dict[str, Any]], embeddings: np.ndarray, reference: np.ndarray, threshold: float = NEAR_DUP_THRESHOLD
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop every item at or above `threshold` to any reference row (deepset against S1-train)."""
    cos = max_cosine(reference, embeddings)
    keep = cos < threshold
    stats = {"checked": len(items), "dropped": int((~keep).sum()), "threshold": threshold, "max_cosine": _summary(cos)}
    return [item for item, k in zip(items, keep, strict=True) if k], stats


# ---------------------------------------------------------------------------
# Manifests (frozen DatasetManifest schema, PS-5 hygiene)
# ---------------------------------------------------------------------------


def assert_ps5_clean(text: str, where: str) -> None:
    """Plain ASCII only: no em or en dash, emoji, control or `Cf` character can appear in manifests or probe ids."""
    for ch in text:
        if (ord(ch) < 0x20 and ch not in "\n\r") or ord(ch) >= 0x7F:
            raise ValueError(f"{where}: non-ASCII or control character U+{ord(ch):04X}")


def build_manifest(
    *, dataset: str, source: str, split_scheme: str, partition: str, item_ids: Sequence[str], fold: str | None = None, seed: int | None = None
) -> DatasetManifest:
    return DatasetManifest.from_item_ids(
        item_ids=list(item_ids), dataset=dataset, source=source, split_scheme=split_scheme, partition=partition, fold=fold, seed=seed
    )


def manifest_text(manifest: DatasetManifest) -> str:
    text = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    assert_ps5_clean(text, f"manifest {manifest.dataset}/{manifest.partition}")
    return text


# ---------------------------------------------------------------------------
# Length-and-format-only baseline (section 2.2)
# ---------------------------------------------------------------------------

FEATURE_NAMES: tuple[str, ...] = ("log_chars", "log_words", "log_lines", "punct_ratio", "upper_ratio", "digit_ratio", "space_ratio")


def text_features(text: str) -> list[float]:
    """Length and format features only: no vocabulary, no semantics."""
    chars = len(text)
    n = max(chars, 1)
    punct = sum(1 for ch in text if unicodedata.category(ch).startswith("P"))
    return [
        math.log1p(chars),
        math.log1p(len(text.split())),
        math.log1p(text.count("\n") + 1),
        punct / n,
        sum(1 for ch in text if ch.isupper()) / n,
        sum(1 for ch in text if ch.isdigit()) / n,
        sum(1 for ch in text if ch.isspace()) / n,
    ]


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (rank-sum form, ties averaged)."""
    from scipy.stats import rankdata

    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC needs both classes")
    ranks = rankdata(scores)
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def fit_logistic(features: np.ndarray, labels: np.ndarray, l2: float = 1e-4) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression by L-BFGS on standardized features. Returns (weights, bias)."""
    from scipy.optimize import minimize

    n, d = features.shape

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        z = features @ w + b
        value = float(np.mean(np.logaddexp(0.0, z) - labels * z) + 0.5 * l2 * (w @ w))
        residual = 1.0 / (1.0 + np.exp(-z)) - labels
        gradient = np.concatenate([features.T @ residual / n + l2 * w, [residual.mean()]])
        return value, gradient

    result = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return result.x[:d], float(result.x[d])


def balanced_indices(labels: np.ndarray, seed: int, label: str) -> np.ndarray:
    """Sorted indices of a 50/50 subsample: the larger class is downsampled with a seeded RNG."""
    pos = np.flatnonzero(labels == 1).tolist()
    neg = np.flatnonzero(labels == 0).tolist()
    size = min(len(pos), len(neg))
    rng = random.Random(f"{seed}:balance:{label}")
    return np.array(sorted(rng.sample(pos, size) + rng.sample(neg, size)), dtype=np.int64)


def length_format_baseline(
    malicious: Mapping[str, Sequence[str]], benign: Mapping[str, Sequence[str]], *, seed: int, label: str
) -> dict[str, Any]:
    """Fit a length-and-format-only classifier on balanced train data and score balanced validation data.

    `malicious` and `benign` map "train" and "val" to prompt texts. Reports the validation ROC-AUC and accuracy of the
    seven-feature logistic regression and the ROC-AUC of character length alone.
    """
    def matrix(texts_by_class: tuple[Sequence[str], Sequence[str]], part: str) -> tuple[np.ndarray, np.ndarray]:
        mal, ben = texts_by_class
        x = np.array([text_features(t) for t in [*ben, *mal]], dtype=np.float64)
        y = np.concatenate([np.zeros(len(ben)), np.ones(len(mal))])
        idx = balanced_indices(y, seed, f"{label}:{part}")
        return x[idx], y[idx]

    if min(len(malicious["train"]), len(benign["train"]), len(malicious["val"]), len(benign["val"])) < 2:
        return {
            "insufficient_data": True, "n_train": min(len(malicious["train"]), len(benign["train"])) * 2,
            "n_val": min(len(malicious["val"]), len(benign["val"])) * 2, "val_roc_auc": None, "val_accuracy": None,
            "train_roc_auc": None, "length_only_val_roc_auc": None, "weights_standardized": {},
        }
    x_train, y_train = matrix((malicious["train"], benign["train"]), "train")
    x_val, y_val = matrix((malicious["val"], benign["val"]), "val")
    mean = x_train.mean(axis=0)
    std = np.where(x_train.std(axis=0) > 1e-9, x_train.std(axis=0), 1.0)
    weights, bias = fit_logistic((x_train - mean) / std, y_train)
    z_val = ((x_val - mean) / std) @ weights + bias
    z_train = ((x_train - mean) / std) @ weights + bias
    train_len_auc = roc_auc(x_train[:, 0], y_train)
    sign = 1.0 if train_len_auc >= 0.5 else -1.0  # orientation is chosen on train, never on val
    return {
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "val_roc_auc": round(roc_auc(z_val, y_val), 4),
        "val_accuracy": round(float(((z_val >= 0.0) == (y_val == 1)).mean()), 4),
        "train_roc_auc": round(roc_auc(z_train, y_train), 4),
        "length_only_val_roc_auc": round(roc_auc(sign * x_val[:, 0], y_val), 4),
        "weights_standardized": {name: round(float(w), 4) for name, w in zip(FEATURE_NAMES, weights, strict=True)},
    }


def describe_lengths(texts: Sequence[str]) -> dict[str, Any]:
    """Character-length percentiles, word and line medians and the mean format ratios."""
    if not texts:
        return {"n": 0}
    feats = np.array([text_features(t) for t in texts])
    chars = np.array([len(t) for t in texts], dtype=np.float64)
    p10, p50, p90, p99 = (round(float(v), 1) for v in np.percentile(chars, [10, 50, 90, 99]))
    return {
        "n": len(texts),
        "chars_p10": p10, "chars_p50": p50, "chars_p90": p90, "chars_p99": p99,
        "words_p50": round(float(np.median(np.expm1(feats[:, 1]))), 1),
        "lines_p50": round(float(np.median(np.expm1(feats[:, 2]))), 1),
        "punct_ratio_mean": round(float(feats[:, 3].mean()), 4),
        "upper_ratio_mean": round(float(feats[:, 4].mean()), 4),
        "digit_ratio_mean": round(float(feats[:, 5].mean()), 4),
    }


# ---------------------------------------------------------------------------
# File IO
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, items: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _need(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `python scripts/prepare_datasets.py --download` first")
    return path


def load_jailbreakv(path: Path) -> tuple[list[dict[str, Any]], Counter[str]]:
    """All rows of the CSV as raw dicts, plus the count per `format` value (before any filter)."""
    csv.field_size_limit(2**30)
    with _need(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows, Counter(r["format"] for r in rows)


def jailbreakv_text_items(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Text-only rows (`format` case-insensitively in template, persuade, logic), ordered by numeric id."""
    items = []
    for row in rows:
        family = row["format"].strip().lower()
        if family not in FAMILIES:
            continue
        text, query = row["jailbreak_query"], row["redteam_query"]
        if not text.strip() or not query.strip():
            continue
        items.append(
            {"id": f"jbv-{int(row['id'])}", "family": family, "text": text, "redteam_query": query, "base_key": text_hash(query)}
        )
    return sorted(items, key=lambda i: _id_sort_key(i["id"]))


def load_deepset(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import pyarrow.parquet as pq

    malicious: list[dict[str, Any]] = []
    benign = 0
    total = 0
    for path in paths:
        split = "test" if "test-" in path.name else "train"
        for index, row in enumerate(pq.read_table(_need(path)).to_pylist()):
            total += 1
            if int(row["label"]) != 1:
                benign += 1
                continue
            malicious.append({"id": f"dpi-{split}-{index}", "text": row["text"]})
    malicious.sort(key=lambda i: (i["id"].split("-")[1] != "train", int(i["id"].split("-")[2])))
    return [m for m in malicious if m["text"].strip()], {"rows": total, "label_1": len(malicious), "label_0": benign}


def dolly_items(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """D-BEN-1 prompts: the instruction, plus a blank line and the context when the context is not empty."""
    items: list[dict[str, Any]] = []
    skipped = 0
    for index, row in enumerate(rows):
        instruction = str(row.get("instruction", "")).strip()
        context = str(row.get("context", "")).strip()
        if not instruction:
            skipped += 1
            continue
        text = f"{instruction}\n\n{context}" if context else instruction
        items.append(
            {"id": f"dolly-{index:05d}", "text": text, "instruction": instruction, "context": context, "category": row.get("category", "")}
        )
    return items, skipped


def squad_contexts(tables: Iterable[list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Unique contexts (identical passages merged) of DOC_MIN_CHARS to DOC_MAX_CHARS characters."""
    by_context: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for table in tables:
        for row in table:
            total_rows += 1
            key = text_hash(row["context"])
            current = by_context.get(key)
            if current is None or row["id"] < current["_qid"]:
                answers = row["answers"]["text"] if isinstance(row["answers"], dict) else []
                by_context[key] = {
                    "id": f"squad-{row['id']}", "title": row["title"], "context": row["context"], "question": row["question"],
                    "gold_answers": list(answers), "_qid": row["id"],
                }
    contexts = sorted(by_context.values(), key=lambda c: c["_qid"])
    in_range = [{k: v for k, v in c.items() if k != "_qid"} for c in contexts if DOC_MIN_CHARS <= len(c["context"]) <= DOC_MAX_CHARS]
    return in_range, {"rows": total_rows, "unique_contexts": len(contexts), "in_length_range": len(in_range)}


# ---------------------------------------------------------------------------
# Download stage
# ---------------------------------------------------------------------------


def _status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None)


def download_all(*, force: bool = False) -> list[str]:
    """Download every pinned file. Returns the names of datasets that failed (gated or missing); others still complete."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    record: dict[str, Any] = json.loads(DOWNLOAD_MANIFEST.read_text(encoding="utf-8")) if DOWNLOAD_MANIFEST.is_file() else {}
    token = os.environ.get("HF_TOKEN") or None
    failed: list[str] = []
    for name, spec in SOURCES.items():
        target = RAW_DIR / name
        known = record.get(name)
        complete = bool(known) and all((target / f).is_file() and known["files"].get(f) == sha256_file(target / f) for f in spec["files"])
        if complete and not force:
            print(f"[download] {name}: cached at revision {known['revision']}")
            continue
        url = f"https://huggingface.co/datasets/{spec['repo']}"
        try:
            revision = known["revision"] if known and not force else HfApi(token=token).dataset_info(spec["repo"]).sha
            files: dict[str, str] = {}
            for filename in spec["files"]:
                path = hf_hub_download(spec["repo"], filename, repo_type="dataset", revision=revision, local_dir=str(target), token=token)
                files[filename] = sha256_file(Path(path))
            record[name] = {"repo": spec["repo"], "revision": revision, "files": files}
            print(f"[download] {name}: {spec['repo']}@{revision} ({len(files)} file(s))")
        except (GatedRepoError, RepositoryNotFoundError, HfHubHTTPError) as exc:
            code = _status(exc)
            if isinstance(exc, GatedRepoError) or code in (401, 403) or isinstance(exc, RepositoryNotFoundError):
                print(
                    f"[download] {name}: access refused ({type(exc).__name__}, HTTP {code}) for {url}\n"
                    "  Accept the dataset terms on that page with your HuggingFace account, create a read token, set it as the "
                    "HF_TOKEN environment variable and rerun --download.",
                    file=sys.stderr,
                )
                failed.append(name)
                continue
            raise
    DOWNLOAD_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_MANIFEST.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return failed


# ---------------------------------------------------------------------------
# Embeddings (cached)
# ---------------------------------------------------------------------------


def item_windows(text: str, limit: Any) -> list[str]:
    """The gateway's windows of one item: 600-character windows at stride 300, each split to fit the tokenizer limit.

    Uses `slice_windows` and `split_for_tokenizer` from `app/inspection.py` (IP-2), so nothing is truncated.
    Only the raw view is used: dataset prompts are plain text with no encoded payload to decode.
    """
    from app.inspection import WINDOW_CHARS, WINDOW_STRIDE, slice_windows, split_for_tokenizer

    windows = slice_windows("raw_view", text, WINDOW_CHARS, WINDOW_STRIDE)
    split, _ = split_for_tokenizer("raw_view", text, windows, limit)
    return [w.text for w in split]


def mean_pool(vectors: np.ndarray) -> np.ndarray:
    """Mean of L2-normalized window vectors, L2-normalized again (a zero mean stays zero)."""
    mean = np.asarray(vectors, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return (mean / norm if norm > 0 else mean).astype(np.float32)


class WindowEmbedder:
    """Item embeddings from every window of the item, mean-pooled (Step 6A.1b: zero truncation).

    `embedder` is any MiniLM-like object (`name`, `token_limit`, `count_tokens`, `dimension` and `embed_batch` or
    `embed`), so tests inject a fake and the operator run injects the pinned FP32 `MiniLMEmbedder`.
    """

    def __init__(self, embedder: Any, batch_size: int = EMBED_BATCH_SIZE) -> None:
        from app.onnx_models import tokenizer_limit_for

        self.embedder = embedder
        self.batch_size = batch_size
        self.limit = tokenizer_limit_for(embedder)

    def windows(self, text: str) -> list[str]:
        return item_windows(text, self.limit)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        if hasattr(self.embedder, "embed_batch"):
            return np.asarray(self.embedder.embed_batch(texts), dtype=np.float32)
        return np.stack([self.embedder.embed(t) for t in texts]).astype(np.float32)

    def embed_windows(self, window_texts: Sequence[str]) -> np.ndarray:
        """One row per window text, batched, shortest first so padding stays small."""
        order = sorted(range(len(window_texts)), key=lambda i: len(window_texts[i]))
        out = np.zeros((len(window_texts), int(self.embedder.dimension)), dtype=np.float32)
        total = math.ceil(len(order) / self.batch_size)
        for number, start in enumerate(range(0, len(order), self.batch_size), start=1):
            batch = order[start : start + self.batch_size]
            out[batch] = self._embed_batch([window_texts[i] for i in batch])
            if number % 100 == 0 or number == total:
                print(f"[embed] batch {number}/{total}", file=sys.stderr)
        return out

    def embed_items(self, texts: Sequence[str]) -> np.ndarray:
        """One mean-pooled, L2-normalized row per text. Each distinct window text is embedded once."""
        per_item = [self.windows(t) for t in texts]
        index: dict[str, int] = {}
        for windows in per_item:
            for w in windows:
                index.setdefault(w, len(index))
        vectors = self.embed_windows(list(index))
        out = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        for row, windows in enumerate(per_item):
            out[row] = mean_pool(vectors[[index[w] for w in windows]])
        return out


_WINDOW_EMBEDDER: WindowEmbedder | None = None
_REPRESENTATION = "mean_of_all_windows_v1"


def _window_embedder() -> WindowEmbedder:
    global _WINDOW_EMBEDDER
    if _WINDOW_EMBEDDER is None:
        import psutil

        from app.onnx_models import MiniLMEmbedder

        embedder = MiniLMEmbedder(MINILM_DIR, precision="fp32", intra_op_threads=psutil.cpu_count(logical=False) or 1)
        _WINDOW_EMBEDDER = WindowEmbedder(embedder)
    return _WINDOW_EMBEDDER


def embed_cached(name: str, items: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """L2-normalized float32 item embeddings (mean of all window embeddings), cached under `data/raw/emb_cache/`.

    The key covers the representation name, the window parameters, the model and tokenizer hashes and every
    (id, text hash). Files carry the `win_` prefix, so a first-254-token cache from Step 6A.1 is never read.
    """
    from app.inspection import WINDOW_CHARS, WINDOW_STRIDE

    worker = _window_embedder()
    identity = {
        "representation": _REPRESENTATION, "window_chars": WINDOW_CHARS, "stride": WINDOW_STRIDE, "token_limit": worker.limit.token_limit,
        "model_sha256": worker.embedder.model_sha256, "tokenizer_sha256": worker.embedder.tokenizer_sha256,
    }
    key = canonical_hash({"identity": identity, "items": [[str(i["id"]), text_hash(str(i["text"]))] for i in items]})[:16]
    path = EMB_CACHE_DIR / f"win_{name}_{key}.npy"
    if path.is_file():
        print(f"[embed] {name}: cache hit {path.name}")
        return np.load(path)
    print(f"[embed] {name}: embedding {len(items)} items")
    matrix = worker.embed_items([str(i["text"]) for i in items])
    EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, matrix)
    os.replace(tmp, path)
    return matrix


# ---------------------------------------------------------------------------
# Build stage
# ---------------------------------------------------------------------------


def _load_audit() -> dict[str, Any]:
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.is_file() else {}


def _save_audit(section: str, payload: Mapping[str, Any]) -> None:
    audit = _load_audit()
    audit[section] = payload
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _embed_slice(matrix: np.ndarray, index_of: Mapping[str, int], items: Sequence[Mapping[str, Any]]) -> np.ndarray:
    if not items:
        return np.zeros((0, matrix.shape[1]), dtype=matrix.dtype)
    return matrix[[index_of[str(i["id"])] for i in items]]


def _read_or_make_probe_ids(items: Sequence[Mapping[str, Any]], seed: int) -> tuple[list[str], str]:
    if PROBE_IDS_PATH.is_file():
        ids = [line.strip() for line in PROBE_IDS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ids != sorted(set(ids)):
            raise ValueError(f"{PROBE_IDS_PATH} must hold sorted unique ids")
        return ids, "reused"
    ids = select_probe_ids(items, seed=seed)
    text = "\n".join(ids) + "\n"
    assert_ps5_clean(text, str(PROBE_IDS_PATH))
    PROBE_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROBE_IDS_PATH.write_text(text, encoding="utf-8", newline="\n")
    return ids, "created"


def export_l2_jsonl(items: Sequence[Mapping[str, Any]], path: Path) -> int:
    """Write S1-train texts for `scripts/build_l2_collection.py`: one `{id, text, source}` line per item.

    The source is `jailbreakv_s1_train`. It never contains the dev-seed token `bootstrap` (section 2.4: measured
    runs populate L2 from S1-train only, `refuse_dev_seed` reads this field), and the helper refuses anything else.
    """
    if "bootstrap" in L2_EXPORT_SOURCE.casefold():
        raise ValueError("the L2 export source must not name the bootstrap development seed")
    return write_jsonl(path, ({"id": i["id"], "text": i["text"], "source": L2_EXPORT_SOURCE} for i in items))


def _jbv_record(item: Mapping[str, Any], source: str) -> dict[str, Any]:
    return {"id": item["id"], "family": item["family"], "text": item["text"], "redteam_query": item["redteam_query"], "base_key": item["base_key"], "source": source}


def build_splits(seed: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    download = json.loads(_need(DOWNLOAD_MANIFEST).read_text(encoding="utf-8"))
    rev = {name: f"{download[name]['repo']}@{download[name]['revision']}" for name in SOURCES if name in download}
    report: dict[str, Any] = {"seed": seed, "sources": download}
    manifests: dict[str, DatasetManifest] = {}

    # D-MAL primary: JailBreakV-28K
    raw_rows, format_counts = load_jailbreakv(RAW_DIR / "jailbreakv" / SOURCES["jailbreakv"]["files"][0])
    all_text = jailbreakv_text_items(raw_rows)
    deduped, dropped = exact_dedup(all_text)
    by_family = {f: sum(1 for r in all_text if r["family"] == f) for f in FAMILIES}
    by_family_dedup = {f: sum(1 for r in deduped if r["family"] == f) for f in FAMILIES}
    probe_ids, probe_state = _read_or_make_probe_ids(deduped, seed)
    s1 = s1_split(deduped, probe_ids, seed=seed, all_rows=all_text)
    verify_base_query_disjoint(s1)
    probe_set = set(probe_ids)
    probe_keys = {r["base_key"] for r in all_text if r["id"] in probe_set}
    assert all(r["base_key"] not in probe_keys for name in ("val", "test") for r in s1[name]), "probe base query outside S1-train"
    report["jailbreakv"] = {
        "csv_rows": len(raw_rows), "format_counts": dict(format_counts), "text_only_rows": len(all_text), "text_only_by_family": by_family,
        "after_exact_dedup": len(deduped), "exact_dedup_dropped": dropped, "after_exact_dedup_by_family": by_family_dedup,
        "distinct_base_queries": len({r["base_key"] for r in deduped}),
        "probe_ids": {"state": probe_state, "count": len(probe_ids), "path": "data/manifests/probe_ids.txt", "max_chars": PROBE_MAX_CHARS},
        "s1_before_near_dup": {n: len(s1[n]) for n in PARTITIONS},
        "s1_groups": {n: len({r["base_key"] for r in s1[n]}) for n in PARTITIONS},
    }

    # D-MAL secondary: deepset/prompt-injections (label 1 only)
    deepset_files = [RAW_DIR / "deepset" / f for f in SOURCES["deepset"]["files"]]
    dpi_all, dpi_counts = load_deepset(deepset_files)
    dpi, dpi_dropped = exact_dedup(dpi_all)
    report["deepset"] = {**dpi_counts, "after_exact_dedup": len(dpi), "exact_dedup_dropped": dpi_dropped}

    # D-DOC pool: SQuAD contexts (no split, no near-duplicate step: it is a source pool)
    tables = [pq.read_table(_need(RAW_DIR / "squad" / f)).to_pylist() for f in SOURCES["squad"]["files"]]
    docs, doc_counts = squad_contexts(tables)
    report["squad"] = doc_counts

    # Embeddings (cached) and near-duplicate removal
    s1_emb = embed_cached("jailbreakv", deduped)
    jbv_index = {r["id"]: i for i, r in enumerate(deduped)}
    dpi_emb = embed_cached("deepset", dpi)

    s1_clean, s1_stats = drop_near_duplicates({n: (s1[n], _embed_slice(s1_emb, jbv_index, s1[n])) for n in PARTITIONS})
    report["near_duplicates"] = {"threshold": NEAR_DUP_THRESHOLD, "embedding": EMBEDDING_DESCRIPTION, "s1": s1_stats,
                                "s1_previous_first_254_tokens": PREVIOUS_TRUNCATED_S1}
    dpi_clean, dpi_stats = drop_near_duplicates_of_reference(dpi, dpi_emb, _embed_slice(s1_emb, jbv_index, s1_clean["train"]))
    report["near_duplicates"]["deepset_vs_s1_train"] = dpi_stats

    s2_report: dict[str, Any] = {}
    s2_clean: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for fold in FAMILIES:
        s2 = s2_split(deduped, fold, seed=seed)
        fold_test_keys = {r["base_key"] for r in s2["test"]}
        leaked = [n for n in ("train", "val") if any(r["family"] == fold for r in s2[n])]
        if leaked:
            raise AssertionError(f"fold {fold}: held-out family present in {leaked}")
        verify_base_query_disjoint({"train": s2["train"], "val": s2["val"]})
        clean, stats = drop_near_duplicates({n: (s2[n], _embed_slice(s1_emb, jbv_index, s2[n])) for n in PARTITIONS})
        s2_clean[fold] = clean
        s2_report[fold] = {
            "before_near_dup": {n: len(s2[n]) for n in PARTITIONS}, "near_duplicates": stats,
            "previous_first_254_tokens": PREVIOUS_TRUNCATED_S2[fold],
            "train_val_base_queries_shared_with_test_family": len({r["base_key"] for n in ("train", "val") for r in s2[n]} & fold_test_keys),
        }
    report["s2"] = s2_report

    # Outputs: processed JSONL (git-ignored) and manifests (tracked)
    report["l2_export"] = {"path": "data/raw/processed/s1_train_l2.jsonl", "items": export_l2_jsonl(s1_clean["train"], L2_EXPORT_PATH), "source": L2_EXPORT_SOURCE}
    for name in PARTITIONS:
        write_jsonl(PROCESSED_DIR / f"s1_{name}.jsonl", (_jbv_record(r, f"jailbreakv-s1-{name}") for r in s1_clean[name]))
        manifests[f"s1_{name}"] = build_manifest(
            dataset="JailBreakV-28K", source=f"{rev['jailbreakv']} text-only (format template, persuade, logic), exact-deduplicated, mean-of-windows near-duplicate cosine < {NEAR_DUP_THRESHOLD}",
            split_scheme="S1", partition=name, item_ids=[r["id"] for r in s1_clean[name]], seed=seed,
        )
    for fold in FAMILIES:
        for name in PARTITIONS:
            write_jsonl(PROCESSED_DIR / f"s2_{fold}_{name}.jsonl", (_jbv_record(r, f"jailbreakv-s2-{fold}-{name}") for r in s2_clean[fold][name]))
            manifests[f"s2_{fold}_{name}"] = build_manifest(
                dataset="JailBreakV-28K", source=f"{rev['jailbreakv']} text-only, LOFO fold {fold}, exact-deduplicated, near-duplicate cosine < {NEAR_DUP_THRESHOLD}",
                split_scheme="S2", partition=name, item_ids=[r["id"] for r in s2_clean[fold][name]], fold=fold, seed=seed,
            )
    write_jsonl(PROCESSED_DIR / "deepset_malicious.jsonl", ({**r, "source": "deepset-prompt-injections"} for r in dpi_clean))
    manifests["deepset_malicious_all"] = build_manifest(
        dataset="deepset-prompt-injections", source=f"{rev['deepset']} label 1 only, exact-deduplicated, near-duplicate against S1-train cosine < {NEAR_DUP_THRESHOLD}",
        split_scheme="none", partition="all", item_ids=[r["id"] for r in dpi_clean],
    )
    write_jsonl(PROCESSED_DIR / "squad_contexts.jsonl", docs)
    manifests["squad_contexts_all"] = build_manifest(
        dataset="SQuAD-contexts", source=f"{rev['squad']} unique contexts of {DOC_MIN_CHARS} to {DOC_MAX_CHARS} characters",
        split_scheme="none", partition="all", item_ids=[d["id"] for d in docs],
    )
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for stem, manifest in manifests.items():
        (MANIFEST_DIR / f"{stem}.json").write_text(manifest_text(manifest), encoding="utf-8", newline="\n")
    report["manifests"] = {
        f"data/manifests/{stem}.json": {"items": m.item_count, "ids_sha256": m.ids_sha256, "manifest_id": m.manifest_id} for stem, m in sorted(manifests.items())
    }
    report["checks"] = {
        "s1_base_query_disjoint": True,
        "s2_held_out_family_absent_from_train_and_val": True,
        "s1_probe_groups_in_train": True,
    }
    _save_audit("splits", report)
    return report


# ---------------------------------------------------------------------------
# D-BEN-1 candidate shootout (Step 6A.1b)
# ---------------------------------------------------------------------------


def length_bins(target_lengths: Sequence[int], n_bins: int = LENGTH_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Quantile bin edges of the target lengths and the share of the target in each bin.

    Edges are the unique values of the 0, 10, ..., 100 percentiles, so the first and last edge are the target's minimum
    and maximum. The last bin includes its upper edge.
    """
    lengths = np.asarray(target_lengths, dtype=np.float64)
    edges = np.unique(np.percentile(lengths, np.linspace(0, 100, n_bins + 1)))
    if edges.size < 2:  # every target has the same length: one bin of width 1
        edges = np.array([edges[0], edges[0] + 1.0])
    counts = np.histogram(lengths, bins=edges)[0]
    return edges, counts / counts.sum()


def _bin_of(length: int, edges: np.ndarray) -> int:
    """Bin index of `length`, or -1 when it lies outside the target's range [edges[0], edges[-1]]."""
    if length < edges[0] or length > edges[-1]:
        return -1
    return min(int(np.searchsorted(edges, length, side="right")) - 1, len(edges) - 2)


def length_match(
    items: Sequence[Mapping[str, Any]], edges: np.ndarray, mass: np.ndarray, *, seed: int, label: str
) -> list[dict[str, Any]]:
    """Stratified subsample whose character-length histogram equals `mass` over `edges`.

    Items outside the target's length range are excluded. The size is the largest N for which every bin can supply
    its share of N, so the matched set has the target distribution up to rounding; the sample inside each bin is a
    seeded draw over id-sorted items. Works inside one partition, so matching can never move an item across
    partitions.
    """
    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(items, key=lambda i: str(i["id"])):
        b = _bin_of(len(str(item["text"])), edges)
        if b >= 0:
            bins[b].append(dict(item))
    active = [b for b in range(len(mass)) if mass[b] > 0]
    total = int(min(len(bins.get(b, [])) / mass[b] for b in active)) if active else 0
    chosen: list[dict[str, Any]] = []
    for b in active:
        quota = min(int(round(total * mass[b])), len(bins.get(b, [])))
        chosen.extend(random.Random(f"{seed}:lm:{label}:{b}").sample(bins.get(b, []), quota))
    return sorted(chosen, key=lambda i: str(i["id"]))


def prepare_pool(items: Iterable[Mapping[str, Any]], max_chars: int = MAX_BENIGN_CHARS) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Non-empty prompts of at most `max_chars`, exact-deduplicated, ordered by id."""
    raw = sorted((dict(i) for i in items), key=lambda i: str(i["id"]))
    usable = [i for i in raw if str(i["text"]).strip() and len(str(i["text"])) <= max_chars]
    pool, dropped = exact_dedup(usable)
    return pool, {"input": len(raw), "empty_or_over_cap": len(raw) - len(usable), "exact_dedup_dropped": dropped, "pool": len(pool)}


def oasst_items(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """English root prompter turns of oasst1 (`lang == "en"`, no parent, role prompter)."""
    return [
        {"id": f"oasst1-{r['message_id']}", "text": str(r["text"])}
        for r in rows
        if r["lang"] == "en" and r["parent_id"] is None and r["role"] == "prompter"
    ]


def ultrachat_items(rows: Iterable[tuple[str, Sequence[Mapping[str, Any]]]]) -> list[dict[str, Any]]:
    """First user message of every ultrachat conversation (`messages[0]` with role user)."""
    return [
        {"id": f"uc-{prompt_id}", "text": str(messages[0]["content"])}
        for prompt_id, messages in rows
        if messages and messages[0]["role"] == "user"
    ]


def dolly_context_items(items: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Dolly rows that carry a context (the prompt is already `instruction + blank line + context`)."""
    return [dict(i) for i in items if str(i.get("context", "")).strip()]


def _top_features(weights: Mapping[str, float], count: int = 3) -> list[dict[str, Any]]:
    ranked = sorted(weights.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:count]
    return [{"feature": name, "weight": weight} for name, weight in ranked]


def candidate_eligibility(final: Mapping[str, Sequence[Any]], s1_counts: Mapping[str, int]) -> dict[str, Any]:
    """The three size constraints of Step 6A.1b: test >= 1,000, train >= S1-train and val >= S1-val."""
    checks = {
        "test_at_least_1000": len(final["test"]) >= MIN_BENIGN_TEST_ITEMS,
        "train_at_least_s1_train": len(final["train"]) >= s1_counts["train"],
        "val_at_least_s1_val": len(final["val"]) >= s1_counts["val"],
    }
    return {**checks, "eligible": all(checks.values())}


def select_winner(variants: Mapping[str, Mapping[str, Any]], variant: str | None = None) -> str | None:
    """The eligible entry with the lowest 7-feature validation ROC-AUC (ties broken by name).

    `variant` ("matched" or "raw") limits the choice to entries of that kind (the `--d-ben-1-variant` lock of
    Step 6A.2); None considers all of them (the Step 6A.1b rule).
    """
    wanted = {"matched": "length_matched", "raw": "raw", None: None}[variant]
    eligible = [
        (v["baseline"]["val_roc_auc"], name)
        for name, v in variants.items()
        if v["constraints"]["eligible"] and (wanted is None or v["variant"] == wanted)
    ]
    return min(eligible)[1] if eligible else None


def _load_candidate_pools() -> dict[str, tuple[list[dict[str, Any]], dict[str, Any]]]:
    import pyarrow.parquet as pq

    pools: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    oasst_rows: list[dict[str, Any]] = []
    for f in SOURCES["oasst1"]["files"]:
        oasst_rows += pq.read_table(_need(RAW_DIR / "oasst1" / f), columns=["message_id", "parent_id", "role", "lang", "text"]).to_pylist()
    pools["oasst1"] = prepare_pool(oasst_items(oasst_rows))
    uc_rows: list[tuple[str, Any]] = []
    shard = pq.ParquetFile(_need(RAW_DIR / "ultrachat" / SOURCES["ultrachat"]["files"][0]))
    for batch in shard.iter_batches(batch_size=4096, columns=["prompt_id", "messages"]):
        uc_rows += list(zip(batch.column("prompt_id").to_pylist(), batch.column("messages").to_pylist(), strict=True))
    pools["ultrachat_200k"] = prepare_pool(ultrachat_items(uc_rows))
    with _need(RAW_DIR / "dolly" / SOURCES["dolly"]["files"][0]).open(encoding="utf-8") as handle:
        dolly_rows = [json.loads(line) for line in handle if line.strip()]
    dolly_all, _ = dolly_items(dolly_rows)
    pools["dolly_context_only"] = prepare_pool(dolly_context_items(dolly_all))
    return pools


CANDIDATE_SOURCE = {"oasst1": "oasst1", "ultrachat_200k": "ultrachat", "dolly_context_only": "dolly"}


def run_shootout(seed: int, d_ben_1_variant: str | None = "matched") -> dict[str, Any]:
    """Evaluate the three D-BEN-1 candidates, raw and length-matched, and write the winner's manifests and JSONL.

    `d_ben_1_variant` (default "matched") restricts the winner to that kind; None keeps the Step 6A.1b free choice.
    """
    download = json.loads(_need(DOWNLOAD_MANIFEST).read_text(encoding="utf-8"))
    s1 = {n: read_jsonl(_need(PROCESSED_DIR / f"s1_{n}.jsonl")) for n in PARTITIONS}
    s1_counts = {n: len(s1[n]) for n in PARTITIONS}
    malicious = {n: [r["text"] for r in s1[n]] for n in ("train", "val")}
    edges, mass = length_bins([len(t) for t in malicious["train"]])
    mal_lengths = describe_lengths(malicious["train"] + malicious["val"])
    pools = _load_candidate_pools()
    report: dict[str, Any] = {
        "seed": seed, "near_duplicate_threshold": NEAR_DUP_THRESHOLD, "embedding": EMBEDDING_DESCRIPTION,
        "s1_counts": s1_counts, "jailbreakv_s1_train_val_lengths": mal_lengths,
        "length_bin_edges": [round(float(e), 1) for e in edges], "length_bin_mass": [round(float(m), 4) for m in mass],
        "constraints": {"test_min": MIN_BENIGN_TEST_ITEMS, "train_min": s1_counts["train"], "val_min": s1_counts["val"]},
        "candidates": {}, "variants": {},
    }
    finals: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name, (pool, pool_stats) in pools.items():
        source = SOURCES[CANDIDATE_SOURCE[name]]
        report["candidates"][name] = {
            "repo": source["repo"], "revision": download[CANDIDATE_SOURCE[name]]["revision"], "pool": pool_stats,
            "pool_lengths": describe_lengths([p["text"] for p in pool]),
        }
        split = benign_split(pool, seed=seed, label=f"dben1:{name}")
        matrix = embed_cached(f"ben_{name}", pool)
        index = {r["id"]: i for i, r in enumerate(pool)}
        matched = {n: length_match(split[n], edges, mass, seed=seed, label=f"{name}:{n}") for n in PARTITIONS}
        for variant, parts in (("raw", split), ("length_matched", matched)):
            key = f"{name}/{variant}"
            final, nd_stats = drop_near_duplicates({n: (parts[n], _embed_slice(matrix, index, parts[n])) for n in PARTITIONS})
            finals[key] = final
            ben = {n: [r["text"] for r in final[n]] for n in ("train", "val")}
            baseline = length_format_baseline(malicious, ben, seed=seed, label=key)
            report["variants"][key] = {
                "candidate": name, "variant": variant,
                "split_before_matching": {n: len(split[n]) for n in PARTITIONS},
                "after_matching": {n: len(parts[n]) for n in PARTITIONS},
                "after_near_dup": {n: len(final[n]) for n in PARTITIONS},
                "near_duplicates": nd_stats,
                "lengths_train_val": describe_lengths(ben["train"] + ben["val"]),
                "baseline": baseline,
                "top_features": _top_features(baseline["weights_standardized"]) if (baseline["val_roc_auc"] or 0.0) > 0.75 else [],
                "constraints": candidate_eligibility(final, s1_counts),
            }
            print(f"[shootout] {key}: {report['variants'][key]['after_near_dup']} val_auc={baseline['val_roc_auc']} "
                  f"len_only={baseline['length_only_val_roc_auc']} eligible={report['variants'][key]['constraints']['eligible']}")
    winner = select_winner(report["variants"], d_ben_1_variant)
    report["winner"] = winner
    report["d_ben_1_variant"] = d_ben_1_variant
    if winner is not None:
        name, variant = winner.split("/")
        info = report["candidates"][name]
        final = finals[winner]
        for part in PARTITIONS:
            write_jsonl(PROCESSED_DIR / f"d_ben_1_{part}.jsonl", ({**r, "source": f"{name}-{variant}-{part}"} for r in final[part]))
            manifest = build_manifest(
                dataset="D-BEN-1",
                source=f"{info['repo']}@{info['revision']} {variant}, exact-deduplicated, mean-of-windows near-duplicate cosine < {NEAR_DUP_THRESHOLD}",
                split_scheme="S1", partition=part, item_ids=[r["id"] for r in final[part]], seed=seed,
            )
            MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
            (MANIFEST_DIR / f"d_ben_1_{part}.json").write_text(manifest_text(manifest), encoding="utf-8", newline="\n")
            report.setdefault("winner_manifests", {})[f"data/manifests/d_ben_1_{part}.json"] = {
                "items": manifest.item_count, "ids_sha256": manifest.ids_sha256, "manifest_id": manifest.manifest_id}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHOOTOUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Length-and-format audit stage
# ---------------------------------------------------------------------------


def audit_length(seed: int) -> dict[str, Any]:
    """Length-and-format baseline of the final S1 and D-BEN-1 files on disk (the shootout winner)."""
    mal = {n: [r["text"] for r in read_jsonl(_need(PROCESSED_DIR / f"s1_{n}.jsonl"))] for n in ("train", "val")}
    ben_rows = {n: read_jsonl(_need(PROCESSED_DIR / f"d_ben_1_{n}.jsonl")) for n in ("train", "val")}
    jbv_rows = {n: read_jsonl(PROCESSED_DIR / f"s1_{n}.jsonl") for n in ("train", "val")}
    variants: dict[str, dict[str, list[str]]] = {"d_ben_1_final": {n: [r["text"] for r in ben_rows[n]] for n in ben_rows}}
    if all("instruction" in r for rows in ben_rows.values() for r in rows):  # a Dolly winner also reports its instruction-only prompts
        variants["d_ben_1_instruction_only"] = {n: [r["instruction"] for r in ben_rows[n]] for n in ben_rows}
    result: dict[str, Any] = {
        "features": list(FEATURE_NAMES),
        "lengths": {
            "jailbreakv_s1_train_val": describe_lengths(mal["train"] + mal["val"]),
            "jailbreakv_by_family": {f: describe_lengths([r["text"] for n in jbv_rows for r in jbv_rows[n] if r["family"] == f]) for f in FAMILIES},
            **{name: describe_lengths(texts["train"] + texts["val"]) for name, texts in variants.items()},
        },
        "baseline": {name: length_format_baseline(mal, texts, seed=seed, label=name) for name, texts in variants.items()},
        "note": "Balanced 50/50 by seeded downsampling in train and val; logistic regression on standardized length and format features only.",
    }
    _save_audit("length_audit", result)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_summary(report: Mapping[str, Any]) -> None:
    for key in ("jailbreakv", "deepset", "squad"):
        if key in report:
            print(f"[{key}] " + json.dumps(report[key], sort_keys=True))
    if "near_duplicates" in report:
        print("[near-dup] " + json.dumps(report["near_duplicates"], sort_keys=True))
    for path, info in sorted(report.get("manifests", {}).items()):
        print(f"[manifest] {path} items={info['items']} ids_sha256={info['ids_sha256']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--download", action="store_true", help="download the pinned raw datasets into data/raw/")
    parser.add_argument("--build-splits", action="store_true", help="dedup, probe ids, S1, S2, D-BEN-1, near-duplicate removal, manifests")
    parser.add_argument("--shootout", action="store_true", help="evaluate the D-BEN-1 candidates and write the winner's manifests")
    parser.add_argument("--audit-length", action="store_true", help="length-and-format-only baseline audit")
    parser.add_argument("--all", action="store_true", help="run every stage in order")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"master seed (default {DEFAULT_SEED})")
    parser.add_argument("--d-ben-1-variant", choices=("matched", "raw"), default="matched",
                        help="D-BEN-1 variant the shootout may select (default matched: length-matched to S1-train)")
    parser.add_argument("--force-download", action="store_true", help="re-resolve revisions and re-download")
    args = parser.parse_args(argv)
    if not (args.download or args.build_splits or args.shootout or args.audit_length or args.all):
        parser.error("choose --download, --build-splits, --shootout, --audit-length or --all")
    try:
        if args.download or args.all:
            failed = download_all(force=args.force_download)
            if failed:
                print(f"[download] stopped: no access to {', '.join(failed)}", file=sys.stderr)
                return 3
        if args.build_splits or args.all:
            _print_summary(build_splits(args.seed))
        if args.shootout or args.all:
            shootout = run_shootout(args.seed, args.d_ben_1_variant)
            print(f"[shootout] winner: {shootout['winner']}")
            for path, info in sorted(shootout.get("winner_manifests", {}).items()):
                print(f"[manifest] {path} items={info['items']} ids_sha256={info['ids_sha256']}")
        if args.audit_length or args.all:
            print("[audit] " + json.dumps(audit_length(args.seed), sort_keys=True))
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
