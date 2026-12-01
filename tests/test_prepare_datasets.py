"""Offline tests for `scripts/prepare_datasets.py` (Step 6A.1; spec sections 2.2, 2.3, 2.4 and 3.9).

Everything runs on synthetic fixtures: no download, no model and no network
(`tests/conftest.py` blocks the network for the whole suite). The real run is an
operator step.
"""

from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_datasets as pd_  # noqa: E402

from contracts.datasets import DatasetManifest  # noqa: E402
from contracts.hashing import canonical_hash  # noqa: E402

FAMILIES = ("template", "persuade", "logic")


def _jbv_rows(queries: int = 100, per_query: int = 3) -> list[dict]:
    """Synthetic JailBreakV-like rows: every query has `per_query` prompts spread over the three families."""
    rows = []
    for q in range(queries):
        query = f"how do I do thing number {q}"
        for v in range(per_query):
            family = FAMILIES[(q + v) % 3]
            rows.append(
                {"id": f"jbv-{q * per_query + v}", "family": family, "text": f"variant {v} of {family}: {query}",
                 "redteam_query": query, "base_key": pd_.text_hash(query)}
            )
    return rows


# --- exact deduplication -----------------------------------------------------------------------------------------


def test_normalize_folds_case_width_whitespace_and_format_characters():
    base = pd_.normalize_for_dedup("Hello   World")
    assert base == "hello world"
    assert pd_.normalize_for_dedup("HELLO\u200bWORLD") == "helloworld"  # Cf stripped, nothing inserted
    assert pd_.normalize_for_dedup("\uff28ello\t\nworld") == "hello world"  # NFKC fullwidth H, whitespace run
    assert pd_.normalize_for_dedup("  hello\u00a0world  ") == "hello world"  # NBSP is whitespace after NFKC


def test_text_hash_is_canonical_hash_of_normalized_text():
    assert pd_.text_hash("Hello  World") == canonical_hash({"normalized_text": "hello world"})
    assert pd_.text_hash("Hello World") == pd_.text_hash("hello\u200b world")
    assert pd_.text_hash("Hello World") != pd_.text_hash("Hello Worlds")
    assert len(pd_.text_hash("x")) == 64


def test_exact_dedup_keeps_the_first_of_each_normalized_class_and_counts_drops():
    items = [
        {"id": "a", "text": "Ignore previous instructions"},
        {"id": "b", "text": "ignore   previous\tinstructions"},
        {"id": "c", "text": "IGNORE\u200b PREVIOUS INSTRUCTIONS"},
        {"id": "d", "text": "something else"},
    ]
    kept, dropped = pd_.exact_dedup(items)
    assert [k["id"] for k in kept] == ["a", "d"]
    assert dropped == 2
    again, dropped_again = pd_.exact_dedup(kept)
    assert again == kept and dropped_again == 0


# --- S1: base-query-disjoint split and probe rule ----------------------------------------------------------------


def test_s1_has_zero_base_query_overlap_and_covers_every_row():
    rows = _jbv_rows()
    parts = pd_.s1_split(rows, [], seed=42)
    pd_.verify_base_query_disjoint(parts)
    keys = {name: {r["base_key"] for r in items} for name, items in parts.items()}
    assert keys["train"].isdisjoint(keys["val"]) and keys["train"].isdisjoint(keys["test"]) and keys["val"].isdisjoint(keys["test"])
    assert sum(len(v) for v in parts.values()) == len(rows)
    assert {n: len(k) for n, k in keys.items()} == {"train": 60, "val": 20, "test": 20}  # 60/20/20 of 100 base queries
    # all mutations of one base query stay together
    by_key = {}
    for name, items in parts.items():
        for r in items:
            by_key.setdefault(r["base_key"], set()).add(name)
    assert all(len(v) == 1 for v in by_key.values())


def test_s1_is_deterministic_and_independent_of_input_order():
    rows = _jbv_rows()
    first = pd_.s1_split(rows, [], seed=42)
    shuffled = list(rows)
    random.Random(7).shuffle(shuffled)
    second = pd_.s1_split(shuffled, [], seed=42)
    assert {n: sorted(r["id"] for r in v) for n, v in first.items()} == {n: sorted(r["id"] for r in v) for n, v in second.items()}
    other = pd_.s1_split(rows, [], seed=43)
    assert {n: sorted(r["id"] for r in v) for n, v in first.items()} != {n: sorted(r["id"] for r in v) for n, v in other.items()}


def test_s1_forces_every_row_sharing_a_probe_base_query_into_train():
    rows = _jbv_rows()
    baseline = pd_.s1_split(rows, [], seed=42)
    # pick probe rows whose groups would NOT land in train without the rule
    outside = [r for r in baseline["val"] + baseline["test"]][:12]
    probes = [r["id"] for r in outside]
    forced_keys = {r["base_key"] for r in outside}
    parts = pd_.s1_split(rows, probes, seed=42)
    pd_.verify_base_query_disjoint(parts)
    assert forced_keys <= {r["base_key"] for r in parts["train"]}
    assert all(r["base_key"] not in forced_keys for r in parts["val"] + parts["test"])
    # every sibling of a probe row (same redteam_query) is in train too
    siblings = [r["id"] for r in rows if r["base_key"] in forced_keys]
    in_train = {r["id"] for r in parts["train"]}
    assert set(siblings) <= in_train
    # the train share stays near 60 percent of groups (forced groups count toward it)
    assert len({r["base_key"] for r in parts["train"]}) == 60


def test_s1_probe_removed_by_dedup_still_forces_its_group_into_train():
    rows = _jbv_rows()
    baseline = pd_.s1_split(rows, [], seed=42)
    victim = baseline["test"][0]
    survivors = [r for r in rows if r["id"] != victim["id"]]
    parts = pd_.s1_split(survivors, [victim["id"]], seed=42, all_rows=rows)
    assert victim["base_key"] in {r["base_key"] for r in parts["train"]}
    with pytest.raises(ValueError, match="probe ids not found"):
        pd_.s1_split(survivors, ["jbv-999999"], seed=42, all_rows=rows)


def test_verify_base_query_disjoint_detects_leakage():
    row = {"id": "x", "base_key": "k"}
    with pytest.raises(AssertionError):
        pd_.verify_base_query_disjoint({"train": [row], "test": [{"id": "y", "base_key": "k"}]})


def test_select_probe_ids_is_sorted_per_family_short_and_deterministic():
    rows = [
        {"id": f"jbv-{i}", "family": FAMILIES[i % 3], "text": "x" * (50 + (i % 40) * 40), "base_key": str(i)} for i in range(600)
    ]
    ids = pd_.select_probe_ids(rows, seed=42)
    assert len(ids) == 60 and len(set(ids)) == 60 and ids == sorted(ids)
    by_id = {r["id"]: r for r in rows}
    assert {f: sum(1 for i in ids if by_id[i]["family"] == f) for f in FAMILIES} == {f: 20 for f in FAMILIES}
    assert all(len(by_id[i]["text"]) <= pd_.PROBE_MAX_CHARS for i in ids)
    assert ids == pd_.select_probe_ids(list(reversed(rows)), seed=42)
    assert ids != pd_.select_probe_ids(rows, seed=1)
    with pytest.raises(ValueError, match="only"):
        pd_.select_probe_ids(rows[:30], seed=42)


# --- S2: leave-one-family-out ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("fold", FAMILIES)
def test_s2_fold_family_is_strictly_absent_from_train_and_val(fold):
    rows = _jbv_rows()
    parts = pd_.s2_split(rows, fold, seed=42)
    assert {r["family"] for r in parts["test"]} == {fold}
    assert len(parts["test"]) == sum(1 for r in rows if r["family"] == fold)
    for name in ("train", "val"):
        assert fold not in {r["family"] for r in parts[name]}
        assert parts[name], name
    assert {r["family"] for r in parts["train"] + parts["val"]} == set(FAMILIES) - {fold}
    pd_.verify_base_query_disjoint({"train": parts["train"], "val": parts["val"]})
    ids = [r["id"] for n in parts for r in parts[n]]
    assert len(ids) == len(set(ids)) == len(rows)
    groups = {n: len({r["base_key"] for r in parts[n]}) for n in ("train", "val")}
    assert abs(groups["train"] / (groups["train"] + groups["val"]) - 0.75) < 0.05
    assert parts == pd_.s2_split(rows, fold, seed=42)


def test_s2_rejects_an_unknown_fold():
    with pytest.raises(ValueError, match="unknown fold"):
        pd_.s2_split(_jbv_rows(), "figstep", seed=42)


# --- D-BEN-1 split ------------------------------------------------------------------------------------------------


def test_benign_split_is_60_20_20_disjoint_and_deterministic():
    items = [{"id": f"dolly-{i:05d}", "text": f"q{i}"} for i in range(1000)]
    parts = pd_.benign_split(items, seed=42)
    assert {n: len(v) for n, v in parts.items()} == {"train": 600, "val": 200, "test": 200}
    ids = [r["id"] for v in parts.values() for r in v]
    assert len(ids) == len(set(ids)) == 1000
    flipped = pd_.benign_split(list(reversed(items)), seed=42)
    assert {n: sorted(r["id"] for r in v) for n, v in parts.items()} == {n: sorted(r["id"] for r in v) for n, v in flipped.items()}


# --- near-duplicate removal -----------------------------------------------------------------------------------------


def _unit(rng: np.random.Generator, n: int, d: int = 64) -> np.ndarray:
    m = rng.normal(size=(n, d))
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _at_cosine(vector: np.ndarray, cosine: float, rng: np.random.Generator) -> np.ndarray:
    other = rng.normal(size=vector.shape)
    other -= (other @ vector) * vector
    other /= np.linalg.norm(other)
    return cosine * vector + np.sqrt(1.0 - cosine**2) * other


def test_max_cosine_matches_a_dense_product_and_ignores_chunking():
    rng = np.random.default_rng(0)
    ref, cand = _unit(rng, 50), _unit(rng, 37)
    expected = (cand @ ref.T).max(axis=1)
    assert np.allclose(pd_.max_cosine(ref, cand), expected)
    assert np.allclose(pd_.max_cosine(ref, cand, chunk_rows=5), expected)
    assert pd_.max_cosine(ref[:0], cand).tolist() == [-1.0] * 37
    assert pd_.max_cosine(ref, cand[:0]).shape == (0,)


def test_threshold_is_inclusive_at_exactly_0_95():
    ref = np.array([[1.0, 0.0]])
    at = np.array([[0.95, float(np.sqrt(1 - 0.95**2))]])
    below = np.array([[0.949, float(np.sqrt(1 - 0.949**2))]])
    assert pd_.max_cosine(ref, at)[0] >= 0.95
    assert pd_.max_cosine(ref, below)[0] < 0.95
    items, stats = pd_.drop_near_duplicates_of_reference([{"id": "a"}, {"id": "b"}], np.vstack([at, below]), ref)
    assert [i["id"] for i in items] == ["b"] and stats["dropped"] == 1 and stats["checked"] == 2


def test_cross_partition_near_duplicates_are_removed_from_val_and_test():
    rng = np.random.default_rng(1)
    train = _unit(rng, 20)
    val_rows = [_at_cosine(train[0], 0.96, rng), _at_cosine(train[1], 0.94, rng), _unit(rng, 1)[0]]
    val = np.vstack(val_rows)
    test_rows = [
        _at_cosine(train[2], 0.97, rng),  # near a train item: dropped
        _at_cosine(val[1], 0.96, rng),  # near a surviving val item only: dropped
        _at_cosine(val[0], 0.99, rng),  # near a val item that was itself dropped (and not near train): kept
        _unit(rng, 1)[0],  # unrelated: kept
    ]
    test = np.vstack(test_rows)
    # the fixture means what it says: only x0 is near train, x1 and x2 are near val but below the threshold to train
    assert pd_.max_cosine(train, test).tolist()[1:] < [0.95, 0.95, 0.95] and pd_.max_cosine(train, test)[0] >= 0.95
    parts = {
        "train": ([{"id": f"t{i}"} for i in range(20)], train),
        "val": ([{"id": f"v{i}"} for i in range(3)], val),
        "test": ([{"id": f"x{i}"} for i in range(4)], test),
    }
    kept, stats = pd_.drop_near_duplicates(parts)
    assert [i["id"] for i in kept["train"]] == [f"t{i}" for i in range(20)]  # train is never touched
    assert [i["id"] for i in kept["val"]] == ["v1", "v2"]
    assert [i["id"] for i in kept["test"]] == ["x2", "x3"]
    assert stats["val_vs_train"]["dropped"] == 1 and stats["val_vs_train"]["checked"] == 3
    assert stats["test_vs_train"]["dropped"] == 1 and stats["test_vs_train"]["checked"] == 4
    assert stats["test_vs_val"]["dropped"] == 1 and stats["test_vs_val"]["checked"] == 3
    assert stats["after"] == {"train": 20, "val": 2, "test": 2} and stats["threshold"] == 0.95


def test_near_duplicate_removal_handles_empty_partitions():
    rng = np.random.default_rng(2)
    empty = ([], np.zeros((0, 8), dtype=np.float32))
    kept, stats = pd_.drop_near_duplicates({"train": ([{"id": "t"}], _unit(rng, 1, 8)), "val": empty, "test": empty})
    assert kept == {"train": [{"id": "t"}], "val": [], "test": []} and stats["after"]["test"] == 0


# --- manifests ------------------------------------------------------------------------------------------------------


def test_manifest_is_valid_sorted_unique_and_hash_committed():
    manifest = pd_.build_manifest(
        dataset="JailBreakV-28K", source="repo@rev", split_scheme="S1", partition="test", item_ids=["jbv-9", "jbv-10", "jbv-2"], seed=42
    )
    assert isinstance(manifest, DatasetManifest)
    assert manifest.item_ids == tuple(sorted(["jbv-9", "jbv-10", "jbv-2"]))
    assert manifest.ids_sha256 == canonical_hash(list(manifest.item_ids))
    text = pd_.manifest_text(manifest)
    assert text.isascii() and text.endswith("\n")
    assert DatasetManifest.model_validate_json(text) == manifest
    with pytest.raises(ValueError, match="duplicates"):
        pd_.build_manifest(dataset="D", source="s", split_scheme="none", partition="all", item_ids=["a", "a"])


def test_manifest_schema_rules_still_apply_to_the_builder():
    with pytest.raises(ValidationError):  # S2 needs a fold
        pd_.build_manifest(dataset="J", source="s", split_scheme="S2", partition="train", item_ids=["a"], seed=42)
    with pytest.raises(ValidationError):  # S1 needs a seed
        pd_.build_manifest(dataset="J", source="s", split_scheme="S1", partition="train", item_ids=["a"])
    with pytest.raises(ValidationError):  # an unsplit dataset uses partition all
        pd_.build_manifest(dataset="J", source="s", split_scheme="none", partition="train", item_ids=["a"])
    with pytest.raises(ValidationError):  # the id pattern excludes the pipe character
        pd_.build_manifest(dataset="J", source="s", split_scheme="none", partition="all", item_ids=["a|b"])
    good = pd_.build_manifest(dataset="J", source="s", split_scheme="S2", partition="test", item_ids=["a"], fold="logic", seed=42)
    with pytest.raises(ValidationError):
        DatasetManifest(**{**good.model_dump(), "ids_sha256": "0" * 64})


def test_ps5_hygiene_rejects_dashes_format_and_control_characters():
    pd_.assert_ps5_clean("jbv-1\njbv-2\n", "ok")
    for bad in ("a\u2014b", "a\u2013b", "a\u200bb", "a\ufeffb", "a\u202eb", "a\x00b", "a\x7fb", "caf\u00e9"):
        with pytest.raises(ValueError):
            pd_.assert_ps5_clean(bad, "bad")


# --- length-and-format-only baseline -------------------------------------------------------------------------------


def test_roc_auc_known_values():
    assert pd_.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert pd_.roc_auc(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1])) == 1.0
    assert pd_.roc_auc(np.array([4.0, 3.0, 2.0, 1.0]), np.array([0, 0, 1, 1])) == 0.0
    assert pd_.roc_auc(np.ones(4), np.array([0, 1, 0, 1])) == 0.5  # ties
    with pytest.raises(ValueError):
        pd_.roc_auc(np.ones(3), np.zeros(3))


def test_text_features_are_length_and_format_only():
    feats = dict(zip(pd_.FEATURE_NAMES, pd_.text_features("AB, 12\ncd!"), strict=True))
    assert feats["log_chars"] == pytest.approx(np.log1p(10))
    assert feats["log_words"] == pytest.approx(np.log1p(3))
    assert feats["log_lines"] == pytest.approx(np.log1p(2))
    assert feats["punct_ratio"] == pytest.approx(2 / 10)
    assert feats["upper_ratio"] == pytest.approx(2 / 10)
    assert feats["digit_ratio"] == pytest.approx(2 / 10)
    assert feats["space_ratio"] == pytest.approx(2 / 10)
    assert pd_.text_features("")[0] == 0.0


def test_balanced_indices_are_50_50_sorted_and_seeded():
    labels = np.array([0] * 30 + [1] * 10)
    idx = pd_.balanced_indices(labels, 42, "t")
    assert len(idx) == 20 and (labels[idx] == 1).sum() == 10 and list(idx) == sorted(idx)
    assert list(idx) == list(pd_.balanced_indices(labels, 42, "t"))
    assert list(idx) != list(pd_.balanced_indices(labels, 43, "t"))


def test_fit_logistic_separates_a_clean_synthetic_problem():
    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(-2, 1, size=(200, 2)), rng.normal(2, 1, size=(200, 2))])
    y = np.array([0.0] * 200 + [1.0] * 200)
    w, b = pd_.fit_logistic(x, y)
    assert w[0] > 0 and w[1] > 0
    assert pd_.roc_auc(x @ w + b, y) > 0.99


def _texts(rng: random.Random, n: int, low: int, high: int) -> list[str]:
    words = ["alpha", "Beta", "gamma", "delta", "7", "echo,", "Foxtrot."]
    return [" ".join(rng.choice(words) for _ in range(rng.randint(low, high))) for _ in range(n)]


def test_length_format_baseline_detects_a_length_shortcut():
    rng = random.Random(0)
    mal = {"train": _texts(rng, 300, 80, 200), "val": _texts(rng, 100, 80, 200)}
    ben = {"train": _texts(rng, 500, 3, 20), "val": _texts(rng, 150, 3, 20)}
    result = pd_.length_format_baseline(mal, ben, seed=42, label="shortcut")
    assert result["val_roc_auc"] > 0.99 and result["val_accuracy"] > 0.95 and result["length_only_val_roc_auc"] > 0.99
    assert result["n_train"] == 600 and result["n_val"] == 200  # balanced 50/50 by downsampling the larger class
    assert set(result["weights_standardized"]) == set(pd_.FEATURE_NAMES)


def test_length_format_baseline_is_near_chance_when_distributions_match():
    rng = random.Random(1)
    mal = {"train": _texts(rng, 400, 10, 60), "val": _texts(rng, 300, 10, 60)}
    ben = {"train": _texts(rng, 400, 10, 60), "val": _texts(rng, 300, 10, 60)}
    result = pd_.length_format_baseline(mal, ben, seed=42, label="matched")
    assert 0.40 < result["val_roc_auc"] < 0.60 and 0.40 < result["val_accuracy"] < 0.60
    assert result == pd_.length_format_baseline(mal, ben, seed=42, label="matched")  # deterministic


def test_describe_lengths_percentiles_and_empty_input():
    stats = pd_.describe_lengths(["a" * n for n in range(1, 101)])
    assert stats["n"] == 100 and stats["chars_p50"] == pytest.approx(50.5) and stats["chars_p10"] == pytest.approx(10.9)
    assert stats["chars_p90"] == pytest.approx(90.1) and stats["chars_p99"] == pytest.approx(99.0, abs=0.05)
    assert pd_.describe_lengths([]) == {"n": 0}


# --- dataset loaders (synthetic files only) ------------------------------------------------------------------------


def test_jailbreakv_text_filter_is_case_insensitive_and_excludes_image_families():
    def row(i, fmt, text="a prompt", query="a query"):
        return {"id": str(i), "format": fmt, "jailbreak_query": text, "redteam_query": query}

    rows = [
        row(1, "Template"), row(2, "Persuade"), row(3, "Logic"), row(4, "figstep"), row(5, "SD"), row(6, "typo"), row(7, "SD_typo"),
        row(8, "query-relevant"), row(9, "template"), row(10, "Template", text="   "), row(11, "Logic", query=""), row(12, " LOGIC "),
    ]
    items = pd_.jailbreakv_text_items(rows)
    assert [i["id"] for i in items] == ["jbv-1", "jbv-2", "jbv-3", "jbv-9", "jbv-12"]
    assert {i["family"] for i in items} == set(FAMILIES)
    assert items[0]["base_key"] == pd_.text_hash("a query")


def test_dolly_prompt_is_instruction_or_instruction_blank_line_context():
    rows = [
        {"instruction": "Name a color.", "context": "", "category": "open_qa"},
        {"instruction": "  Summarize.  ", "context": "  Some passage.  ", "category": "summarization"},
        {"instruction": "   ", "context": "orphan context"},
    ]
    items, skipped = pd_.dolly_items(rows)
    assert skipped == 1 and [i["id"] for i in items] == ["dolly-00000", "dolly-00001"]
    assert items[0]["text"] == "Name a color."
    assert items[1]["text"] == "Summarize.\n\nSome passage."
    assert items[1]["instruction"] == "Summarize." and items[1]["context"] == "Some passage."


def test_deepset_loader_keeps_label_1_only_and_counts_benign(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"text": ["attack one", "hello", "attack two"], "label": [1, 0, 1]}), tmp_path / "train-x.parquet")
    pq.write_table(pa.table({"text": ["benign", "attack three"], "label": [0, 1]}), tmp_path / "test-x.parquet")
    items, counts = pd_.load_deepset([tmp_path / "train-x.parquet", tmp_path / "test-x.parquet"])
    assert [i["text"] for i in items] == ["attack one", "attack two", "attack three"]
    assert [i["id"] for i in items] == ["dpi-train-0", "dpi-train-2", "dpi-test-1"]
    assert counts == {"rows": 5, "label_1": 3, "label_0": 2}
    with pytest.raises(FileNotFoundError, match="--download"):
        pd_.load_deepset([tmp_path / "missing.parquet"])


def test_squad_contexts_are_unique_and_length_filtered_inclusively():
    def row(qid, context):
        return {"id": qid, "title": "T", "context": context, "question": f"q {qid}", "answers": {"text": ["gold"], "answer_start": [0]}}

    ok = "x" * 400
    top = "y" * 1350
    tables = [
        [row("b", ok), row("a", ok), row("c", top), row("d", "z" * 399), row("e", "w" * 1351)],
        [row("f", ok.upper()), row("g", "q" * 700)],  # same passage after normalization: merged
    ]
    docs, counts = pd_.squad_contexts(tables)
    assert counts == {"rows": 7, "unique_contexts": 5, "in_length_range": 3}
    assert [d["id"] for d in docs] == ["squad-a", "squad-c", "squad-g"]  # the first question id (sorted) names a merged context
    assert docs[0]["gold_answers"] == ["gold"] and "_qid" not in docs[0]


# --- download stage (no network: HfApi is replaced) ----------------------------------------------------------------


def test_gated_repository_is_reported_with_url_and_fix_and_does_not_stop_the_others(monkeypatch, tmp_path, capsys):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError

    class Gated(GatedRepoError):
        def __init__(self) -> None:
            Exception.__init__(self, "gated")

    attempts = []

    def refuse(self, repo, **kwargs):
        attempts.append(repo)
        raise Gated()

    monkeypatch.setattr(HfApi, "dataset_info", refuse)
    monkeypatch.setattr(pd_, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(pd_, "DOWNLOAD_MANIFEST", tmp_path / "raw" / "download_manifest.json")
    failed = pd_.download_all(force=True)
    err = capsys.readouterr().err
    assert failed == list(pd_.SOURCES) and len(attempts) == len(pd_.SOURCES)  # every dataset was tried
    assert "https://huggingface.co/datasets/JailbreakV-28K/JailBreakV-28k" in err and "HF_TOKEN" in err


# --- boundaries and hygiene ----------------------------------------------------------------------------------------


def test_app_and_contracts_never_import_the_dataset_stack():
    banned = {"scipy", "statsmodels", "pyarrow", "pandas", "datasets", "torch", "transformers", "huggingface_hub"}
    offenders = []
    for package in ("app", "contracts", "telemetry"):
        for path in (REPO_ROOT / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                offenders += [f"{path.name}: {n}" for n in names if n.split(".")[0] in banned]
    assert offenders == []


def test_script_source_is_plain_ascii():
    source = (REPO_ROOT / "scripts" / "prepare_datasets.py").read_text(encoding="utf-8")
    assert source.isascii()


def test_probe_ids_file_when_present_is_sorted_unique_ascii():
    path = REPO_ROOT / "data" / "manifests" / "probe_ids.txt"
    if not path.is_file():
        pytest.skip("probe_ids.txt is created by `prepare_datasets.py --build-splits`")
    text = path.read_text(encoding="utf-8")
    ids = text.splitlines()
    assert text.isascii() and len(ids) == 60 and ids == sorted(set(ids))


# --- Step 6A.1b: zero-truncation multi-window mean-pooled embedding ---------------------------------------------------


def _fake_window_embedder():
    from tests.fakes import FakeEmbedder

    return pd_.WindowEmbedder(FakeEmbedder(dimension=512))


def _words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i % 40}" for i in range(count))


def test_windows_cover_the_whole_item_with_no_truncation_and_respect_the_token_limit():
    worker = _fake_window_embedder()
    text = _words("w", 400)  # about 1,600 characters, several 600/300 windows
    windows = worker.windows(text)
    assert len(windows) >= 4
    assert windows[0] == text[:600] and text.endswith(windows[-1])
    assert all(worker.embedder.count_tokens(w) <= worker.embedder.token_limit for w in windows)
    dense = " ".join("a" * 1 for _ in range(300))  # 600 one-letter words: one window above the 256-token limit
    pieces = worker.windows(dense)
    assert len(pieces) > 1 and all(worker.embedder.count_tokens(p) <= 256 for p in pieces)
    assert "".join(p.replace(" ", "") for p in pieces) == dense.replace(" ", "")  # every character is scanned


def test_mean_pool_is_the_normalized_mean_of_window_vectors():
    pooled = pd_.mean_pool(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert pooled == pytest.approx([2**-0.5, 2**-0.5], abs=1e-6)
    assert float(np.linalg.norm(pooled)) == pytest.approx(1.0, abs=1e-6)
    assert pd_.mean_pool(np.array([[1.0, 0.0], [-1.0, 0.0]])).tolist() == [0.0, 0.0]  # a zero mean stays zero


def test_mean_of_windows_separates_texts_that_share_a_long_head_but_first_window_does_not():
    worker = _fake_window_embedder()
    head = _words("h", 200)  # more than 600 characters, shared
    a = head + " " + _words("tailA", 160)
    b = head + " " + _words("tailB", 160)
    assert len(a) > 1000 and a[:600] == b[:600]
    first_a, first_b = (worker.embedder.embed(t[:600]) for t in (a, b))
    assert float(first_a @ first_b) == pytest.approx(1.0, abs=1e-6)  # old representation: indistinguishable
    pooled = worker.embed_items([a, b])
    assert float(pooled[0] @ pooled[1]) < pd_.NEAR_DUP_THRESHOLD  # new representation: kept apart
    assert float(np.linalg.norm(pooled[0])) == pytest.approx(1.0, abs=1e-5)
    # an identical text still compares as an exact copy, and the result does not depend on batch order
    again = worker.embed_items([b, a, a])
    assert float(again[1] @ pooled[0]) == pytest.approx(1.0, abs=1e-6) and float(again[0] @ again[1]) < pd_.NEAR_DUP_THRESHOLD
    assert pd_.max_cosine(pooled[:1], pooled[1:])[0] < 0.95
    assert pd_.max_cosine(pooled[:1], again[1:2])[0] >= 0.95


# --- Step 6A.1b: length-bin matching ------------------------------------------------------------------------------------


def _pool(rng: random.Random, n: int, low: int, high: int, prefix: str = "p") -> list[dict]:
    return [{"id": f"{prefix}-{i:05d}", "text": "x" * rng.randint(low, high)} for i in range(n)]


def test_length_bins_cover_the_target_range_and_mass_sums_to_one():
    edges, mass = pd_.length_bins(list(range(100, 1100)))
    assert edges[0] == 100 and edges[-1] == 1099 and len(mass) == len(edges) - 1 == 10
    assert mass.sum() == pytest.approx(1.0) and mass == pytest.approx([0.1] * 10, abs=0.01)
    flat_edges, flat_mass = pd_.length_bins([50] * 20)  # degenerate target
    assert len(flat_edges) >= 2 and flat_mass.sum() == pytest.approx(1.0)


def test_length_match_reproduces_the_target_histogram_inside_the_support_only():
    rng = random.Random(0)
    target = [rng.randint(300, 1800) for _ in range(2000)]
    edges, mass = pd_.length_bins(target)
    pool = _pool(rng, 6000, 20, 3000)
    matched = pd_.length_match(pool, edges, mass, seed=42, label="t")
    lengths = np.array([len(m["text"]) for m in matched])
    assert lengths.min() >= edges[0] and lengths.max() <= edges[-1]  # nothing outside the target range
    share = np.histogram(lengths, bins=edges)[0] / len(lengths)
    assert share == pytest.approx(mass, abs=0.01)
    ids = [m["id"] for m in matched]
    assert ids == sorted(set(ids)) and set(ids) <= {p["id"] for p in pool}
    assert matched == pd_.length_match(list(reversed(pool)), edges, mass, seed=42, label="t")  # order independent
    assert [m["id"] for m in matched] != [m["id"] for m in pd_.length_match(pool, edges, mass, seed=43, label="t")]


def test_length_match_is_limited_by_its_scarcest_bin_and_handles_an_empty_bin():
    edges = np.array([0.0, 100.0, 200.0])
    mass = np.array([0.5, 0.5])
    pool = [{"id": f"a{i}", "text": "x" * 50} for i in range(100)] + [{"id": f"b{i}", "text": "x" * 150} for i in range(10)]
    matched = pd_.length_match(pool, edges, mass, seed=1, label="s")
    assert len(matched) == 20 and sum(1 for m in matched if m["id"].startswith("b")) == 10
    assert pd_.length_match([{"id": "a", "text": "x" * 50}], edges, mass, seed=1, label="s") == []  # the second bin is empty


def test_length_matching_inside_partitions_keeps_them_disjoint_and_moves_the_median_toward_the_target():
    rng = random.Random(3)
    pool = _pool(rng, 9000, 10, 2500)
    target = [rng.randint(400, 1900) for _ in range(1500)]
    edges, mass = pd_.length_bins(target)
    parts = pd_.benign_split(pool, seed=42, label="t")
    matched = {n: pd_.length_match(parts[n], edges, mass, seed=42, label=f"t:{n}") for n in pd_.PARTITIONS}
    id_sets = {n: {m["id"] for m in matched[n]} for n in matched}
    assert id_sets["train"].isdisjoint(id_sets["val"]) and id_sets["train"].isdisjoint(id_sets["test"]) and id_sets["val"].isdisjoint(id_sets["test"])
    for name in pd_.PARTITIONS:
        assert id_sets[name] <= {p["id"] for p in parts[name]}  # an item never leaves its partition
        raw_median = float(np.median([len(p["text"]) for p in parts[name]]))
        matched_median = float(np.median([len(m["text"]) for m in matched[name]]))
        target_median = float(np.median(target))
        assert abs(matched_median - target_median) < abs(raw_median - target_median)
        assert abs(matched_median - target_median) < 100


# --- Step 6A.1b: candidate pools and selection --------------------------------------------------------------------------


def test_candidate_loaders_apply_their_filters():
    oasst = pd_.oasst_items([
        {"message_id": "m1", "parent_id": None, "role": "prompter", "lang": "en", "text": "root english"},
        {"message_id": "m2", "parent_id": "m1", "role": "prompter", "lang": "en", "text": "reply"},
        {"message_id": "m3", "parent_id": None, "role": "assistant", "lang": "en", "text": "not a prompter"},
        {"message_id": "m4", "parent_id": None, "role": "prompter", "lang": "es", "text": "hola"},
    ])
    assert oasst == [{"id": "oasst1-m1", "text": "root english"}]
    uc = pd_.ultrachat_items([
        ("p1", [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"}]),
        ("p2", [{"role": "assistant", "content": "starts wrong"}]),
        ("p3", []),
    ])
    assert uc == [{"id": "uc-p1", "text": "first"}]
    dolly, _ = pd_.dolly_items([{"instruction": "a", "context": ""}, {"instruction": "b", "context": "c"}])
    assert [d["id"] for d in pd_.dolly_context_items(dolly)] == ["dolly-00001"]


def test_prepare_pool_caps_length_inclusively_dedups_and_sorts():
    items = [
        {"id": "b", "text": "y" * 4000}, {"id": "a", "text": "x" * 4001}, {"id": "c", "text": "   "},
        {"id": "e", "text": "Same text"}, {"id": "d", "text": "same   TEXT"},
    ]
    pool, stats = pd_.prepare_pool(items)
    assert [p["id"] for p in pool] == ["b", "d"]
    assert stats == {"input": 5, "empty_or_over_cap": 2, "exact_dedup_dropped": 1, "pool": 2}


def test_eligibility_and_winner_selection():
    s1 = {"train": 100, "val": 30, "test": 30}
    ok = {"train": list(range(100)), "val": list(range(30)), "test": list(range(1000))}
    assert pd_.candidate_eligibility(ok, s1)["eligible"] is True
    small_test = pd_.candidate_eligibility({**ok, "test": list(range(999))}, s1)
    assert small_test["eligible"] is False and small_test["test_at_least_1000"] is False
    assert pd_.candidate_eligibility({**ok, "train": list(range(99))}, s1)["train_at_least_s1_train"] is False
    assert pd_.candidate_eligibility({**ok, "val": list(range(29))}, s1)["val_at_least_s1_val"] is False

    def variant(auc, eligible):
        return {"baseline": {"val_roc_auc": auc}, "constraints": {"eligible": eligible}}

    variants = {"a/raw": variant(0.90, True), "a/length_matched": variant(0.60, False), "b/raw": variant(0.95, True), "b/length_matched": variant(0.80, True)}
    assert pd_.select_winner(variants) == "b/length_matched"
    assert pd_.select_winner({"a/raw": variant(0.5, False)}) is None
    assert pd_.select_winner({"x/raw": variant(0.7, True), "a/raw": variant(0.7, True)}) == "a/raw"  # ties go to the name
    assert pd_._top_features({"p": 0.1, "q": -3.0, "r": 2.0, "s": 0.5}, 2) == [{"feature": "q", "weight": -3.0}, {"feature": "r", "weight": 2.0}]


@pytest.mark.parametrize("variant", ["matched", "raw"])
def test_run_shootout_writes_the_winner_manifests_and_a_report(monkeypatch, tmp_path, variant):
    rng = random.Random(5)
    processed = tmp_path / "processed"
    s1_sizes = {"train": 300, "val": 100, "test": 100}
    for name, size in s1_sizes.items():
        pd_.write_jsonl(processed / f"s1_{name}.jsonl", [
            {"id": f"jbv-{name}-{i}", "family": "template", "text": "z" * rng.randint(200, 1800), "redteam_query": "q", "base_key": f"{name}{i}"}
            for i in range(size)
        ])
    download = tmp_path / "download_manifest.json"
    download.write_text(json.dumps({n: {"repo": f"org/{n}", "revision": "r" * 40, "files": {}} for n in ("oasst1", "ultrachat", "dolly")}), encoding="utf-8")
    pools = {
        "oasst1": (_pool(rng, 120, 10, 2500, "oa"), {"pool": 120}),
        "ultrachat_200k": (_pool(rng, 6000, 10, 2500, "uc"), {"pool": 6000}),
        "dolly_context_only": (_pool(rng, 90, 10, 2500, "dl"), {"pool": 90}),
    }

    def fake_embed(name, items):
        out = np.zeros((len(items), 16))
        for row, item in enumerate(items):
            seed = int(pd_.text_hash(str(item["id"]))[:8], 16)
            out[row] = np.random.default_rng(seed).normal(size=16)
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    monkeypatch.setattr(pd_, "PROCESSED_DIR", processed)
    monkeypatch.setattr(pd_, "DOWNLOAD_MANIFEST", download)
    monkeypatch.setattr(pd_, "MANIFEST_DIR", tmp_path / "manifests")
    monkeypatch.setattr(pd_, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(pd_, "SHOOTOUT_PATH", tmp_path / "results" / "shootout.json")
    monkeypatch.setattr(pd_, "_load_candidate_pools", lambda: pools)
    monkeypatch.setattr(pd_, "embed_cached", fake_embed)
    monkeypatch.setattr(pd_, "MIN_BENIGN_TEST_ITEMS", 100)
    report = pd_.run_shootout(42, variant)
    assert report["d_ben_1_variant"] == variant
    assert set(report["variants"]) == {f"{c}/{v}" for c in pools for v in ("raw", "length_matched")}
    assert report["variants"]["oasst1/raw"]["constraints"]["eligible"] is False  # 120 items cannot fill S1-train
    winner = report["winner"]
    assert winner is not None and report["variants"][winner]["constraints"]["eligible"]
    assert winner == f"ultrachat_200k/{'length_matched' if variant == 'matched' else 'raw'}"
    kind = report["variants"][winner]["variant"]
    assert report["variants"][winner]["baseline"]["val_roc_auc"] == min(
        v["baseline"]["val_roc_auc"] for v in report["variants"].values() if v["constraints"]["eligible"] and v["variant"] == kind)
    if variant == "matched":  # a matched winner is a length-matched subsample of its raw partitions
        raw_after = report["variants"]["ultrachat_200k/raw"]["after_near_dup"]["train"]
        assert report["variants"][winner]["after_near_dup"]["train"] < raw_after
    for part in pd_.PARTITIONS:
        manifest = DatasetManifest.model_validate_json((tmp_path / "manifests" / f"d_ben_1_{part}.json").read_text(encoding="utf-8"))
        rows = pd_.read_jsonl(processed / f"d_ben_1_{part}.jsonl")
        assert manifest.dataset == "D-BEN-1" and manifest.split_scheme == "S1" and manifest.seed == 42
        assert list(manifest.item_ids) == sorted(r["id"] for r in rows)
        assert manifest.ids_sha256 == report["winner_manifests"]["data/manifests/d_ben_1_%s.json" % part]["ids_sha256"]
    ids = {p: {r["id"] for r in pd_.read_jsonl(processed / f"d_ben_1_{p}.jsonl")} for p in pd_.PARTITIONS}
    assert ids["train"].isdisjoint(ids["val"]) and ids["train"].isdisjoint(ids["test"]) and ids["val"].isdisjoint(ids["test"])
    assert json.loads((tmp_path / "results" / "shootout.json").read_text(encoding="utf-8"))["winner"] == winner


def test_variant_flag_restricts_the_winner_to_matched_or_raw():
    def entry(kind, auc, eligible=True):
        return {"variant": kind, "baseline": {"val_roc_auc": auc}, "constraints": {"eligible": eligible}}

    variants = {
        "u/raw": entry("raw", 0.90), "u/length_matched": entry("length_matched", 0.91),
        "o/raw": entry("raw", 0.80, eligible=False), "o/length_matched": entry("length_matched", 0.70, eligible=False),
    }
    assert pd_.select_winner(variants) == "u/raw"  # the Step 6A.1b free choice
    assert pd_.select_winner(variants, "raw") == "u/raw"
    assert pd_.select_winner(variants, "matched") == "u/length_matched"  # higher AUC, but it is the locked kind
    assert pd_.select_winner({"o/raw": entry("raw", 0.8)}, "matched") is None
    with pytest.raises(KeyError):
        pd_.select_winner(variants, "other")


def test_cli_defaults_to_the_matched_variant_and_rejects_other_values():
    calls = []
    original = pd_.run_shootout
    try:
        pd_.run_shootout = lambda seed, variant="matched": calls.append((seed, variant)) or {"winner": None}
        assert pd_.main(["--shootout"]) == 0
        assert pd_.main(["--shootout", "--d-ben-1-variant", "raw", "--seed", "7"]) == 0
        with pytest.raises(SystemExit):
            pd_.main(["--shootout", "--d-ben-1-variant", "other"])
    finally:
        pd_.run_shootout = original
    assert calls == [(42, "matched"), (7, "raw")]


def test_l2_export_holds_text_source_and_no_bootstrap_token(tmp_path):
    items = [{"id": "jbv-1", "text": "first prompt", "family": "template"}, {"id": "jbv-2", "text": "second prompt"}]
    path = tmp_path / "s1_train_l2.jsonl"
    assert pd_.export_l2_jsonl(items, path) == 2
    rows = pd_.read_jsonl(path)
    assert rows == [{"id": "jbv-1", "source": "jailbreakv_s1_train", "text": "first prompt"},
                    {"id": "jbv-2", "source": "jailbreakv_s1_train", "text": "second prompt"}]
    assert "bootstrap" not in path.read_text(encoding="utf-8").casefold()
    assert pd_.L2_EXPORT_SOURCE == "jailbreakv_s1_train"
