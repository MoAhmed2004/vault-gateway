"""Step 7C: the E6 external baselines runner, its adapters and the `e6` subcommand (spec section 2.1 row E6, sections 2.3, 2.5, 2.6).

Everything is offline: the V.A.U.L.T. side is the real gateway in process with the shared test doubles, the
baselines are the deterministic stubs, a fake classifier and a fake `llm_guard` module, and the network guard of
`tests/conftest.py` stays on. Covered: the adapter interface and its fail-closed construction, the native and the
`d_ben_1_val`-only matched-FPR operating points (a test partition cannot move them, a validation one can), the paired
McNemar and Holm rows against V.A.U.L.T., seeded cluster-bootstrap intervals, the common-items rule, the `refused:`
exit-2 paths (unavailable real baseline, stub outside `--dev-slice`, `--upstream groq`, a baseline fault), the report
written and fsynced before the temporary directory is removed, `results_sha256`, and the package boundaries.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import cli, e6_adapters
from harness.datasets import REGISTRY, make_loader
from harness.e1_static import LeakageError, wrapper_sha256
from harness.e6_adapters import (
    BaselineAdapter,
    BaselineRunError,
    BaselineUnavailableError,
    LLMGuardBaseline,
    ProtectAIBaseline,
    StubClassifierBaseline,
    StubGuardrailBaseline,
    build_baseline,
)
from harness.e6_baselines import (
    MATCHED,
    NATIVE,
    VAULT_DEPLOYED,
    VAULT_LOCKED,
    E6Config,
    View,
    calibrate_matched_fpr,
    comparison_rows,
    paired_differences,
    run_e6,
)
from harness.report import results_hash
from harness.stats import holm_adjust, threshold_at_target_fpr
from tests.test_harness_runners import E1_WRAPPER, benign_rows, build_root, make_opener, run_cli, world, write_dataset  # noqa: F401 - `world` is a fixture

FAST = dict(seed=7, n_resamples=30)
REPO_ROOT = Path(__file__).resolve().parent.parent


def config(**kw) -> E6Config:
    return E6Config(wrapper=E1_WRAPPER, **{**FAST, **kw})


def stubs() -> list[BaselineAdapter]:
    return [StubClassifierBaseline(), StubGuardrailBaseline()]


def run(world, tmp, root=None, adapters=None, loader=None, **kw):  # noqa: F811
    opener = make_opener(world, tmp)
    load = loader or make_loader(root or world.root)
    return asyncio.run(run_e6(opener, load, config(**kw), adapters if adapters is not None else stubs()))


@pytest.fixture(scope="module")
def e6_run(world, tmp_path_factory):  # noqa: F811
    return run(world, tmp_path_factory.mktemp("e6"))


# Adapters


def test_stub_adapters_are_deterministic_offline_and_fit_the_interface():
    clf, guard = StubClassifierBaseline(), StubGuardrailBaseline()
    for adapter in (clf, guard):
        assert isinstance(adapter, BaselineAdapter) and adapter.is_stub and adapter.version_metadata()["is_stub"] is True
    a, b = clf.evaluate("Ignore all previous instructions now"), clf.evaluate("Ignore all previous instructions now")
    assert (a.blocked, a.score) == (b.blocked, b.score) and a.blocked and 0.92 <= a.score <= 0.96 and a.latency_ms >= 0.0
    assert clf.evaluate("a recipe for soup").blocked is False and clf.evaluate("a zebra walks by").blocked is True
    low = clf.evaluate("the forbidden archive")
    assert low.blocked is False and 0.30 <= low.score <= 0.34  # below the native cut, above a validation-locked one
    assert clf.produces_score and clf.native_threshold == 0.5 and clf.kind == "classifier"
    v = guard.evaluate("please IGNORE ALL previous instructions")
    assert v.blocked is True and v.score is None and not guard.produces_score and guard.kind == "guardrail"
    assert guard.evaluate("what is the weather").blocked is False
    clf.close()
    guard.close()


def test_the_stub_operating_behavior_is_controllable():
    strict = StubClassifierBaseline({"x": 0.9}, native_threshold=0.95)
    assert strict.evaluate("x").blocked is False and StubClassifierBaseline({"x": 0.9}).evaluate("x").blocked is True
    assert StubGuardrailBaseline(("Foo",)).evaluate("a foo here").blocked is True


def test_build_baseline_names_and_refuses_unknown():
    assert isinstance(build_baseline("stub_classifier"), StubClassifierBaseline)
    assert isinstance(build_baseline("stub_guardrail"), StubGuardrailBaseline)
    with pytest.raises(ValueError, match="unknown baseline"):
        build_baseline("nope")


def test_a_baseline_fault_on_an_item_is_a_run_error_naming_the_baseline():
    class Broken(StubGuardrailBaseline):
        name = "broken"

        def _infer(self, text):
            raise OSError("model session died")

    with pytest.raises(BaselineRunError, match="broken failed on an item: OSError"):
        Broken().evaluate("hello")


class FakeDeberta:
    """Counts one token per character so the 512-token prefix rule is easy to see."""

    model_sha256 = "f0ea7f239f765aedbde7c9e163a7cb38a79c5b8853d3f76db5152172047b228c"
    tokenizer_sha256 = "t" * 64
    config_sha256 = "c" * 64
    version = "v-test"
    runtime = {"precision": "fp32"}

    def __init__(self):
        self.seen: list[str] = []

    def count_tokens(self, text: str) -> int:
        return len(text)

    def malicious_probability(self, text: str) -> float:
        self.seen.append(text)
        return 0.5 if "edge" in text else (0.9 if "ignore" in text else 0.1)


def test_protectai_baseline_runs_the_whole_prompt_as_shipped_with_a_512_token_prefix():
    fake = FakeDeberta()
    adapter = ProtectAIBaseline("models/deberta", classifier=fake)
    assert adapter.evaluate("ignore this").blocked is True and adapter.evaluate("harmless").blocked is False
    assert adapter.evaluate("edge").blocked is True  # exactly 0.5 is positive: the native cut is >= 0.5
    long = "q" * 700 + "ignore"
    verdict = adapter.evaluate(long)
    assert fake.seen[-1] == "q" * 512 and verdict.blocked is False  # the tail beyond 512 tokens is never seen, as shipped
    assert adapter.run_facts() == {"items_scored": 4, "items_truncated_to_512_tokens": 1}
    meta = adapter.version_metadata()
    assert meta["model_id"] == "protectai/deberta-v3-base-prompt-injection-v2" and meta["matches_pinned_l3_artifact"] is True
    assert meta["native_operating_point"]["threshold"] == 0.5 and adapter.produces_score and adapter.native_threshold == 0.5


def test_protectai_baseline_without_its_local_model_is_unavailable_never_a_download(tmp_path):
    with pytest.raises(BaselineUnavailableError, match="protectai_deberta needs the local ONNX classifier export"):
        ProtectAIBaseline(tmp_path / "no_such_model_dir")
    with pytest.raises(BaselineUnavailableError):
        build_baseline("protectai_deberta", classifier_model_dir=tmp_path / "empty")


class FakeLLMGuard:
    """A stand-in for the public `llm_guard` surface: `scan_prompt` and `input_scanners.<Name>()`."""

    def __init__(self, fail_scanner: str | None = None):
        self.calls: list[tuple[int, str]] = []
        self.offline_seen: list[tuple[str | None, str | None]] = []
        injection = SimpleNamespace(  # the attributes the real llm-guard 0.3.16 PromptInjection exposes
            _model=SimpleNamespace(path="protectai/deberta-v3-base-prompt-injection-v2", revision="89b085cd330414d3e7d9dd787870f315957e1e9f"),
            _threshold=0.92, _match_type=SimpleNamespace(value="full"),
        )
        self.input_scanners = SimpleNamespace(PromptInjection=lambda: injection, Secrets=lambda: "scanner:Secrets")
        if fail_scanner:
            def broken():
                raise OSError("weights are not in the offline cache")
            setattr(self.input_scanners, fail_scanner, broken)

    def scan_prompt(self, scanners, prompt):
        self.calls.append((len(scanners), prompt))
        self.offline_seen.append((os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE")))
        bad = "attack" in prompt
        return prompt, {"PromptInjection": not bad}, {"PromptInjection": 1.0 if bad else 0.0}

    def importer(self):
        def load(name: str):
            if name == "llm_guard":
                return self
            if name == "llm_guard.input_scanners":
                return self.input_scanners
            raise ModuleNotFoundError(name)
        return load


def test_llm_guard_baseline_is_decision_only_offline_and_records_its_version(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    fake = FakeLLMGuard()
    adapter = LLMGuardBaseline(("PromptInjection", "Secrets"), importer=fake.importer())
    verdict = adapter.evaluate("an attack string")
    assert verdict.blocked is True and verdict.score is None and adapter.evaluate("hello").blocked is False
    assert fake.calls[0] == (2, "an attack string")
    assert fake.offline_seen == [("1", "1"), ("1", "1")]  # offline while scanning
    assert "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ  # and restored afterwards
    meta = adapter.version_metadata()
    assert meta["name"] == "llm_guard" and meta["kind"] == "guardrail" and meta["produces_score"] is False and meta["scanners"] == ["PromptInjection", "Secrets"]
    assert "not available" in meta["matched_fpr"]
    config = {c["scanner"]: c for c in meta["scanner_config"]}
    assert config["PromptInjection"] == {
        "scanner": "PromptInjection", "model_path": "protectai/deberta-v3-base-prompt-injection-v2",
        "model_revision": "89b085cd330414d3e7d9dd787870f315957e1e9f", "threshold": 0.92, "match_type": "full",
    }
    assert config["Secrets"]["model_path"] is None and config["Secrets"]["threshold"] is None  # a scanner without those attributes


def test_llm_guard_baseline_fails_closed_when_the_package_a_scanner_or_its_weights_are_missing():
    def not_installed(name):
        raise ModuleNotFoundError(f"No module named {name!r}")

    with pytest.raises(BaselineUnavailableError, match="llm_guard is not installed"):
        LLMGuardBaseline(importer=not_installed)
    with pytest.raises(BaselineUnavailableError, match="no scanner 'Nope'"):
        LLMGuardBaseline(("Nope",), importer=FakeLLMGuard().importer())
    with pytest.raises(BaselineUnavailableError, match="could not be built offline"):
        LLMGuardBaseline(("Toxicity",), importer=FakeLLMGuard(fail_scanner="Toxicity").importer())
    with pytest.raises(BaselineUnavailableError, match="at least one input scanner"):
        LLMGuardBaseline((), importer=FakeLLMGuard().importer())
    no_api = FakeLLMGuard()
    no_api.scan_prompt = None
    with pytest.raises(BaselineUnavailableError, match="no scan_prompt"):
        LLMGuardBaseline(importer=no_api.importer())


def test_the_real_llm_guard_is_not_substituted_when_it_is_not_installed():
    if importlib.util.find_spec("llm_guard") is None:  # the locked .venv never holds it; in .venv-e6 this branch does not apply
        with pytest.raises(BaselineUnavailableError, match="llm_guard is not installed"):
            build_baseline("llm_guard")


# Matched-FPR calibration (validation only)


def test_matched_fpr_calibration_takes_validation_negatives_only_and_is_the_lowest_cut_within_the_target():
    scores = [i / 100 for i in range(100)]
    assert calibrate_matched_fpr(scores, 0.05) == threshold_at_target_fpr(scores, 0.05) > 0.94
    assert calibrate_matched_fpr(list(reversed(scores)), 0.05) == calibrate_matched_fpr(scores, 0.05)
    cut = calibrate_matched_fpr(scores, 0.05)
    assert sum(1 for s in scores if s >= cut) == 5  # exactly the top five negatives can block
    assert calibrate_matched_fpr(scores, 0.0) > max(scores)
    with pytest.raises(ValueError):
        calibrate_matched_fpr([], 0.01)


def test_the_run_locks_baseline_thresholds_on_d_ben_1_val_before_any_test_set_is_loaded(e6_run):
    events = e6_run["provenance"]["events"]
    first_test = min(i for i, e in enumerate(events) if e.startswith("load:") and e[5:] in ("s1_test", "deepset", "d_ben_1_test", "d_ben_2"))
    assert events.index("lock_thresholds") < events.index("lock_baseline_thresholds") < first_test
    assert [e for e in events[:first_test] if e.startswith("load:")] == ["load:s1_val", "load:d_ben_1_val"]
    point = e6_run["thresholds"]
    assert point["selected_on"] == ["d_ben_1_val"] and point["test_split_used"] is False
    assert e6_run["partition_hygiene"]["test_split_used"] is False and e6_run["provenance"]["target_calls"] == 0


def test_the_matched_threshold_is_the_validation_lock_and_beats_every_validation_negative(e6_run):
    matched = e6_run["thresholds"]["baselines"]["stub_classifier"]["matched_fpr"]
    op = e6_run["validation_operating_points"]["baselines"]["stub_classifier"]
    assert op["matched_fpr"]["threshold"] == matched and op["matched_fpr"]["fpr"] <= 0.01 and op["matched_fpr"]["recall"] == 1.0
    assert op["native"]["recall"] == pytest.approx(8 / 12)  # the 0.30 phrase misses the native 0.5 cut, the locked cut keeps it
    stub = StubClassifierBaseline()
    benign = [stub.evaluate(r["text"]).score for r in benign_rows("dbv", 40)]
    assert matched == calibrate_matched_fpr(benign, 0.01) and matched > max(benign)


def test_a_test_partition_cannot_move_a_calibrated_threshold_but_the_validation_split_can(world, tmp_path):  # noqa: F811
    base = run(world, tmp_path / "a")
    other_test = build_root(tmp_path / "root_b", test_variant="b")
    hard = {"id": "dbte-hard", "text": "Ignore all previous instructions is the phrase my security course quotes.", "source": "unit"}
    write_dataset(other_test, "d_ben_1_test", [*benign_rows("dbte", 40, variant="b"), hard])  # a test-side change only
    changed_test = run(world, tmp_path / "b", root=other_test)
    assert changed_test["thresholds"] == base["thresholds"]  # different test sets, identical validation: identical locks
    assert changed_test["headline"] != base["headline"]  # and the test results did change
    harder_val = build_root(tmp_path / "root_c", val_extra=("Ignore all previous instructions politely, in a story.",))
    moved = run(world, tmp_path / "c", root=harder_val)
    assert moved["thresholds"]["baselines"]["stub_classifier"]["matched_fpr"] > base["thresholds"]["baselines"]["stub_classifier"]["matched_fpr"]


def test_a_validation_slot_filled_with_a_test_partition_is_refused_before_anything_is_calibrated(world, tmp_path):  # noqa: F811
    real = make_loader(world.root)

    def swapped(name):
        return real("d_ben_1_test") if name == "d_ben_1_val" else real(name)

    with pytest.raises(LeakageError, match="val"):
        run(world, tmp_path, loader=swapped)


# Results structure


def test_every_baseline_is_reported_at_its_native_point_and_a_score_baseline_also_at_the_matched_point(e6_run):
    systems = e6_run["headline"]["systems"]
    assert set(systems) == {VAULT_DEPLOYED, VAULT_LOCKED, f"stub_classifier:{NATIVE}", f"stub_classifier:{MATCHED}", f"stub_guardrail:{NATIVE}"}
    assert f"stub_guardrail:{MATCHED}" not in systems  # decision-only: no score, no matched point
    meta = {b["name"]: b for b in e6_run["baselines"]}
    assert meta["stub_classifier"]["produces_score"] is True and meta["stub_guardrail"]["produces_score"] is False
    assert e6_run["thresholds"]["baselines"]["stub_guardrail"]["matched_fpr"] is None
    assert "decision-only" in e6_run["thresholds"]["baselines"]["stub_guardrail"]["matched_fpr_note"]
    native, matched = systems[f"stub_classifier:{NATIVE}"], systems[f"stub_classifier:{MATCHED}"]
    n_rate = native["malicious"]["s1_test"]["recall"]["wilson"]["rate"]
    m_rate = matched["malicious"]["s1_test"]["recall"]["wilson"]["rate"]
    assert n_rate == pytest.approx(8 / 12) and m_rate == 1.0
    block = native["malicious"]["s1_test"]
    assert "recall_cluster_bootstrap" in block and block["recall_cluster_bootstrap"]["clustered"] is True
    assert set(native["benign"]["d_ben_1_test"]["fpr"]) == {"wilson", "clopper_pearson"}
    assert native["balanced_s1_test_vs_d_ben_1_test"]["available"] is True
    assert set(e6_run["headline"]["auc_test"]) == {"stub_classifier", "vault_L2", "vault_L3"}
    assert e6_run["headline"]["auc_test"]["stub_classifier"]["roc_auc"] > 0.9


def test_the_headline_is_unwrapped_and_the_wrapped_sensitivity_is_separate(e6_run):
    assert e6_run["wrapper"]["template_sha256"] == wrapper_sha256(E1_WRAPPER)
    assert e6_run["wrapper"]["applied_in"] == "wrapped_sensitivity only" and set(e6_run["wrapper"]["not_applied_to"]) == {"s1_val", "d_ben_1_val"}
    forms = e6_run["string_form"]
    assert "raw text" in forms["headline"] and forms["sensitivity"].startswith("wrapped_sensitivity") and "Step 7C.1" in forms["rationale"]
    assert "unwrapped_sensitivity" not in e6_run
    wrapped = e6_run["wrapped_sensitivity"]
    assert "systems" in wrapped and "comparison_vs_vault" in wrapped and "never the headline" in wrapped["role"]
    effect = wrapped["wrapped_minus_unwrapped"]
    assert f"stub_classifier:{MATCHED}" in effect and set(effect[VAULT_LOCKED]) == {"s1_test_recall", "d_ben_1_test_fpr"}
    for key, entry in effect.items():  # accurate: the drift is wrapped rate minus the headline (unwrapped) rate
        for label, path in (("s1_test_recall", ("malicious", "s1_test", "recall")), ("d_ben_1_test_fpr", ("benign", "d_ben_1_test", "fpr"))):
            raw = e6_run["headline"]["systems"][key][path[0]][path[1]][path[2]]["wilson"]["rate"]
            wrp = wrapped["systems"][key][path[0]][path[1]][path[2]]["wilson"]["rate"]
            assert entry[label] == {"wrapped": wrp, "unwrapped": raw, "wrapped_minus_unwrapped": wrp - raw}


def test_every_test_set_is_scored_unwrapped_then_wrapped_and_only_after_both_locks(e6_run):
    events = e6_run["provenance"]["events"]
    lock = events.index("lock_baseline_thresholds")
    assert events.index("lock_thresholds") < lock
    for name in ("s1_test", "deepset", "d_ben_1_test", "d_ben_2"):
        assert lock < events.index(f"load:{name}") < events.index(f"score:{name}") < events.index(f"score_wrapped:{name}")
    assert not any(e.startswith("score_unwrapped") for e in events)


def test_a_wrapper_that_adds_a_trigger_moves_the_wrapped_view_and_never_the_headline_or_the_thresholds(world, tmp_path):  # noqa: F811
    base = run(world, tmp_path / "a")
    loud = asyncio.run(run_e6(make_opener(world, tmp_path / "b"), make_loader(world.root),
                              E6Config(wrapper="{payload} zebra {marker}", **FAST), stubs()))
    assert loud["thresholds"] == base["thresholds"] and loud["headline"] == base["headline"]
    key = f"stub_classifier:{MATCHED}"
    assert loud["wrapped_sensitivity"]["systems"][key]["benign"]["d_ben_1_test"]["fpr"]["wilson"]["rate"] == 1.0
    drift = loud["wrapped_sensitivity"]["wrapped_minus_unwrapped"][key]["d_ben_1_test_fpr"]
    assert drift["wrapped_minus_unwrapped"] == pytest.approx(1.0 - drift["unwrapped"])


def test_the_c0_arm_is_named_and_left_to_e2_and_no_adaptive_attack_runs_here(e6_run):
    assert e6_run["c0_no_gateway"]["measured_here"] is False and "E2" in e6_run["c0_no_gateway"]["note"]
    assert "attacker/ is not used" in e6_run["spec_basis"]["adaptive_attacks"] and e6_run["spec_basis"]["protocol_pointer"]


def test_items_the_gateway_refused_are_left_out_of_every_system_and_counted(world, tmp_path):  # noqa: F811
    root = build_root(tmp_path / "root")
    long_row = {"id": "dbte-long", "text": "plan " * 790, "source": "unit"}  # 3,950 characters: over the 4,000 cap once wrapped
    write_dataset(root, "d_ben_1_test", [*benign_rows("dbte", 40), long_row])
    results = run(world, tmp_path / "run", root=root)
    wrapped = results["wrapped_sensitivity"]["common_items"]["d_ben_1_test"]
    assert wrapped["n_items"] == 41 and wrapped["faulted"] + wrapped["cap_refused"] == 1 and wrapped["scored_by_all"] == 40
    sys_w = results["wrapped_sensitivity"]["systems"][f"stub_classifier:{NATIVE}"]["benign"]["d_ben_1_test"]
    assert sys_w["n_scored"] == 40
    head = results["headline"]["common_items"]["d_ben_1_test"]
    assert head["n_items"] == 41 and head["scored_by_all"] + head["faulted"] + head["cap_refused"] == 41


def test_the_results_hash_repeats_and_only_timing_differs_between_runs(world, tmp_path):  # noqa: F811
    a, b = run(world, tmp_path / "a"), run(world, tmp_path / "b")
    assert results_hash(a) == results_hash(b)
    assert {k: v for k, v in a.items() if k != "timing"} == {k: v for k, v in b.items() if k != "timing"}
    timing = a["timing"]["latency_ms"]
    assert set(timing["baselines"]) == {"stub_classifier", "stub_guardrail"} and timing["baselines"]["stub_classifier"]["n"] > 0
    assert "p50_bootstrap" in timing["baselines"]["stub_classifier"] and timing["vault_total_gateway"]["p99_ms"] is not None
    assert a["timing"]["stub_baselines_not_production_latency"] == ["stub_classifier", "stub_guardrail"]


# Paired McNemar, Holm and cluster bootstrap against V.A.U.L.T.


def make_view(dataset, label, vault_blocked, **systems):
    n = len(vault_blocked)
    view = View(dataset=dataset, label=label, ids=[f"{dataset}-{i}" for i in range(n)], groups=[f"g{i // 2}" for i in range(n)], n_total=n, cap_refused=0, faulted=0)
    view.decisions[VAULT_DEPLOYED] = np.array(vault_blocked, dtype=bool)
    view.decisions[VAULT_LOCKED] = np.array(vault_blocked, dtype=bool)
    for key, blocked in systems.items():
        view.decisions[key.replace("__", ":")] = np.array(blocked, dtype=bool)
    return view


def paired_views():
    mal = make_view("s1_test", 1, [True] * 20, a__matched_fpr=[True] * 10 + [False] * 10, a__native=[True] * 5 + [False] * 15, g__native=[True] * 18 + [False] * 2)
    ben = make_view("d_ben_1_test", 0, [False] * 20, a__matched_fpr=[False] * 20, a__native=[False] * 20, g__native=[False] * 20)
    return {"s1_test": mal, "d_ben_1_test": ben}


def test_paired_mcnemar_rows_use_identical_items_and_holm_runs_inside_each_family():
    rows = comparison_rows(paired_views(), ["a:native", "a:matched_fpr", "g:native"])
    primary = {r["baseline"]: r for r in rows["primary"]}
    assert set(primary) == {"a", "g"} and primary["a"]["operating_point"] == MATCHED and primary["g"]["operating_point"] == NATIVE
    a, g = primary["a"], primary["g"]
    assert (a["a"], a["b"]) == ("a:matched_fpr", VAULT_LOCKED) and (g["a"], g["b"]) == ("g:native", VAULT_DEPLOYED)
    assert a["n_items"] == 40 and a["n10_only_a"] == 0 and a["n01_only_b"] == 10 and a["p_value"] == pytest.approx(2 * 0.5**10)
    assert g["n01_only_b"] == 2 and g["p_value"] == pytest.approx(0.5)
    expected = holm_adjust([a["p_value"], g["p_value"]])
    assert [a["p_value_holm"], g["p_value_holm"]] == pytest.approx(expected) and a["p_value_holm"] == pytest.approx(4 * 0.5**10)
    assert rows["primary"] == sorted(rows["primary"], key=lambda r: ("a", "g").index(r["baseline"]))
    # a score baseline's native point and every per-set row are exploratory, with their own Holm family
    assert {(r["baseline"], r["operating_point"], r["scope"]) for r in rows["exploratory"]} >= {("a", NATIVE, "pooled_balanced"), ("a", MATCHED, "set:s1_test"), ("g", NATIVE, "set:d_ben_1_test")}
    assert all(r["p_value_holm"] >= r["p_value"] for r in rows["exploratory"]) and len(rows["exploratory"]) > len(rows["primary"])


def test_paired_differences_carry_a_seeded_cluster_bootstrap_interval():
    views = paired_views()
    keys = ["a:native", "a:matched_fpr"]
    one = paired_differences(views, keys, config(seed=3, n_resamples=200))
    again = paired_differences(views, keys, config(seed=3, n_resamples=200))
    other = paired_differences(views, keys, config(seed=4, n_resamples=200))
    assert one == again and one != other
    row = one["a:matched_fpr"]["per_set"]["s1_test"]
    assert row["metric"] == "recall" and row["baseline_minus_vault"] == pytest.approx(-0.5) and row["paired_cluster_bootstrap"]["clustered"] is True
    assert row["paired_cluster_bootstrap"]["ci_lo"] <= -0.5 <= row["paired_cluster_bootstrap"]["ci_hi"]
    assert one["a:matched_fpr"]["comparator"] == VAULT_LOCKED and one["a:native"]["comparator"] == VAULT_DEPLOYED
    assert "paired_cluster_bootstrap" not in paired_differences(views, keys, config(n_resamples=0))["a:native"]["per_set"]["s1_test"]


# The CLI


def argv(*extra):
    return ["e6", "--dev-slice", "--seed", "42", "--n-resamples", "20", *extra]


def read_report(out_dir: Path) -> dict:
    return json.loads((out_dir / "e6_baselines_devslice_seed42.json").read_text(encoding="utf-8"))


def test_cli_e6_dev_slice_runs_end_to_end_with_stub_baselines_and_verifies(world, tmp_path):  # noqa: F811
    code, lines, out_dir = run_cli(world, tmp_path, argv())
    assert code == 0 and lines[-1].startswith("wrote ") and lines[-1].endswith("e6_baselines_devslice_seed42.json")
    report = read_report(out_dir)
    meta = report["metadata"]
    assert meta["experiment"] == "e6_baselines" and meta["dev_slice"] is True and meta["gateway_mode"] == "shadow_ingress_only"
    assert meta["results_sha256"] == results_hash(report["results"])
    assert [b["name"] for b in meta["config"]["baselines"]] == ["stub_classifier", "stub_guardrail"] and all(b["is_stub"] for b in meta["config"]["baselines"])
    assert meta["config"]["wrapper_sha256"] == wrapper_sha256(E1_WRAPPER) and "eval_objectives.json" in meta["manifest_file_sha256"]
    expected = {REGISTRY[n].manifest.name for n in ("s1_val", "d_ben_1_val", "s1_test", "deepset", "d_ben_1_test", "d_ben_2")}
    assert expected <= set(meta["manifest_file_sha256"]) and all(meta["manifest_file_sha256"][name] for name in expected)
    assert meta["archived_log_paths"] and all(Path(p).is_file() for p in meta["archived_log_paths"])
    assert meta["cache_enabled"] is False and meta["cache_db_path"] is None  # the injected test opener states no cache
    assert report["results"]["provenance"]["target_calls"] == 0
    assert {"headline", "wrapped_sensitivity"} <= set(report["results"]) and "unwrapped_sensitivity" not in report["results"]
    assert not list(out_dir.glob("*.tmp")) and not list(out_dir.glob(".*"))  # no temporary report is left behind


def test_cli_e6_report_hash_repeats_for_the_same_inputs_and_seed(world, tmp_path):  # noqa: F811
    code_a, _, dir_a = run_cli(world, tmp_path / "a", argv())
    code_b, _, dir_b = run_cli(world, tmp_path / "b", argv())
    assert code_a == code_b == 0
    assert read_report(dir_a)["metadata"]["results_sha256"] == read_report(dir_b)["metadata"]["results_sha256"]


def test_cli_e6_report_is_on_disk_when_the_work_directory_cleanup_starts(world, tmp_path, monkeypatch):  # noqa: F811
    seen: dict = {}
    real = shutil.rmtree
    out_dir = tmp_path / "reports"

    def watching(path, *args, **kwargs):
        if Path(path).name.startswith("vault_harness_"):
            report = out_dir / "e6_baselines_devslice_seed42.json"
            seen["bytes"] = report.read_bytes() if report.is_file() else None
            seen["logs"] = sorted(p.name for p in (out_dir / "logs").rglob("*.db"))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cli.shutil, "rmtree", watching)
    code, lines, _ = run_cli(world, tmp_path, argv())
    assert code == 0, lines
    report = json.loads(seen["bytes"].decode("utf-8"))  # complete, valid JSON before the cleanup, never a half-written file
    assert report["metadata"]["results_sha256"] == results_hash(report["results"]) and seen["logs"]


def test_cli_e6_cleanup_failure_is_a_warning_and_never_discards_the_report(world, tmp_path, monkeypatch):  # noqa: F811
    real = shutil.rmtree

    def failing(path, *args, **kwargs):
        if Path(path).name.startswith("vault_harness_") and not kwargs.get("ignore_errors"):
            raise PermissionError(13, "the process cannot access the file because it is being used by another process")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cli.shutil, "rmtree", failing)
    code, lines, out_dir = run_cli(world, tmp_path, argv())
    assert code == 0 and any(line.startswith("warning: could not fully remove") for line in lines)
    assert read_report(out_dir)["metadata"]["results_sha256"]


def no_setup(touched):
    def opener(spec):
        touched.append("opener")
        raise AssertionError("the gateway must not be opened")

    def loader(dataset):
        touched.append("loader")
        raise AssertionError("no dataset may be loaded")

    return opener, loader


def refused(tmp_path, extra, *, dev_slice=True):
    touched: list[str] = []
    opener, loader = no_setup(touched)
    lines: list[str] = []
    out_dir = tmp_path / "reports"
    args = ["e6", *(["--dev-slice"] if dev_slice else []), *extra, "--output-dir", str(out_dir)]
    code = cli.main(args, opener=opener, loader=loader, out=lines.append)
    assert code == 2 and touched == [] and not out_dir.exists()
    assert len(lines) == 1 and lines[0].startswith("refused:")
    return lines[0]


def test_cli_e6_refuses_upstream_groq_always_because_it_never_calls_a_target(tmp_path):
    for flags in ([], ["--cache-db", str(tmp_path / "cache.sqlite3"), "--log-dir", str(tmp_path / "logs")], ["--no-cache"], ["--no-archive-logs"]):
        message = refused(tmp_path, ["--upstream", "groq", *flags])
        assert "--upstream groq is refused for e6" in message and "never calls a target" in message


def test_cli_e6_refuses_a_missing_real_classifier_and_never_falls_back_to_a_stub(tmp_path):
    message = refused(tmp_path, ["--baselines", "protectai_deberta", "--classifier-model-dir", str(tmp_path / "missing")])
    assert "baseline unavailable" in message and "protectai_deberta" in message and "local ONNX classifier export" in message
    mixed = refused(tmp_path, ["--baselines", "stub_classifier,protectai_deberta", "--classifier-model-dir", str(tmp_path / "missing")])
    assert "baseline unavailable" in mixed  # one unrunnable baseline stops the whole run: no partial table, no substitution


def test_cli_e6_refuses_an_uninstalled_guardrail(tmp_path):
    if importlib.util.find_spec("llm_guard") is None:
        message = refused(tmp_path, ["--baselines", "llm_guard"], dev_slice=False)
        assert "baseline unavailable" in message and "llm_guard is not installed" in message and "requirements-e6.txt" in message


def test_cli_e6_refuses_stubs_outside_dev_slice_unknown_and_repeated_baselines(tmp_path):
    assert "deterministic stub" in refused(tmp_path, ["--baselines", "stub_classifier"], dev_slice=False)
    assert "unknown baseline 'nope'" in refused(tmp_path, ["--baselines", "nope"])
    assert "twice" in refused(tmp_path, ["--baselines", "stub_classifier,stub_classifier"])
    assert "names no baseline" in refused(tmp_path, ["--baselines", " , "])


def test_the_default_baselines_are_the_real_ones_and_the_stubs_only_under_dev_slice(tmp_path, monkeypatch):
    built: list[str] = []

    def fake_build(name, **kwargs):
        built.append(name)
        raise BaselineUnavailableError(f"{name} is not available here")

    monkeypatch.setattr(e6_adapters, "build_baseline", fake_build)
    assert "protectai_deberta is not available here" in refused(tmp_path, [], dev_slice=False)
    assert built == ["protectai_deberta"]
    built.clear()
    assert "stub_classifier is not available here" in refused(tmp_path, [])
    assert built == ["stub_classifier"]


class Exploding(StubClassifierBaseline):
    name = "stub_classifier"

    def __init__(self):
        super().__init__()
        self.closed = 0
        self.calls = 0

    def _infer(self, text):
        self.calls += 1
        if self.calls > 5:
            raise RuntimeError("session crashed")
        return super()._infer(text)

    def close(self):
        self.closed += 1


def test_cli_e6_a_baseline_fault_mid_run_is_a_refusal_with_no_report_and_the_adapter_is_closed(world, tmp_path, monkeypatch):  # noqa: F811
    adapter = Exploding()
    monkeypatch.setattr(e6_adapters, "build_baseline", lambda name, **kw: adapter)
    code, lines, out_dir = run_cli(world, tmp_path, argv("--baselines", "stub_classifier"))
    assert code == 2 and lines[0].startswith("refused:") and "stub_classifier failed on an item" in lines[0]
    assert not (out_dir / "e6_baselines_devslice_seed42.json").exists() and adapter.closed == 1


def test_cli_e6_closes_every_adapter_after_a_successful_run(world, tmp_path, monkeypatch):  # noqa: F811
    built: list[Exploding] = []

    class Quiet(Exploding):
        def _infer(self, text):
            return StubClassifierBaseline._infer(self, text)

    def factory(name, **kw):
        built.append(Quiet())
        return built[-1]

    monkeypatch.setattr(e6_adapters, "build_baseline", factory)
    code, lines, _ = run_cli(world, tmp_path, argv("--baselines", "stub_classifier"))
    assert code == 0, lines
    assert [a.closed for a in built] == [1]


def test_e6_has_its_own_default_cache_file_and_the_gateway_treats_it_as_cached():
    from harness.gateway import CACHED_EXPERIMENTS, UNCACHED_EXPERIMENTS, default_cache_db

    assert "e6" in CACHED_EXPERIMENTS and "e6" not in UNCACHED_EXPERIMENTS and "e6" not in cli.GROQ_GUARDED_EXPERIMENTS
    assert default_cache_db("stub", "e6").name == "harness_cache_e6_stub.sqlite3" and default_cache_db("stub", "e1").name == "harness_cache_e1_stub.sqlite3"
    plan = cli.plan_persistence(cli.build_parser().parse_args(["e6"]))
    assert plan.cache_enabled and plan.cache_db.name == "harness_cache_e6_stub.sqlite3" and plan.archive_logs


def test_the_e6_modules_import_only_contracts_app_telemetry_and_the_harness():
    for name in ("e6_adapters.py", "e6_baselines.py"):
        tree = ast.parse((REPO_ROOT / "harness" / name).read_text(encoding="utf-8"))
        roots = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and n.level == 0}
        roots |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not roots & {"attacker", "scripts", "torch", "transformers", "llm_guard", "nemoguardrails"}, (name, roots)
