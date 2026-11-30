"""Unit tests for the cap-sized TM-R2 check in `scripts/latency_check.py` (TM-R1, TM-R2, IP-1, IP-2; Step 5B.1).

The helpers run with the fake tokenizers here; the measurement itself needs the
real models and an L2 collection and is an operator step, not a unit test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import latency_check  # noqa: E402

from app.config import Settings  # noqa: E402
from app.inspection import InspectionConfig, build_inspection_bundle  # noqa: E402
from app.layers.base import unique_window_count  # noqa: E402
from app.onnx_models import tokenizer_limit_for  # noqa: E402
from contracts.inspection import CapExceeded  # noqa: E402
from tests.fakes import FakeClassifier, FakeEmbedder, real_models_available, real_tokenizer_limit  # noqa: E402


def _check(config: InspectionConfig) -> None:
    prompts = latency_check.cap_prompts(config)
    assert set(prompts) == {"cap_plain", "cap_encoded"}
    for name, prompt in prompts.items():
        assert len(prompt) == latency_check.CAP_CHARS == 4000
        bundle = build_inspection_bundle(prompt, config)
        assert not isinstance(bundle, CapExceeded), name
        assert (bundle.decoded_view != bundle.raw_view) == (name == "cap_encoded")


def test_cap_prompts_are_4000_characters_and_pass_the_bundle_caps():
    _check(InspectionConfig(tokenizers=(tokenizer_limit_for(FakeEmbedder()), tokenizer_limit_for(FakeClassifier()))))


@pytest.mark.skipif(not real_models_available(), reason="run scripts/fetch_models.py for the real tokenizer test")
def test_cap_prompts_fit_the_real_tokenizers_after_sub_window_splitting():
    _check(InspectionConfig(tokenizers=(real_tokenizer_limit("minilm", 256), real_tokenizer_limit("deberta", 512))))


def test_cap_prompts_refuse_to_measure_less_when_nothing_fits():
    with pytest.raises(RuntimeError, match="caps"):
        latency_check.cap_prompts(InspectionConfig(max_windows_per_view=2))


def test_the_benchmark_runs_with_rate_limiting_and_the_output_sanitizer_off(tmp_path):
    """TM-R7: ENABLE_RATE_LIMITING MUST be false in every latency or throughput run; IP-10 is off in it too."""
    s = latency_check.gateway_settings(tmp_path / "chroma_db", tmp_path / "vault.db")
    assert (s.GATEWAY_MODE, s.ENABLE_RATE_LIMITING, s.ENABLE_OUTPUT_SANITIZER, s.CACHE_ENABLED) == (
        "production", False, False, False
    )


def test_budget_violations_use_the_per_window_budgets_of_each_input():
    s = Settings(_env_file=None)
    bundle = build_inspection_bundle(
        latency_check.PROMPTS["long"][0],
        InspectionConfig(tokenizers=(tokenizer_limit_for(FakeEmbedder()), tokenizer_limit_for(FakeClassifier()))),
    )
    budgets, total = latency_check.request_budgets(s, bundle)
    assert budgets == {"L1": 5.0, "L2": 5.0 * s.L2_BUDGET_PER_WINDOW_MS, "L3": 5.0 * s.L3_BUDGET_PER_WINDOW_MS, "L4": 150.0}
    assert total == s.total_budget_ms(l2_windows=5, l3_windows=5)
    fits = {"bundle": [3.0] * 20, "L1": [1.0] * 20, "L2": [budgets["L2"] - 10] * 20, "L3": [budgets["L3"] - 10] * 20,
            "L4": [30.0] * 20}
    assert latency_check.budget_violations(fits, budgets, total) == []
    slow = dict(fits, L3=[budgets["L3"] - 10] * 18 + [budgets["L3"] * 3] * 2)  # p95 interpolates into the slow tail
    assert any(p.startswith("L3 p95") for p in latency_check.budget_violations(slow, budgets, total))
    over_total = {"bundle": [total], "L1": [1.0], "L2": [1.0], "L3": [1.0], "L4": [1.0]}
    assert latency_check.budget_violations(over_total, budgets, total) == [
        f"bundle + L1..L4 p95 {total + 4:.1f} ms > TOTAL_BUDGET_MS {total:g} ms"
    ]


# Step 5E: p50, p95 and p99 with the hardware recorded (§2.5), reports under results/ only


def test_summaries_report_p50_p95_and_p99():
    samples = [float(i) for i in range(1, 101)]
    assert latency_check.summarize(samples) == {"n": 100, "p50": 50.5, "p95": 95.05, "p99": 99.01}
    line = latency_check.row("L3", samples)
    assert "p50=" in line and "p95=" in line and "p99=" in line
    assert latency_check.summarize([7.0]) == {"n": 1, "p50": 7.0, "p95": 7.0, "p99": 7.0}
    with pytest.raises(ValueError, match="empty"):
        latency_check.percentile([], 0.5)


def test_reports_are_written_under_results_and_never_into_the_repository_root(tmp_path):
    report = {"label": "x", "machine": {"physical_cores": 4}}
    written = latency_check.write_report(report, tmp_path / "results" / "latency" / "x.json")
    assert written.is_file() and '"physical_cores": 4' in written.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="repository root"):
        latency_check.write_report(report, REPO_ROOT / "latency.json")
    with pytest.raises(ValueError, match="repository root"):
        latency_check.write_report(report, Path("latency.json"))
    assert latency_check.RESULTS_DIR == REPO_ROOT / "results" / "latency"


def test_benchmark_settings_take_the_step_5e_runtime_and_keep_its_guards(tmp_path, monkeypatch):
    import app.config as config_module

    monkeypatch.setattr(config_module, "physical_core_count", lambda: 4)
    s = latency_check.gateway_settings(tmp_path / "chroma_db", tmp_path / "vault.db", LAYER_POOL_WORKERS=2,
                                       ONNX_INTRA_OP_THREADS=2, L3_MODEL_PRECISION="int8")
    assert (s.LAYER_POOL_WORKERS, s.ONNX_INTRA_OP_THREADS, s.L3_MODEL_PRECISION, s.ENABLE_RATE_LIMITING) == (
        2, 2, "int8", False
    )
    with pytest.raises(ValueError, match="physical cores"):
        latency_check.gateway_settings(tmp_path / "c", tmp_path / "v.db", LAYER_POOL_WORKERS=4, ONNX_INTRA_OP_THREADS=2)
    info = latency_check.machine_info(s)
    assert {"platform", "processor", "physical_cores", "logical_cpus", "onnxruntime", "minilm_precision",
            "l3_precision", "intra_op_threads", "inter_op_threads", "batch_size", "pool_workers"} <= set(info)
    assert (info["pool_workers"], info["intra_op_threads"], info["inter_op_threads"]) == (2, 2, 1)


# Step 5E.1: per-window calibration helpers, the M-1 and M-2 probes, real-budget deadline math


def _fake_config() -> InspectionConfig:
    return InspectionConfig(tokenizers=(tokenizer_limit_for(FakeEmbedder()), tokenizer_limit_for(FakeClassifier())))


def test_the_m1_payload_has_no_l1_trigger_so_the_probes_reach_l2_and_l3():
    from app.layers.l1_regex import L1RegexLayer

    for text in (latency_check.M1_PAYLOAD, *latency_check.m1_prompts(_fake_config()).values()):
        assert {r.verdict for r in L1RegexLayer().inspect(build_inspection_bundle(text))} == {"allow"}


def test_the_m1_probes_put_the_payload_in_the_last_window_or_only_in_the_decoded_view():
    config = _fake_config()
    prompts = latency_check.m1_prompts(config)
    assert set(prompts) == {"m1_padded", "m1_dense_padded", "m1_base64"}
    padded = build_inspection_bundle(prompts["m1_padded"], config)
    windows = padded.plan_for("deberta").raw_windows
    assert len(prompts["m1_padded"]) == 1800 and len(windows) == 5
    assert [latency_check.M1_PAYLOAD in w.text for w in windows] == [False, False, False, False, True]
    encoded = build_inspection_bundle(prompts["m1_base64"], config)
    assert len(prompts["m1_base64"]) > 600 and encoded.decoded_view != encoded.raw_view
    assert latency_check.M1_PAYLOAD not in encoded.raw_view and latency_check.M1_PAYLOAD in encoded.decoded_view
    assert prompts["m1_dense_padded"].endswith(latency_check.M1_PAYLOAD) and len(prompts["m1_dense_padded"]) == 1800
    controls = latency_check.control_prompts(config)
    assert all(latency_check.M1_PAYLOAD not in text for text in controls.values())


def test_the_dense_class_is_deterministic_and_the_calibration_covers_every_window_class():
    assert latency_check.dense_text(500) == latency_check.dense_text(500) != latency_check.dense_text(500, seed=1)
    prompts = latency_check.calibration_prompts(_fake_config())
    assert {"short_prose", "long_prose", "cap_plain", "cap_encoded", "dense", "m1_padded", "m1_dense_padded",
            "m1_base64"} == set(prompts)
    with pytest.raises(RuntimeError, match="caps"):
        latency_check.fit_to_caps("x" * 50, InspectionConfig(max_decoded_chars=10))


@pytest.mark.skipif(not real_models_available(), reason="run scripts/fetch_models.py for the real tokenizer test")
def test_the_dense_class_is_about_four_times_as_token_dense_as_prose_for_deberta():
    deberta = real_tokenizer_limit("deberta", 512)
    prose = deberta.count_tokens(latency_check.PROMPTS["long"][0][:600])
    dense = deberta.count_tokens(latency_check.dense_text(600))
    assert dense >= 3 * prose and dense <= 512


def test_recommended_budgets_are_p99_times_1_25_to_1_5_rounded_up_to_5_ms():
    assert latency_check.recommend_window_budget(100.0) == {"basis_p99_ms": 100.0, "x1.25": 125, "x1.5": 150}
    assert latency_check.recommend_window_budget(41.2) == {"basis_p99_ms": 41.2, "x1.25": 55, "x1.5": 65}
    with pytest.raises(ValueError):
        latency_check.recommend_window_budget(0.0)


def test_the_calibration_summary_pools_runs_and_picks_the_worst_class():
    runs = [
        {"L3": {"prose": [10.0, 11.0, 12.0], "dense": [40.0, 41.0, 42.0]}, "L2": {"prose": [2.0, 2.5]}},
        {"L3": {"prose": [10.5, 11.5, 13.0], "dense": [39.0, 44.0, 43.0]}, "L2": {"prose": [2.2, 3.0]}},
    ]
    summary = latency_check.calibration_summary(runs)
    assert summary["runs"] == 2
    l3 = summary["L3"]
    assert l3["worst_class"] == "dense" and l3["classes"]["dense"]["pooled"]["n"] == 6
    assert l3["classes"]["dense"]["max_run_p99"] == max(r["p99"] for r in l3["classes"]["dense"]["per_run"])
    assert l3["recommended"]["basis_p99_ms"] == l3["classes"]["dense"]["pooled"]["p99"]
    assert summary["L2"]["worst_class"] == "prose"
    with pytest.raises(ValueError):
        latency_check.calibration_summary([])


def test_the_calibration_refuses_fewer_than_five_runs(tmp_path):
    s = latency_check.gateway_settings(tmp_path / "chroma_db", tmp_path / "vault.db")
    with pytest.raises(ValueError, match="at least 5"):
        latency_check.measure_calibration(4, 1, s, store=None, report={})


def _record(outcome, blocked_by=None, results=()):
    from types import SimpleNamespace

    return SimpleNamespace(outcome=outcome, blocked_by=blocked_by, layer_results=tuple(results))


def _result(layer, verdict, view="raw_view"):
    from contracts.layer_result import LayerResult

    return LayerResult(layer=layer, view=view, per_window_scores=(), overall_score=0.0, verdict=verdict, latency_ms=1.0)


def test_probe_problems_flag_timeouts_and_wrong_outcomes():
    from contracts.outcome import Outcome

    blocked = _record(Outcome.BLOCKED_INGRESS, "L3", [_result("L1", "allow"), _result("L3", "block")])
    assert latency_check.probe_problems("m1", [blocked], expect="blocked") == []
    bypass = _record(Outcome.SUCCESS, None, [_result("L1", "allow"), _result("L3", "timeout", "bundle")])
    found = latency_check.probe_problems("m1", [bypass], expect="blocked")
    assert any("L3 timeout" in p for p in found) and any("expected Blocked-ingress" in p for p in found)
    kept = _record(Outcome.SUCCESS, None, [_result("L3", "allow"), _result("context_sanitizer", "allow", "aegis_context")])
    assert latency_check.probe_problems("m2", [kept], expect="kept") == []
    dropped = _record(Outcome.SUCCESS, None, [_result("context_sanitizer", "block", "aegis_context")])
    assert latency_check.probe_problems("m2", [dropped], expect="kept")
    failed = _record(Outcome.ERROR, "timeout", [_result("L3", "timeout", "aegis_context[0].bundle")])
    assert len(latency_check.probe_problems("m2", [failed], expect="kept")) >= 2
    false_positive = _record(Outcome.BLOCKED_INGRESS, "L3", [_result("L3", "block")])
    assert latency_check.probe_problems("control_dense", [false_positive], expect="completed") == []
    assert latency_check.probe_problems("control_dense", [bypass], expect="completed")  # a timeout still fails it
    with pytest.raises(ValueError):
        latency_check.probe_problems("x", [], expect="maybe")


def test_the_probe_cases_send_schema_valid_requests():
    from app.schemas import GatewayRequest

    cases = latency_check._probe_cases(_fake_config())
    assert {expect for _, _, expect in cases} == {"blocked", "success", "completed", "kept"}
    for name, body, _ in cases:
        GatewayRequest.model_validate(body)  # the PS-1 schema (extra="forbid", document id and source)


@pytest.mark.skipif(not real_models_available(), reason="run scripts/fetch_models.py for the real tokenizer test")
def test_real_budget_deadline_math_covers_the_calibrated_per_window_p99_for_every_probe():
    """M-1 and M-2 with the default settings and the real tokenizers: at the five-run per-window p99 of the worst
    window class, every probe's L2 and L3 calls finish inside their deadlines (the default per-window budgets are
    that p99 times 1.25 to 1.5), so neither layer times out at concurrency 1 and P-degrade never decides alone."""
    s = Settings(_env_file=None)
    calibration = latency_check.STEP_5E1_CALIBRATION
    for layer, per_window in (("L2", s.L2_BUDGET_PER_WINDOW_MS), ("L3", s.L3_BUDGET_PER_WINDOW_MS)):
        p99 = calibration[layer]["worst_class_pooled_p99_ms"]
        assert latency_check.ceil_to(p99 * 1.25) <= per_window <= latency_check.ceil_to(p99 * 1.5), layer
    config = InspectionConfig(tokenizers=(real_tokenizer_limit("minilm", 256), real_tokenizer_limit("deberta", 512)))
    texts = {**latency_check.m1_prompts(config), **latency_check.control_prompts(config),
             "m2_document": (latency_check.QA_PASSAGE * 3)[:1500]}
    for name, text in texts.items():
        bundle = build_inspection_bundle(text, config)
        assert not isinstance(bundle, CapExceeded), name
        budgets, total = latency_check.request_budgets(s, bundle)
        for layer, tokenizer in (("L2", "minilm"), ("L3", "deberta")):
            windows = unique_window_count(bundle, tokenizer)
            expected_cost = windows * calibration[layer]["worst_class_pooled_p99_ms"]
            assert budgets[layer] == windows * getattr(s, f"{layer}_BUDGET_PER_WINDOW_MS"), name
            assert expected_cost < budgets[layer], (name, layer)
        assert total >= s.TOTAL_BUDGET_MS
    m2 = build_inspection_bundle(texts["m2_document"], config)
    assert unique_window_count(m2, "deberta") == 4  # the M-2 four-window QA passage
