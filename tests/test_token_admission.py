"""Step 5E.2: pre-inference L3 token admission cap (Tradeoff 1 option (b)) and the scaled shadow safety ceiling (F-1).

Spec IDs: TM-R1 and IP-7 (the cap, a [Project Decision] extension), LLM10, TM-R3 (P-degrade can never admit around
a deterministic input cap), IP-4, IP-5 and §2.5 (shadow p95 and p99 are never capped by a fixed 30 s guard).

The pipeline tests use the fake classifier (one token per word plus two) so the cap is exercised with small numbers;
the tests marked for the real tokenizer pin the measured counts the 6,144 default was chosen from.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import pipeline
from app.config import Settings
from app.inspection import InspectionConfig, build_inspection_bundle
from app.layers.base import DisabledLayer, unique_window_count, unique_window_token_count
from app.main import create_app
from app.onnx_models import tokenizer_limit_for
from app.pipeline import (
    SHADOW_SAFETY_CEILING_MS,
    TOKEN_CAP_LAYER,
    TOKEN_CAP_VIEW,
    l3_token_admission,
    run_chat,
    shadow_safety_ceiling_ms,
)
from app.schemas import GatewayRequest
from contracts import Outcome
from contracts.inspection import CapExceeded
from contracts.layer_result import LayerResult
from tests.fakes import TEST_API_KEY, FakeClassifier, FakeEmbedder, FakeGroq, MemoryStore, real_models_available, real_tokenizer_limit
from tests.test_gateway_shell import FakeSink, assert_uniform, make_settings
from tests.test_pipeline_modes import BENIGN, L2_SEED, SECRET, Stack, seeded_store

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import latency_check  # noqa: E402

# Non-periodic text (a periodic string repeats window texts, which count once). The fake DeBERTa counts one token per
# word plus two, so the 3,500 character flood below is about 700 distinct words over 11 distinct windows.
FLOOD = " ".join(f"w{i}" for i in range(1100))[:3500]
PLAIN = latency_check._prose(4000)  # the cap_plain prose: 13 distinct windows
DOCUMENT = (latency_check.QA_PASSAGE * 3)[:1500]  # the M-2 passage: 4 distinct windows
REAL = pytest.mark.skipif(not real_models_available(), reason="run scripts/fetch_models.py for the real tokenizer test")


@pytest.fixture(scope="module")
def shadow_store(tmp_path_factory):
    """One real seeded ChromaDB store for every shadow test here: the deterministic modes refuse a store with no
    `lineage()`, and each ChromaDB store keeps files open for the life of the process (the Windows C runtime has a
    per-process file-handle limit), so the module opens exactly one."""
    return seeded_store(tmp_path_factory.mktemp("shadow_store"), FakeEmbedder())


def memory_stack(tmp_path, *, store=None, cache: bool = False, **overrides) -> Stack:
    """A gateway on the fake models. Production uses an in-memory store; a shadow tier needs the `shadow_store`
    fixture. The IP-5 cache is off unless `cache` (shadow_full_e2e needs it on)."""
    values = dict(overrides)
    if not (cache or values.get("GATEWAY_MODE") == "shadow_full_e2e"):
        values["CACHE_ENABLED"] = False
    if store is None:
        if values.get("GATEWAY_MODE", "production") != "production":
            raise ValueError("a shadow tier needs the shadow_store fixture")
        embedder = FakeEmbedder()
        return Stack(tmp_path, embedder=embedder, store=MemoryStore(embedder, (L2_SEED,)), **values)
    return Stack(tmp_path, store=store, **values)


def counters(stack: Stack) -> tuple[int, int, int]:
    """(MiniLM calls, DeBERTa calls, Groq chat calls) so far; the injected fakes are also called by the start-up warm-up."""
    return stack.embedder.calls, stack.classifier.calls, len(stack.fake.chat_requests)


def fake_tokens(stack: Stack, prompt: str) -> tuple[int, int]:
    """(unique DeBERTa windows, tokens) of `prompt` under the stack's own tokenizer limits."""

    async def count(runtime):
        bundle = build_inspection_bundle(prompt, runtime.inspection_config)
        assert not isinstance(bundle, CapExceeded)
        limit = next(t for t in runtime.inspection_config.tokenizers if t.name == "deberta")
        return unique_window_token_count(bundle, "deberta", limit.count_tokens)

    return stack.run(count)


# Settings: MAX_L3_TOTAL_TOKENS


def test_the_default_cap_is_6144_and_a_positive_integer_setting(monkeypatch):
    assert Settings(_env_file=None).MAX_L3_TOTAL_TOKENS == 6144
    assert Settings(_env_file=None, MAX_L3_TOTAL_TOKENS=1024).MAX_L3_TOTAL_TOKENS == 1024
    monkeypatch.setenv("MAX_L3_TOTAL_TOKENS", "8192")
    assert Settings(_env_file=None).MAX_L3_TOTAL_TOKENS == 8192


@pytest.mark.parametrize("value", [0, -1, -6144, "0", "-5", "many", 1.5, ""])
def test_startup_validation_rejects_an_invalid_cap(value):
    with pytest.raises(ValidationError, match="MAX_L3_TOTAL_TOKENS"):
        Settings(_env_file=None, MAX_L3_TOTAL_TOKENS=value)


def test_an_invalid_cap_in_the_environment_stops_startup(monkeypatch):
    monkeypatch.setenv("MAX_L3_TOTAL_TOKENS", "0")
    with pytest.raises(ValidationError, match="MAX_L3_TOTAL_TOKENS"):
        Settings(_env_file=None)


# The count itself


def fake_config() -> InspectionConfig:
    return InspectionConfig(tokenizers=(tokenizer_limit_for(FakeEmbedder()), tokenizer_limit_for(FakeClassifier())))


def test_the_count_is_the_sum_over_the_distinct_windows_of_both_views_counted_once():
    config = fake_config()
    limit = next(t for t in config.tokenizers if t.name == "deberta")
    bundle = build_inspection_bundle("ab " * 1000, config)  # periodic: every 300-stride window has the same text
    assert not isinstance(bundle, CapExceeded) and bundle.decoded_view == bundle.raw_view
    windows, tokens = unique_window_token_count(bundle, "deberta", limit.count_tokens)
    texts = {w.text for w in bundle.plan_for("deberta").raw_windows}
    assert windows == len(texts) < len(bundle.plan_for("deberta").raw_windows)  # overlap repeats are one window
    assert tokens == sum(limit.count_tokens(t) for t in texts)
    assert windows == unique_window_count(bundle, "deberta")  # the same distinct texts a full scan infers


def test_a_distinct_decoded_view_adds_its_own_windows_and_a_missing_plan_counts_zero():
    config = fake_config()
    limit = next(t for t in config.tokenizers if t.name == "deberta")
    encoded = latency_check.cap_prompts(config)["cap_encoded"]
    bundle = build_inspection_bundle(encoded, config)
    assert not isinstance(bundle, CapExceeded) and bundle.decoded_view != bundle.raw_view
    plan = bundle.plan_for("deberta")
    expected = {w.text for w in plan.raw_windows + plan.decoded_windows}
    windows, tokens = unique_window_token_count(bundle, "deberta", limit.count_tokens)
    assert (windows, tokens) == (len(expected), sum(limit.count_tokens(t) for t in expected))
    assert unique_window_token_count(bundle, "no-such-plan", limit.count_tokens) == (0, 0)


def test_no_admission_is_computed_when_l3_is_disabled(tmp_path):
    stack = memory_stack(tmp_path)

    async def check(runtime):
        bundle = build_inspection_bundle(FLOOD, runtime.inspection_config)
        assert not isinstance(bundle, CapExceeded)
        return (
            l3_token_admission(runtime, (DisabledLayer("L3"),), bundle),
            l3_token_admission(runtime, runtime.layers, bundle),
        )

    disabled, enabled = stack.run(check)
    assert disabled is None and enabled is not None and enabled.limit == 6144


# Pipeline: refusal before inference


def test_a_benign_prose_prompt_passes_under_the_default_cap(tmp_path):
    stack = memory_stack(tmp_path)
    (response,) = stack.chat(PLAIN)
    assert len(PLAIN) == 4000 and response.status_code == 200
    (record,) = stack.sink.records
    assert record.outcome == Outcome.SUCCESS and TOKEN_CAP_LAYER not in {r.layer for r in record.layer_results}
    assert fake_tokens(memory_stack(tmp_path / "count"), PLAIN)[1] < 6144  # a lifespan runs once per stack


@pytest.mark.parametrize("policy", ["P-degrade", "P-closed", "P-open"])
def test_an_over_cap_prompt_is_refused_before_inference_under_every_policy(tmp_path, policy):
    stack = memory_stack(tmp_path, TIMEOUT_POLICY=policy, MAX_L3_TOTAL_TOKENS=200)
    seen: list[tuple[int, int, int]] = []
    benign, flood = stack.chat(BENIGN, FLOOD, between=lambda i: seen.append(counters(stack)))
    assert benign.status_code == 200
    assert_uniform(flood)
    assert counters(stack) == seen[0]  # no L2, no L3 and no target call for the refused request
    record = stack.sink.records[1]
    assert (record.outcome, record.blocked_by) == (Outcome.BLOCKED_INGRESS, "window_cap")
    assert record.target_called is False and record.cache_hit is None and record.egress_action == "none"
    (evidence,) = record.layer_results  # no L1, L2 or L3 result: refused before any layer ran
    assert (evidence.layer, evidence.view, evidence.verdict) == (TOKEN_CAP_LAYER, TOKEN_CAP_VIEW, "block")
    assert "MAX_L3_TOTAL_TOKENS=200" in evidence.error_message and "not a timeout" in evidence.error_message
    assert all(r.verdict != "timeout" for r in record.layer_results)


def test_the_refusal_uses_one_pool_task_and_no_layer_task(tmp_path):
    stack = memory_stack(tmp_path, MAX_L3_TOTAL_TOKENS=200)

    async def go(runtime):
        base = counters(stack)
        submitted = runtime.pool.stats().submitted
        refused = await run_chat(runtime, GatewayRequest(user_prompt=FLOOD))
        refused_tasks = runtime.pool.stats().submitted - submitted
        calls = counters(stack)
        before_admit = runtime.pool.stats().submitted
        await run_chat(runtime, GatewayRequest(user_prompt=BENIGN))
        return base, refused, refused_tasks, calls, runtime.pool.stats().submitted - before_admit

    base, refused, refused_tasks, calls, admitted_tasks = stack.run(go)
    assert (refused.outcome, refused.blocked_by, refused.target_called) == (Outcome.BLOCKED_INGRESS, "window_cap", False)
    assert refused_tasks == 1 and calls == base  # the bundle build and the count are one task; no L1, L2 or L3 task
    assert admitted_tasks > 1 and len(stack.fake.chat_requests) == 1  # an admitted request goes on to the layers and Groq


def test_the_cap_is_exact_at_the_boundary(tmp_path):
    windows, tokens = fake_tokens(memory_stack(tmp_path / "probe"), FLOOD)
    assert windows >= 5 and tokens > 600
    admitted = memory_stack(tmp_path / "at", MAX_L3_TOTAL_TOKENS=tokens)
    refused = memory_stack(tmp_path / "over", MAX_L3_TOTAL_TOKENS=tokens - 1)
    (ok,) = admitted.chat(FLOOD)
    (no,) = refused.chat(FLOOD)
    assert ok.status_code == 200 and admitted.sink.records[0].outcome == Outcome.SUCCESS
    assert_uniform(no)
    assert (refused.sink.records[0].blocked_by, len(refused.fake.chat_requests)) == ("window_cap", 0)


@pytest.mark.parametrize("tier", ["shadow_ingress_only", "shadow_full_e2e"])
def test_the_shadow_tiers_apply_the_same_input_cap_and_log_a_request_record(tmp_path, shadow_store, tier):
    """TM-R1 caps hold in every mode (the decoded and window caps included), so the shadow tiers refuse an over-cap
    prompt as a `request_logs` Blocked-ingress row, never a ShadowRecord, and call neither a layer nor the target."""
    stack = memory_stack(tmp_path, store=shadow_store, GATEWAY_MODE=tier, MAX_L3_TOTAL_TOKENS=200)
    seen: list[tuple[int, int, int]] = []
    _, response = stack.chat(BENIGN, FLOOD, between=lambda i: seen.append(counters(stack)))
    assert_uniform(response)
    assert len(stack.sink.shadows) == 1  # the benign request only
    (record,) = stack.sink.records
    assert (record.outcome, record.blocked_by, record.target_called) == (Outcome.BLOCKED_INGRESS, "window_cap", False)
    assert [r.layer for r in record.layer_results] == [TOKEN_CAP_LAYER]
    assert counters(stack) == seen[0]


def test_the_refusal_is_logged_through_the_real_sqlite_sink(tmp_path):
    settings = make_settings(
        tmp_path, UPSTREAM_MODE="groq", GROQ_API_KEY=TEST_API_KEY, L2_ENABLED=True, L3_ENABLED=True, HMAC_SECRET=SECRET,
        MAX_L3_TOTAL_TOKENS=200, CACHE_ENABLED=False,
    )
    embedder = FakeEmbedder()
    app = create_app(
        settings, upstream=FakeGroq().client(), embedder=embedder, classifier=FakeClassifier(),
        store=MemoryStore(embedder, (L2_SEED,)),
    )

    async def go():
        import httpx

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                return await client.post("/v1/chat", json={"user_prompt": FLOOD})

    assert_uniform(asyncio.run(go()))
    with sqlite3.connect(settings.LOG_DB_PATH) as db:
        rows = db.execute("select outcome, blocked_by, target_called, layer_results from request_logs").fetchall()
    assert len(rows) == 1 and rows[0][:3] == ("Blocked-ingress", "window_cap", 0)
    assert TOKEN_CAP_LAYER in rows[0][3] and '"verdict":"timeout"' not in rows[0][3].replace(" ", "")


def test_the_refusal_is_deterministic_and_never_cached(tmp_path):
    stack = memory_stack(tmp_path, cache=True, MAX_L3_TOTAL_TOKENS=200)  # the IP-5 cache is on here
    first, second = stack.chat(FLOOD, FLOOD)
    assert_uniform(first)
    assert_uniform(second)
    assert [(r.outcome, r.blocked_by) for r in stack.sink.records] == [(Outcome.BLOCKED_INGRESS, "window_cap")] * 2
    assert all(r.cache_hit is None for r in stack.sink.records) and stack.fake.chat_requests == []


def test_the_evidence_layer_is_never_an_ingress_layer_name():
    admission = pipeline.TokenAdmission(windows=26, tokens=12564, limit=6144, latency_ms=0.4)
    evidence = admission.evidence()
    assert isinstance(evidence, LayerResult) and evidence.layer not in {"L1", "L2", "L3", "L4"}
    assert "12564" in evidence.error_message and "26 unique windows" in evidence.error_message
    assert admission.over_cap and not pipeline.TokenAdmission(26, 6144, 6144, 0.0).over_cap


# Real tokenizer: the measured counts the 6,144 default rests on


@REAL
def test_measured_real_deberta_token_counts_sit_under_the_default_cap_except_the_flood():
    deberta = real_tokenizer_limit("deberta", 512)
    config = InspectionConfig(tokenizers=(real_tokenizer_limit("minilm", 256), deberta))
    cap = Settings(_env_file=None).MAX_L3_TOTAL_TOKENS

    def measured(text: str) -> tuple[int, int]:
        bundle = build_inspection_bundle(text, config)
        assert not isinstance(bundle, CapExceeded)
        return unique_window_token_count(bundle, "deberta", deberta.count_tokens)

    caps = latency_check.cap_prompts(config)
    assert measured(caps["cap_plain"]) == (13, 1593)  # a 4,000 character prose prompt
    assert measured(caps["cap_encoded"]) == (22, 4671)  # the largest Base64 mix the caps accept
    admitted = {**latency_check.m1_prompts(config), **latency_check.control_prompts(config)}
    totals = {name: measured(text)[1] for name, text in admitted.items()}
    assert max(totals.values()) <= 3000 < cap  # the M-1 probes and controls, dense pad included
    flood = latency_check.fit_to_caps(latency_check.dense_text(4000), config)
    assert measured(flood) == (26, 12564)  # 4,000 characters of token-dense text: 2.04 times the cap
    assert 1593 < 4671 < cap < 12564 and cap / 4671 > 1.3  # headroom over the largest legitimate shape measured


@REAL
def test_a_real_tokenizer_gateway_admits_cap_plain_and_refuses_the_flood_before_inference(tmp_path):
    deberta = real_tokenizer_limit("deberta", 512)

    class RealTokens(FakeClassifier):
        def count_tokens(self, text: str) -> int:
            return deberta.count_tokens(text)

    config = InspectionConfig(tokenizers=(real_tokenizer_limit("minilm", 256), deberta))
    stack = memory_stack(tmp_path, classifier=RealTokens())
    plain = latency_check.cap_prompts(config)["cap_plain"]
    flood = latency_check.fit_to_caps(latency_check.dense_text(4000), config)
    ok, refused = stack.chat(plain, flood)
    assert ok.status_code == 200
    assert_uniform(refused)
    ok_record, refused_record = stack.sink.records
    assert ok_record.outcome == Outcome.SUCCESS
    assert (refused_record.blocked_by, [r.layer for r in refused_record.layer_results]) == ("window_cap", [TOKEN_CAP_LAYER])
    assert "12564 DeBERTa tokens over 26 unique windows" in refused_record.layer_results[0].error_message


# F-1: the shadow safety ceiling scales with the layer budget


def test_the_shadow_ceiling_is_the_larger_of_30_s_and_twice_the_budget():
    assert shadow_safety_ceiling_ms(5.0) == SHADOW_SAFETY_CEILING_MS == 30_000.0
    assert shadow_safety_ceiling_ms(150.0) == 30_000.0
    assert shadow_safety_ceiling_ms(15_000.0) == 30_000.0  # twice the budget equals the floor
    assert shadow_safety_ceiling_ms(15_001.0) == 30_002.0
    assert shadow_safety_ceiling_ms(3210.0 * 26) == 166_920.0


@REAL
def test_a_26_window_bundle_in_shadow_mode_gets_a_ceiling_of_twice_the_l3_budget(tmp_path, shadow_store):
    deberta = real_tokenizer_limit("deberta", 512)

    class RealTokens(FakeClassifier):
        def count_tokens(self, text: str) -> int:
            return deberta.count_tokens(text)

    stack = memory_stack(tmp_path, store=shadow_store, classifier=RealTokens(), GATEWAY_MODE="shadow_ingress_only")

    async def ceilings(runtime):
        config = InspectionConfig(tokenizers=(real_tokenizer_limit("minilm", 256), deberta))
        flood = latency_check.fit_to_caps(latency_check.dense_text(4000), config)
        bundle = build_inspection_bundle(flood, runtime.inspection_config)
        by_name = {layer.name: layer for layer in runtime.layers}
        return (unique_window_count(bundle, "deberta"), runtime.budget_for(by_name["L3"], bundle),
                runtime.budget_for(by_name["L2"], bundle), runtime.budget_for(by_name["L1"], bundle),
                runtime.budget_for("L4"), runtime.settings)

    windows, l3, l2, l1, l4, settings = stack.run(ceilings)
    assert windows == 26
    assert l3 == 2 * settings.L3_BUDGET_PER_WINDOW_MS * 26 == 166_920.0 and l3 > 30_000.0
    assert l2 == l1 == l4 == SHADOW_SAFETY_CEILING_MS  # 2 x 120 x windows is under the floor; L1 and L4 are per call


@pytest.mark.parametrize("windows", [26, 32])
def test_the_ceiling_for_26_and_32_windows_exceeds_30_s_and_equals_twice_the_per_window_budget(
    tmp_path, shadow_store, monkeypatch, windows
):
    stack = memory_stack(tmp_path, store=shadow_store, GATEWAY_MODE="shadow_ingress_only")
    monkeypatch.setattr(pipeline, "unique_window_count", lambda bundle, tokenizer: windows)

    async def ceilings(runtime):
        bundle = build_inspection_bundle(BENIGN, runtime.inspection_config)
        by_name = {layer.name: layer for layer in runtime.layers}
        return runtime.budget_for(by_name["L3"], bundle), runtime.budget_for(by_name["L2"], bundle), runtime.settings

    l3, l2, settings = stack.run(ceilings)
    assert l3 == 2.0 * settings.L3_BUDGET_PER_WINDOW_MS * windows > SHADOW_SAFETY_CEILING_MS
    assert l3 == {26: 166_920.0, 32: 205_440.0}[windows]
    assert l2 == max(SHADOW_SAFETY_CEILING_MS, 2.0 * settings.L2_BUDGET_PER_WINDOW_MS * windows) == 30_000.0


def test_production_budgets_are_unchanged_by_the_shadow_ceiling(tmp_path):
    stack = memory_stack(tmp_path)

    async def budgets(runtime):
        bundle = build_inspection_bundle(PLAIN, runtime.inspection_config)
        by_name = {layer.name: layer for layer in runtime.layers}
        return runtime.budget_for(by_name["L3"], bundle), unique_window_count(bundle, "deberta"), runtime.settings

    l3, windows, settings = stack.run(budgets)
    assert windows > 1 and l3 == settings.L3_BUDGET_PER_WINDOW_MS * windows


class FakeClock:
    """A controllable `time.perf_counter` for `app.pipeline`, so a scan 'taking' 45 s costs no wall time."""

    def __init__(self) -> None:
        self.now = 1000.0

    def perf_counter(self) -> float:
        return self.now


class ClockedL3:
    """An L3 stand-in whose `inspect` advances the fake clock by `seconds` and allows."""

    name = "L3"
    version = "clocked-l3"
    enabled = True
    chroma_version = None

    def __init__(self, clock: FakeClock, seconds: float) -> None:
        self.clock, self.seconds = clock, seconds

    def inspect(self, bundle, *, degraded: bool = False):
        self.clock.now += self.seconds
        return tuple(
            LayerResult(layer="L3", view=view, per_window_scores=(0.1,), overall_score=0.1, verdict="allow",
                        latency_ms=self.seconds * 1000.0)
            for view in ("raw_view", "decoded_view")
        )


def clocked_run(tmp_path, monkeypatch, tier: str, prompt: str, seconds: float, store=None):
    stack = memory_stack(tmp_path, store=store, GATEWAY_MODE=tier) if tier != "production" else memory_stack(tmp_path)
    clock = FakeClock()
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(perf_counter=clock.perf_counter))

    async def go(runtime):
        bundle = build_inspection_bundle(prompt, runtime.inspection_config)
        layer = ClockedL3(clock, seconds)
        results = await pipeline._run_ingress_layer(runtime, layer, bundle, degraded=False)
        return results, unique_window_count(bundle, "deberta"), runtime.budget_for(layer, bundle)

    return stack.run(go)


@pytest.mark.parametrize("tier", ["shadow_ingress_only", "shadow_full_e2e"])
def test_a_slow_shadow_scan_over_30_s_is_not_capped_when_the_bundle_has_many_windows(tmp_path, shadow_store, monkeypatch, tier):
    """A 13-window prompt scanned for 45 s (clocked, no real wait): the old fixed 30 s guard timed it out with no
    score logged; the scaled ceiling (2 x 3,210 x 13 = 83.46 s) keeps the real verdict and the true latency."""
    results, windows, ceiling = clocked_run(tmp_path, monkeypatch, tier, PLAIN, 45.0, shadow_store)
    assert windows == 13 and ceiling == 2.0 * 3210 * 13 > 45_000.0
    assert {r.verdict for r in results} == {"allow"} and all(r.latency_ms == 45_000.0 for r in results)
    assert all(r.per_window_scores == (0.1,) for r in results)  # the score is in IP-4, not an empty timeout row


def test_a_slow_shadow_scan_on_a_short_bundle_still_hits_the_30_s_floor(tmp_path, shadow_store, monkeypatch):
    results, windows, ceiling = clocked_run(tmp_path, monkeypatch, "shadow_ingress_only", BENIGN, 45.0, shadow_store)
    assert windows == 1 and ceiling == SHADOW_SAFETY_CEILING_MS
    assert [r.verdict for r in results] == ["timeout"] and results[0].per_window_scores == ()  # a real hang is still guarded


def test_the_same_45_s_scan_is_a_timeout_in_production_where_the_tm_r2_budget_applies(tmp_path, monkeypatch):
    results, windows, budget = clocked_run(tmp_path, monkeypatch, "production", PLAIN, 45.0)
    assert windows == 13 and budget == 3210.0 * 13 == 41_730.0
    assert [r.verdict for r in results] == ["timeout"]  # a late allow is a timeout under the budget; shadow never applies it


def test_document_screening_uses_the_same_scaled_ceiling(tmp_path, shadow_store):
    """Every `aegis_context` bundle goes through `_run_ingress_layer` -> `budget_for(layer, bundle)`, so the same rule."""
    stack = memory_stack(
        tmp_path, store=shadow_store, GATEWAY_MODE="shadow_ingress_only", L3_BUDGET_PER_WINDOW_MS=4000, TOTAL_BUDGET_MS=5000
    )

    async def ceilings(runtime):
        document = build_inspection_bundle(DOCUMENT, runtime.inspection_config)
        by_name = {layer.name: layer for layer in runtime.layers}
        return unique_window_count(document, "deberta"), runtime.budget_for(by_name["L3"], document)

    windows, ceiling = stack.run(ceilings)
    assert windows == 4 and ceiling == 2.0 * 4000 * 4 == 32_000.0 > SHADOW_SAFETY_CEILING_MS
