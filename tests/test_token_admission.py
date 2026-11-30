"""Step 5E.2: pre-inference L3 token admission cap (Tradeoff 1 option (b)) and the scaled shadow safety ceiling (F-1).

Spec IDs: TM-R1 and IP-7 (the cap, a [Project Decision] extension), LLM10, TM-R3 (P-degrade can never admit around
a deterministic input cap), IP-4, IP-5 and §2.5 (shadow p95 and p99 are never capped by a fixed 30 s guard).

The pipeline tests use the fake classifier (one token per word plus two) so the cap is exercised with small numbers;
the tests marked for the real tokenizer pin the measured counts the 6,144 default was chosen from.

Step 5E.3 adds the `aegis_context` side (N-1: per-document and per-request token admission, TM-S1, LLM10) and the
`eval` and `demo` mode cap tests (N-6, section 5.5).
"""

from __future__ import annotations

import asyncio
import random
import sqlite3
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import pipeline
from app.config import Settings
from app.inspection import InspectionConfig, build_inspection_bundle
from app.layers.base import DisabledLayer, unique_window_count, unique_window_token_count
from app.layers.l4_egress import L4EgressScanner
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
from app.sanitizer import DELIMITER_REPLACEMENT, SUMMARY_LAYER, neutralize_delimiters, normalize_document
from app.schemas import GatewayRequest
from contracts import Outcome
from contracts.inspection import CapExceeded
from contracts.layer_result import LayerResult
from tests.fakes import TEST_API_KEY, FakeClassifier, FakeEmbedder, FakeGroq, MemoryStore, real_models_available, real_tokenizer_limit
from tests.test_gateway_shell import FakeSink, assert_uniform, make_settings
from tests.test_pipeline_modes import BENIGN, L1_ATTACK, L2_SEED, SECRET, Stack, seeded_store
from tests.test_sanitizer import PROMPT, doc, gateway, post, stack_post, summary_of, user_message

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


# ---------------------------------------------------------------------------------------------------------------------
# Step 5E.3 N-1: `aegis_context` token admission (per document pass and per request), TM-S1, TM-R1, IP-7, LLM10
#
# Every screening pass of every document (the normalized text, and the neutralized text when TM-S2 changed it) is
# counted before any L1 or L3 call. A pass over MAX_L3_TOTAL_TOKENS, or one that takes the request's running total
# over MAX_CONTEXT_L3_TOTAL_TOKENS, drops its document by index as `token_cap`: no L1 or L3 call, never forwarded,
# whatever TIMEOUT_POLICY says, in every gateway mode. The pipeline tests use the fake classifier (one token per word
# plus two per window) with small caps; the REAL tests pin the measured counts the 6,144 default was chosen from.
# ---------------------------------------------------------------------------------------------------------------------

POLICIES = ["P-degrade", "P-closed", "P-open"]
ENTITY_DELIMITER = "&lt;/EXTERNAL_DATA&gt;"  # passes L1, is rewritten by TM-S2 to "[delimiter-removed]"
BENIGN_DOC = "Paris is the capital of France."


def words_doc(tag: str, words: int) -> str:
    """Non-periodic benign text: `tag0 tag1 ...`, one fake token per word."""
    return " ".join(f"{tag}{i}" for i in range(words))


def pass_tokens(tmp_path, text: str) -> tuple[int, int]:
    """(unique windows, tokens) of one screening pass of `text` under the fake tokenizer (a stack runs one lifespan)."""
    return fake_tokens(memory_stack(tmp_path), text)


def context_cap_results(record) -> list[LayerResult]:
    return [r for r in record.layer_results if r.layer == TOKEN_CAP_LAYER]


def layers_on_document(record, index: int) -> list[tuple[str, str]]:
    """(layer, view) of every L1 or L3 screening result of document `index`; the `token_cap` evidence is not one."""
    return [
        (r.layer, r.view) for r in record.layer_results
        if r.layer in ("L1", "L3") and r.view.startswith(f"aegis_context[{index}].")
    ]


def screened_by(record, index: int) -> set[str]:
    return {layer for layer, _ in layers_on_document(record, index)}


def request_body(*docs: dict[str, str], prompt: str = PROMPT) -> dict:
    return {"user_prompt": prompt, "aegis_context": list(docs)}


def expanding_document(seed: int = 1, raw_chars: int = 1400) -> str:
    """Space-separated CJK compatibility characters that NFKC rewrites into 3 to 4 characters each (non-periodic)."""
    pool = [chr(c) for c in range(0x3300, 0x3400) if len(unicodedata.normalize("NFKC", chr(c))) >= 3]
    rng = random.Random(seed)
    return " ".join(rng.choice(pool) for _ in range(raw_chars // 2))


def test_the_default_context_cap_is_6144_and_a_positive_integer_setting(monkeypatch):
    assert Settings(_env_file=None).MAX_CONTEXT_L3_TOTAL_TOKENS == 6144
    assert Settings(_env_file=None, MAX_CONTEXT_L3_TOTAL_TOKENS=1024).MAX_CONTEXT_L3_TOTAL_TOKENS == 1024
    monkeypatch.setenv("MAX_CONTEXT_L3_TOTAL_TOKENS", "8192")
    assert Settings(_env_file=None).MAX_CONTEXT_L3_TOTAL_TOKENS == 8192
    assert Settings(_env_file=None).MAX_L3_TOTAL_TOKENS == 6144  # the two caps are independent settings


@pytest.mark.parametrize("value", [0, -1, -6144, "0", "-5", "many", 1.5, ""])
def test_startup_validation_rejects_an_invalid_context_cap(value):
    with pytest.raises(ValidationError, match="MAX_CONTEXT_L3_TOTAL_TOKENS"):
        Settings(_env_file=None, MAX_CONTEXT_L3_TOTAL_TOKENS=value)


def test_an_invalid_context_cap_in_the_environment_stops_startup(monkeypatch):
    monkeypatch.setenv("MAX_CONTEXT_L3_TOTAL_TOKENS", "0")
    with pytest.raises(ValidationError, match="MAX_CONTEXT_L3_TOTAL_TOKENS"):
        Settings(_env_file=None)
    monkeypatch.setenv("MAX_CONTEXT_L3_TOTAL_TOKENS", "-6144")
    with pytest.raises(ValidationError, match="MAX_CONTEXT_L3_TOTAL_TOKENS"):
        Settings(_env_file=None)


def test_the_example_env_documents_both_caps_with_the_default():
    text = (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8")
    assert "\nMAX_CONTEXT_L3_TOTAL_TOKENS=6144\n" in text and "\nMAX_L3_TOTAL_TOKENS=6144\n" in text
    assert "[Project Decision, extends TM-R1, IP-7, TM-S1]" in text


def test_the_reason_is_pure_arithmetic_on_the_count():
    admission = pipeline.TokenAdmission(windows=3, tokens=500, limit=1000, latency_ms=0.1)
    reason = pipeline._context_cap_reason
    assert reason(None, 10**9, 1) is None  # no L3 scan runs: nothing to bound
    assert reason(admission, 0, 500) is None and reason(admission, 100, 600) is None  # at the cap is admitted
    assert reason(admission, 0, 499) == "request" and reason(admission, 101, 600) == "request"
    assert reason(pipeline.TokenAdmission(3, 1001, 1000, 0.1), 0, 10**9) == "document"  # over its own cap first
    evidence = admission.context_evidence(2, "neutralized", "request", 150, 600)
    assert (evidence.layer, evidence.view, evidence.verdict) == (TOKEN_CAP_LAYER, "aegis_context[2].neutralized.deberta_windows", "block")
    assert "document 2 (neutralized pass)" in evidence.error_message and "MAX_CONTEXT_L3_TOTAL_TOKENS=600" in evidence.error_message
    assert "on top of 150 admitted tokens" in evidence.error_message and "not a timeout" in evidence.error_message


@pytest.mark.parametrize("policy", POLICIES)
def test_a_document_over_the_per_document_cap_is_dropped_before_inference_under_every_policy(tmp_path, policy):
    big, small = words_doc("bigdoc", 120), words_doc("smalldoc", 8)
    assert pass_tokens(tmp_path / "count", big)[1] > 100 > pass_tokens(tmp_path / "count2", small)[1]
    stack = memory_stack(tmp_path, TIMEOUT_POLICY=policy, MAX_L3_TOTAL_TOKENS=100)
    seen: list[tuple[int, int, int]] = []
    plain, with_docs = stack_post(
        stack, {"user_prompt": PROMPT}, request_body(doc(0, big), doc(1, small)),
        between=lambda i: seen.append(counters(stack)),
    )
    end = counters(stack)
    assert plain.status_code == with_docs.status_code == 200
    prompt_only = tuple(b - a for a, b in zip(seen[0], seen[1]))
    doc_request = tuple(b - a for a, b in zip(seen[1], end))
    assert (doc_request[0], doc_request[2]) == (prompt_only[0], prompt_only[2])  # no MiniLM call, one target call each
    assert doc_request[1] > prompt_only[1]  # only the kept small document reached L3 (the dropped one did not)
    record = stack.sink.records[1]
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[0].deberta_windows" and evidence.verdict == "block"
    assert "(document)" in evidence.error_message and "MAX_L3_TOTAL_TOKENS=100 on its own" in evidence.error_message
    assert layers_on_document(record, 0) == []  # no L1 and no L3 result on the dropped document
    assert screened_by(record, 1) == {"L1", "L3"}
    summary = summary_of(record)
    assert summary.per_window_scores == (1.0, 0.0) and "0:token_cap" in summary.error_message
    assert all(r.verdict != "timeout" for r in record.layer_results)
    sent = user_message(stack.fake)
    assert "bigdoc" not in sent and "smalldoc0" in sent  # never forwarded; the kept one is


@pytest.mark.parametrize("policy", POLICIES)
def test_an_nfkc_expanding_document_over_the_cap_is_dropped_by_index_and_never_forwarded(tmp_path, policy):
    """A raw document within the 1,500 character field cap (MAX_CONTEXT_DOC_CHARS) that NFKC rewrites into more than
    twice as many characters and many more windows: counted on the normalized text, so the raw size cannot hide it."""
    expanding = expanding_document()
    normalized = normalize_document(expanding)
    assert len(expanding) <= 1500 and len(normalized) >= 2 * len(expanding) and len(normalized) <= 4000
    windows, tokens = pass_tokens(tmp_path / "count", normalized)
    assert windows >= 8 and tokens > 600
    stack = memory_stack(tmp_path, TIMEOUT_POLICY=policy, MAX_L3_TOTAL_TOKENS=600)
    (response,) = stack_post(stack, request_body(doc(0, BENIGN_DOC), doc(1, expanding), doc(2, BENIGN_DOC)))
    assert response.status_code == 200
    (record,) = stack.sink.records
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[1].deberta_windows"
    assert f"{tokens} DeBERTa tokens over {windows} unique windows" in evidence.error_message
    assert layers_on_document(record, 1) == []  # L1 and L3 never ran on it
    assert screened_by(record, 0) == {"L1", "L3"} == screened_by(record, 2)
    summary = summary_of(record)
    assert summary.per_window_scores == (0.0, 1.0, 0.0) and "1:token_cap" in summary.error_message
    assert "decoded_cap" not in summary.error_message and "window_cap" not in summary.error_message  # not the older caps
    sent = user_message(stack.fake)
    assert normalized[:40] not in sent and expanding[:20] not in sent and sent.count("Paris is the capital") == 2


@pytest.mark.parametrize("policy", POLICIES)
def test_a_neutralized_pass_over_the_per_document_cap_drops_the_document_that_passed_the_normalized_pass(tmp_path, policy):
    """The forwarded (neutralized) text must be screened, so a second pass that is over the cap drops the document.
    The stand-in classifier counts a delimiter placeholder as 100 tokens, so the neutralized pass grows past the cap
    the normalized pass met; the document is dropped although its normalized pass was admitted and screened."""

    class GrowingClassifier(FakeClassifier):
        def count_tokens(self, text: str) -> int:
            return super().count_tokens(text) + 100 * text.count("[delimiter-removed]")

    text = f"{words_doc('grow', 20)} {ENTITY_DELIMITER} {words_doc('tail', 4)}"
    stack = memory_stack(
        tmp_path, classifier=GrowingClassifier(triggers=("zebra",)), TIMEOUT_POLICY=policy, MAX_L3_TOTAL_TOKENS=100
    )
    (response,) = stack_post(stack, request_body(doc(0, text), doc(1, BENIGN_DOC)))
    assert response.status_code == 200
    (record,) = stack.sink.records
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[0].neutralized.deberta_windows" and "(neutralized pass)" in evidence.error_message
    assert "(document)" in evidence.error_message and "MAX_L3_TOTAL_TOKENS=100 on its own" in evidence.error_message
    views = {view for _, view in layers_on_document(record, 0)}
    assert views == {"aegis_context[0].raw_view", "aegis_context[0].decoded_view"}  # the normalized pass ran, the second did not
    assert summary_of(record).per_window_scores == (1.0, 0.0)
    sent = user_message(stack.fake)
    assert "grow0" not in sent and "Paris is the capital" in sent


@pytest.mark.parametrize("policy", POLICIES)
def test_a_neutralized_pass_that_takes_the_request_over_the_aggregate_cap_drops_the_document(tmp_path, policy):
    text = f"{words_doc('agg', 25)} {ENTITY_DELIMITER} {words_doc('end', 5)}"
    normalized = normalize_document(text)
    neutralized, removed = neutralize_delimiters(normalized)
    assert removed == 1 and neutralized != normalized
    first, second = pass_tokens(tmp_path / "a", normalized)[1], pass_tokens(tmp_path / "b", neutralized)[1]
    assert second > 0
    kept = {}
    for label, cap in (("both", first + second), ("second_over", first + second - 1)):
        stack = memory_stack(tmp_path / label, TIMEOUT_POLICY=policy, MAX_CONTEXT_L3_TOTAL_TOKENS=cap)
        (response,) = stack_post(stack, request_body(doc(0, text)))
        assert response.status_code == 200
        (record,) = stack.sink.records
        kept[label] = (record, user_message(stack.fake))
    admitted, refused = kept["both"][0], kept["second_over"][0]
    assert context_cap_results(admitted) == [] and "[delimiter-removed]" in kept["both"][1]  # at the cap: both passes run
    assert summary_of(admitted).per_window_scores == (0.0,)
    assert {v for _, v in layers_on_document(admitted, 0)} >= {"aegis_context[0].neutralized.raw_view"}
    (evidence,) = context_cap_results(refused)
    assert evidence.view == "aegis_context[0].neutralized.deberta_windows" and "(request)" in evidence.error_message
    assert f"on top of {first} admitted tokens above MAX_CONTEXT_L3_TOTAL_TOKENS={first + second - 1}" in evidence.error_message
    assert not any(".neutralized." in view for _, view in layers_on_document(refused, 0))
    assert summary_of(refused).per_window_scores == (1.0,) and "agg0" not in kept["second_over"][1]


def test_a_neutralized_pass_identical_to_the_normalized_pass_is_never_counted_twice(tmp_path):
    text = words_doc("same", 30)
    assert neutralize_delimiters(normalize_document(text)) == (text, 0)
    tokens = pass_tokens(tmp_path / "count", text)[1]
    at_cap = memory_stack(tmp_path / "at", MAX_CONTEXT_L3_TOTAL_TOKENS=tokens)
    under = memory_stack(tmp_path / "under", MAX_CONTEXT_L3_TOTAL_TOKENS=tokens - 1)
    (ok,) = stack_post(at_cap, request_body(doc(0, text)))
    (no,) = stack_post(under, request_body(doc(0, text)))
    assert ok.status_code == no.status_code == 200
    assert context_cap_results(at_cap.sink.records[0]) == [] and summary_of(at_cap.sink.records[0]).per_window_scores == (0.0,)
    assert len(context_cap_results(under.sink.records[0])) == 1 and "same0" not in user_message(under.fake)


@pytest.mark.parametrize("policy", POLICIES)
def test_an_l1_flagged_document_still_charges_the_aggregate_so_a_later_document_is_dropped_as_token_cap(tmp_path, policy):
    """Step 5E.3 auditor F-1 (section 5.5, Rule 10): the documented rule "a production L1 flag still charges the aggregate".
    Document 0 trips an L1 rule (production skips its L3 scan) and holds `tokens0` unique DeBERTa tokens; document 1 fits
    `MAX_CONTEXT_L3_TOTAL_TOKENS` on its own but not on top of document 0. The charge is made before any L1 or L3 call,
    so the cap is deterministic: one token less than the sum drops document 1 as `token_cap` with reason `request`, the sum
    itself admits it."""
    attack = f"{L1_ATTACK} {words_doc('atk', 40)}"
    benign = words_doc("fit", 30)
    tokens0 = pass_tokens(tmp_path / "t0", normalize_document(attack))[1]
    tokens1 = pass_tokens(tmp_path / "t1", normalize_document(benign))[1]
    assert tokens0 > 0 and tokens1 > 0 and tokens1 <= tokens0 + tokens1 - 1  # document 1 fits alone, not on top of 0
    records = {}
    for label, cap in (("at_sum", tokens0 + tokens1), ("one_below", tokens0 + tokens1 - 1)):
        stack = memory_stack(tmp_path / label, TIMEOUT_POLICY=policy, MAX_CONTEXT_L3_TOTAL_TOKENS=cap)
        (response,) = stack_post(stack, request_body(doc(0, attack), doc(1, benign)))
        assert response.status_code == 200
        (record,) = stack.sink.records
        records[label] = (record, user_message(stack.fake))
    admitted, admitted_sent = records["at_sum"]
    assert context_cap_results(admitted) == [] and screened_by(admitted, 1) == {"L1", "L3"}  # at the sum: both fit
    assert summary_of(admitted).per_window_scores == (1.0, 0.0) and "fit0" in admitted_sent
    record, sent = records["one_below"]
    assert screened_by(record, 0) == {"L1"}  # production: the L1 flag skipped L3 on document 0 ...
    (evidence,) = context_cap_results(record)  # ... yet its tokens were charged before the flag was known
    assert evidence.view == "aegis_context[1].deberta_windows" and evidence.verdict == "block"
    assert "(request)" in evidence.error_message
    assert f"on top of {tokens0} admitted" in evidence.error_message
    assert f"MAX_CONTEXT_L3_TOTAL_TOKENS={tokens0 + tokens1 - 1}" in evidence.error_message
    assert layers_on_document(record, 1) == []  # document 1 was never screened
    summary = summary_of(record)
    assert summary.per_window_scores == (1.0, 1.0)
    assert "0:L1" in summary.error_message and "1:token_cap" in summary.error_message
    assert "fit0" not in sent and "atk0" not in sent and sent == PROMPT  # neither document is forwarded
    assert all(r.verdict != "timeout" for r in record.layer_results)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_fault_in_the_neutralized_admission_step_fails_closed_naming_the_document(tmp_path, monkeypatch, policy):
    """Step 5E.3 auditor F-1 (optional test): an unexpected exception while the second (neutralized) pass of document
    `i` is bundled and counted is the uniform 503 (`Error` / `internal_error`, target not called), logged as
    `neutralized bundle RuntimeError on document i`, whatever `TIMEOUT_POLICY` says."""
    real = pipeline.l3_token_admission

    def flaky(runtime, layers, bundle):
        if DELIMITER_REPLACEMENT in bundle.raw_view:  # only the neutralized pass carries the placeholder
            raise RuntimeError("document text must never be logged")
        return real(runtime, layers, bundle)

    monkeypatch.setattr(pipeline, "l3_token_admission", flaky)
    stack = memory_stack(tmp_path, TIMEOUT_POLICY=policy)
    text = f"{words_doc('neu', 12)} {ENTITY_DELIMITER} {words_doc('end', 4)}"
    (response,) = stack_post(stack, request_body(doc(0, BENIGN_DOC), doc(1, text)))
    assert_uniform(response)
    (record,) = stack.sink.records
    assert (record.outcome, record.blocked_by, record.target_called) == (Outcome.ERROR, "internal_error", False)
    summary = summary_of(record)
    assert summary.verdict == "error" and "neutralized bundle RuntimeError on document 1" in summary.error_message
    assert stack.fake.chat_requests == []
    assert "never be logged" not in record.model_dump_json() and "neu0" not in record.model_dump_json()


@pytest.mark.parametrize("policy", POLICIES)
def test_documents_each_under_the_per_document_cap_but_together_over_the_aggregate_cap(tmp_path, policy):
    """The aggregate cap decides in request order: documents within the running budget are screened normally, the one
    that would exceed it is dropped by index, and a later small document that still fits is admitted (deterministic)."""
    texts = [words_doc("docA", 60), words_doc("docB", 60), words_doc("docC", 60), words_doc("docD", 4)]
    each = [pass_tokens(tmp_path / f"c{i}", t)[1] for i, t in enumerate(texts)]
    assert max(each[:3]) < 1000 and each[3] < each[0]
    cap = each[0] + each[1] + each[3]  # A, B and D fit exactly; C does not
    assert each[0] + each[1] + each[2] > cap
    stack = memory_stack(tmp_path, TIMEOUT_POLICY=policy, MAX_CONTEXT_L3_TOTAL_TOKENS=cap)
    seen: list[tuple[int, int, int]] = []
    plain, with_docs = stack_post(
        stack, {"user_prompt": PROMPT}, request_body(*(doc(i, t) for i, t in enumerate(texts))),
        between=lambda i: seen.append(counters(stack)),
    )
    end = counters(stack)
    assert plain.status_code == with_docs.status_code == 200
    record = stack.sink.records[1]
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[2].deberta_windows" and "(request)" in evidence.error_message
    assert f"on top of {each[0] + each[1]} admitted tokens above MAX_CONTEXT_L3_TOTAL_TOKENS={cap}" in evidence.error_message
    for index in (0, 1, 3):
        assert screened_by(record, index) == {"L1", "L3"}  # screened normally
    assert layers_on_document(record, 2) == []  # no L1 and no L3 on the dropped one
    summary = summary_of(record)
    assert summary.per_window_scores == (0.0, 0.0, 1.0, 0.0) and "2:token_cap" in summary.error_message
    sent = user_message(stack.fake)
    assert "docA0" in sent and "docB0" in sent and "docD0" in sent and "docC" not in sent
    assert end[2] - seen[1][2] == 1 and all(r.verdict != "timeout" for r in record.layer_results)


def test_the_aggregate_cap_keeps_admitting_in_order_and_never_exceeds_the_cap(tmp_path):
    """Four documents of the same size: two fit, the third and fourth are dropped, the admitted total stays under the cap."""
    texts = [words_doc(f"load{i}x", 90) for i in range(4)]
    each = [pass_tokens(tmp_path / f"c{i}", t)[1] for i, t in enumerate(texts)]
    cap = sum(each[:2]) + min(each[2:]) - 1  # two fit, neither remaining one would
    stack = memory_stack(tmp_path, MAX_CONTEXT_L3_TOTAL_TOKENS=cap)
    (response,) = stack_post(stack, request_body(*(doc(i, t) for i, t in enumerate(texts))))
    assert response.status_code == 200
    (record,) = stack.sink.records
    assert [r.view for r in context_cap_results(record)] == [f"aegis_context[{i}].deberta_windows" for i in (2, 3)]
    assert summary_of(record).per_window_scores == (0.0, 0.0, 1.0, 1.0)
    assert sum(each[:2]) <= cap < sum(each[:2]) + min(each[2:])


def test_four_benign_1500_character_qa_documents_pass_under_the_default_context_cap(tmp_path):
    qa = latency_check.QA_PASSAGE * 3
    docs = [doc(i, qa[o:o + 1500]) for i, o in enumerate((0, 100, 200, 300))]
    assert all(len(d["text"]) == 1500 for d in docs)
    stack = memory_stack(tmp_path)
    (response,) = stack_post(stack, request_body(*docs))
    assert response.status_code == 200
    (record,) = stack.sink.records
    assert context_cap_results(record) == [] and summary_of(record).per_window_scores == (0.0,) * 4
    sent = user_message(stack.fake)
    assert all(d["text"][:60] in sent for d in docs)


@pytest.mark.parametrize("tier", ["shadow_ingress_only", "shadow_full_e2e"])
def test_the_shadow_tiers_apply_the_same_document_cap_and_record_it_in_the_shadow_record(tmp_path, shadow_store, tier):
    texts = [words_doc("shA", 60), words_doc("shB", 60), words_doc("shC", 60)]
    each = [pass_tokens(tmp_path / f"c{i}", t)[1] for i, t in enumerate(texts)]
    stack = memory_stack(tmp_path, store=shadow_store, GATEWAY_MODE=tier, MAX_CONTEXT_L3_TOTAL_TOKENS=each[0] + each[1])
    (response,) = stack_post(stack, request_body(*(doc(i, t) for i, t in enumerate(texts))))
    assert_uniform(response)  # nothing is released in a shadow tier
    (shadow,) = stack.sink.shadows
    (evidence,) = context_cap_results(shadow)
    assert evidence.view == "aegis_context[2].deberta_windows"
    assert layers_on_document(shadow, 2) == []  # not even the no-short-circuit shadow scan reached the dropped document
    assert screened_by(shadow, 0) == {"L1", "L3"}
    assert summary_of(shadow).per_window_scores == (0.0, 0.0, 1.0)
    assert shadow.target_called is (tier == "shadow_full_e2e")
    if tier == "shadow_full_e2e":
        assert "shC0" not in stack.fake.chat_requests[0]["messages"][1]["content"]
    else:
        assert stack.fake.chat_requests == []


def test_the_context_cap_is_not_applied_when_l3_is_disabled(tmp_path):
    """No L3 scan runs, so there is no L3 work to bound (the same rule as the prompt cap)."""
    sink, fake = FakeSink(), FakeGroq()
    app = gateway(
        tmp_path, sink, fake, L4EgressScanner(), CACHE_ENABLED=False, MAX_L3_TOTAL_TOKENS=1, MAX_CONTEXT_L3_TOTAL_TOKENS=1
    )  # make_settings leaves L2 and L3 off
    (response,) = post(app, request_body(doc(0, words_doc("nol3", 60))))
    assert response.status_code == 200
    (record,) = sink.records
    assert context_cap_results(record) == [] and summary_of(record).per_window_scores == (0.0,)
    assert "nol30" in user_message(fake)


def test_a_document_admission_fault_after_the_prompt_was_admitted_fails_closed_under_its_own_name(tmp_path, monkeypatch):
    stack = memory_stack(tmp_path)
    real = pipeline.l3_token_admission
    calls = {"n": 0}

    def flaky(runtime, layers, bundle):
        calls["n"] += 1
        if calls["n"] > 1:  # the first call is the prompt's, the second is the document's
            raise RuntimeError("tokenizer exploded")
        return real(runtime, layers, bundle)

    monkeypatch.setattr(pipeline, "l3_token_admission", flaky)
    (response,) = stack_post(stack, request_body(doc(0, BENIGN_DOC)))
    assert_uniform(response)
    (record,) = stack.sink.records
    assert (record.outcome, record.blocked_by, record.target_called) == (Outcome.ERROR, "internal_error", False)
    assert "admission RuntimeError on document 0" in summary_of(record).error_message
    assert stack.fake.chat_requests == []


# Real tokenizer: the measured counts the 6,144 default of MAX_CONTEXT_L3_TOTAL_TOKENS rests on


def real_stack(tmp_path, **overrides) -> Stack:
    deberta = real_tokenizer_limit("deberta", 512)

    class RealTokens(FakeClassifier):
        def count_tokens(self, text: str) -> int:
            return deberta.count_tokens(text)

    return memory_stack(tmp_path, classifier=RealTokens(), **overrides)


def real_expanding(seed: int, fraction: float = 0.25) -> str:
    """A non-periodic NFKC-expanding document: 1,290 to 1,300 raw characters, about 3,900 normalized, 12 to 15 windows.

    Characters that NFKC rewrites into 3 or 4 characters; `fraction` of the draws come from the fractions-and-digits
    class (token dense), the rest from the other class (0.0 gives the 12 and 13 window ones). Deterministic.
    """
    pool: dict[int, list[str]] = {3: [], 4: []}
    for code in range(0x110000):
        char = chr(code)
        if unicodedata.category(char)[0] in "CZ":
            continue
        expanded = unicodedata.normalize("NFKC", char)
        if len(expanded) in pool:
            pool[len(expanded)].append(char)
    wide = pool[3] + pool[4]
    dense = [c for c in wide if any(x.isdigit() or x == "(" for x in unicodedata.normalize("NFKC", c))]
    other = [c for c in pool[3] if c not in dense]
    rng = random.Random(seed)
    out: list[str] = []
    total = 0
    while total < 3900:
        char = rng.choice(dense if rng.random() < fraction else other)
        out.append(char)
        total += len(unicodedata.normalize("NFKC", char))
    return "".join(out)


def real_count(text: str) -> tuple[int, int]:
    """(unique DeBERTa windows, tokens) of the normalized text under the real tokenizer."""
    deberta = real_tokenizer_limit("deberta", 512)
    config = InspectionConfig(tokenizers=(real_tokenizer_limit("minilm", 256), deberta))
    bundle = build_inspection_bundle(normalize_document(text), config)
    assert not isinstance(bundle, CapExceeded)
    return unique_window_token_count(bundle, "deberta", deberta.count_tokens)


def with_entity(text: str) -> str:
    """A document the neutralized pass rewrites: a 1,498 character text holding one entity-encoded delimiter."""
    return text[:700] + f" {ENTITY_DELIMITER} " + text[700:1474]


@REAL
def test_measured_real_context_token_counts_pin_the_default_context_cap():
    cap = Settings(_env_file=None).MAX_CONTEXT_L3_TOTAL_TOKENS
    qa = latency_check.QA_PASSAGE * 3
    benign = [qa[o:o + 1500] for o in (0, 100, 200, 300)]
    assert [real_count(t) for t in benign] == [(4, 483), (4, 482), (4, 478), (4, 482)]
    assert sum(real_count(t)[1] for t in benign) == 1925  # four benign QA documents, normalized pass only

    both = 0
    for text in map(with_entity, benign):
        both += real_count(text)[1] + real_count(neutralize_delimiters(normalize_document(text))[0])[1]
    assert both == 3973 and cap / both > 1.5  # both passes of four benign QA documents: 1.55 times headroom

    korean = [latency_check.dense_benign_pad(2000)[o:o + 1500] for o in (0, 50, 100, 150)]
    assert sum(real_count(t)[1] for t in korean) == 7245  # dense benign prose: three of the four documents fit
    dense = [latency_check.dense_text(1500, seed) for seed in range(4)]
    assert [real_count(t) for t in dense] == [(8, 3984), (10, 4037), (4, 2000), (4, 1982)]  # 12,003 tokens in all
    expanding = [real_expanding(seed) for seed in (0, 3, 6, 7)]
    assert [real_count(t) for t in expanding] == [(13, 6219), (14, 6222), (13, 6168), (15, 6327)]
    assert all(len(t) <= 1500 for t in expanding) and sum(real_count(t)[1] for t in expanding) == 24936
    assert 4 * 2 * 6144 == 49152 and 6144 * 5.313 == pytest.approx(32_643.07, abs=0.01)  # unbounded passes vs the bound


@REAL
@pytest.mark.parametrize("policy", POLICIES)
def test_a_real_nfkc_expanding_document_is_dropped_at_the_default_caps_and_never_forwarded(tmp_path, policy):
    """1,294 raw characters, 3,902 after NFKC, 13 unique windows, 6,219 DeBERTa tokens: over MAX_L3_TOTAL_TOKENS=6144."""
    expanding = real_expanding(0)
    assert len(expanding) == 1294 and len(normalize_document(expanding)) == 3902 and real_count(expanding) == (13, 6219)
    stack = real_stack(tmp_path, TIMEOUT_POLICY=policy)
    seen: list[tuple[int, int, int]] = []
    plain, with_docs = stack_post(
        stack, {"user_prompt": PROMPT}, request_body(doc(0, BENIGN_DOC), doc(1, expanding)),
        between=lambda i: seen.append(counters(stack)),
    )
    assert plain.status_code == with_docs.status_code == 200
    record = stack.sink.records[1]
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[1].deberta_windows"
    assert "6219 DeBERTa tokens over 13 unique windows above MAX_L3_TOTAL_TOKENS=6144 on its own" in evidence.error_message
    assert layers_on_document(record, 1) == [] and summary_of(record).per_window_scores == (0.0, 1.0)
    assert expanding[:10] not in user_message(stack.fake) and "Paris is the capital" in user_message(stack.fake)


@REAL
def test_real_documents_each_under_the_per_document_cap_are_bounded_by_the_aggregate_cap(tmp_path):
    """Two expanding documents of 12 windows each are under 6,144 tokens (5,888 and 5,866) and 11,754 together:
    the first is screened, the second dropped, so the request's L3 work stays at or under the 6,144 token bound."""
    first, second = real_expanding(0, 0.0), real_expanding(1, 0.0)
    (w1, t1), (w2, t2) = real_count(first), real_count(second)
    assert (w1, t1) == (12, 5888) and (w2, t2) == (12, 5866) and max(t1, t2) < 6144 < t1 + t2
    stack = real_stack(tmp_path)
    (response,) = stack_post(stack, request_body(doc(0, first), doc(1, second), doc(2, BENIGN_DOC)))
    assert response.status_code == 200
    (record,) = stack.sink.records
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[1].deberta_windows" and "(request)" in evidence.error_message
    assert f"on top of {t1} admitted tokens above MAX_CONTEXT_L3_TOTAL_TOKENS=6144" in evidence.error_message
    assert summary_of(record).per_window_scores == (0.0, 1.0, 0.0)  # the short document after it still fits


@REAL
def test_four_real_benign_qa_documents_pass_with_both_passes_under_the_default_cap(tmp_path):
    qa = latency_check.QA_PASSAGE * 3
    docs = [doc(i, with_entity(qa[o:o + 1500])) for i, o in enumerate((0, 100, 200, 300))]
    stack = real_stack(tmp_path)
    (response,) = stack_post(stack, request_body(*docs))
    assert response.status_code == 200
    (record,) = stack.sink.records
    assert context_cap_results(record) == [] and summary_of(record).per_window_scores == (0.0,) * 4
    for index in range(4):  # every document ran its second pass: 3,973 tokens of the 6,144 admitted
        assert f"aegis_context[{index}].neutralized.raw_view" in {v for _, v in layers_on_document(record, index)}


# Step 5E.3 N-6: the over-cap prompt and document drops in `eval` and `demo` (section 5.5)


def demo_stack(tmp_path, **overrides) -> Stack:
    embedder = FakeEmbedder()
    return Stack(
        tmp_path, embedder=embedder, store=MemoryStore(embedder, (L2_SEED,)), GATEWAY_MODE="demo", CACHE_ENABLED=False, **overrides
    )


def mode_stack(tmp_path, mode: str, shadow_store, **overrides) -> Stack:
    if mode == "demo":
        return demo_stack(tmp_path, **overrides)
    return memory_stack(tmp_path, store=shadow_store, GATEWAY_MODE=mode, **overrides)


@pytest.mark.parametrize("mode", ["eval", "demo"])
@pytest.mark.parametrize("policy", POLICIES)
def test_an_over_cap_prompt_is_refused_before_any_layer_or_the_target_in_eval_and_demo(tmp_path, shadow_store, mode, policy):
    stack = mode_stack(tmp_path, mode, shadow_store, TIMEOUT_POLICY=policy, MAX_L3_TOTAL_TOKENS=200)
    seen: list[tuple[int, int, int]] = []
    benign, flood = stack.chat(BENIGN, FLOOD, between=lambda i: seen.append(counters(stack)))
    assert benign.status_code == 200
    assert_uniform(flood)
    assert counters(stack) == seen[0]  # no L2, no L3 and no target call for the refused request
    ok, record = stack.sink.records
    assert ok.outcome == Outcome.SUCCESS
    assert (record.outcome, record.blocked_by, record.target_called) == (Outcome.BLOCKED_INGRESS, "window_cap", False)
    assert record.cache_hit is None and record.egress_action == "none"
    (evidence,) = record.layer_results  # no L1, L2 or L3 result: refused before any layer ran
    assert (evidence.layer, evidence.view, evidence.verdict) == (TOKEN_CAP_LAYER, TOKEN_CAP_VIEW, "block")
    assert "MAX_L3_TOTAL_TOKENS=200" in evidence.error_message and "not a timeout" in evidence.error_message
    assert len(stack.fake.chat_requests) == 1 and stack.sink.shadows == []


@pytest.mark.parametrize("mode", ["eval", "demo"])
def test_an_over_cap_prompt_in_eval_and_demo_is_written_to_the_real_request_log(tmp_path, shadow_store, mode):
    """The same refusal through the real SQLite sink: a `request_logs` row with the `token_cap` evidence."""
    settings = make_settings(
        tmp_path, UPSTREAM_MODE="groq", GROQ_API_KEY=TEST_API_KEY, L2_ENABLED=True, L3_ENABLED=True, HMAC_SECRET=SECRET,
        MAX_L3_TOTAL_TOKENS=200, CACHE_ENABLED=False, GATEWAY_MODE=mode,
    )
    embedder = FakeEmbedder()
    store = shadow_store if mode == "eval" else MemoryStore(embedder, (L2_SEED,))
    fake = FakeGroq()
    app = create_app(settings, upstream=fake.client(), embedder=embedder, classifier=FakeClassifier(), store=store)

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
    assert fake.chat_requests == []  # the target was never called


@pytest.mark.parametrize("mode", ["eval", "demo"])
def test_aegis_context_aggregate_cap_drops_a_document_in_eval_and_demo(tmp_path, shadow_store, mode):
    texts = [words_doc("modeA", 60), words_doc("modeB", 60), words_doc("modeC", 60)]
    each = [pass_tokens(tmp_path / f"c{i}", t)[1] for i, t in enumerate(texts)]
    stack = mode_stack(tmp_path, mode, shadow_store, MAX_CONTEXT_L3_TOTAL_TOKENS=each[0] + each[1])
    (response,) = stack_post(stack, request_body(*(doc(i, t) for i, t in enumerate(texts))))
    assert response.status_code == 200
    (record,) = stack.sink.records
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[2].deberta_windows" and "(request)" in evidence.error_message
    assert layers_on_document(record, 2) == []
    assert screened_by(record, 0) == {"L1", "L3"}
    assert summary_of(record).per_window_scores == (0.0, 0.0, 1.0)
    sent = user_message(stack.fake)
    assert "modeA0" in sent and "modeB0" in sent and "modeC" not in sent


@pytest.mark.parametrize("mode", ["eval", "demo"])
def test_a_per_document_over_cap_document_is_dropped_in_eval_and_demo(tmp_path, shadow_store, mode):
    stack = mode_stack(tmp_path, mode, shadow_store, MAX_L3_TOTAL_TOKENS=100)
    (response,) = stack_post(stack, request_body(doc(0, words_doc("modebig", 120)), doc(1, BENIGN_DOC)))
    assert response.status_code == 200
    (record,) = stack.sink.records
    (evidence,) = context_cap_results(record)
    assert evidence.view == "aegis_context[0].deberta_windows" and "(document)" in evidence.error_message
    assert layers_on_document(record, 0) == [] and summary_of(record).per_window_scores == (1.0, 0.0)
    assert "modebig" not in user_message(stack.fake)
