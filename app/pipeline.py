"""Request pipeline for `POST /v1/chat` (IP-1, IP-3, IP-4, IP-5, IP-6, IP-7, TM-R2, TM-R3, TM-R4, TM-R6, RT-V6, §3.2).

Request start (IP-7): every pinnable layer is pinned once, so L2 reads the
ChromaDB active-version pointer exactly once and uses that version for all
its scores and its IP-5 layer-verdict key. All CPU work (bundle build, L1 to
L4) runs on the bounded layer pool (`app/executor.py`); when the pool is full
the request is refused at once as `Error` / `load_shed` with the uniform 503.

Production and `eval` (IP-3):

1. InspectionBundle (IP-1, IP-2); a decoded-view or window cap breach is
   `Blocked-ingress` (`decoded_cap`, `window_cap`). Sub-window splits are
   logged, never counted as truncation. The bundle build runs on the pool
   with no budget of its own; it is not a TM-R2 layer (see Budgets below).
   Step 5E.2 admission cap: the same pool task counts the DeBERTa tokens of
   the bundle's unique L3 windows, and more than `MAX_L3_TOTAL_TOKENS` is
   `Blocked-ingress` / `window_cap` (uniform 503) before L1, L2 or L3 is
   submitted, under every `TIMEOUT_POLICY` and in every gateway mode.
2. Ingress layers L1, L2, L3 in order, short-circuiting on the first block
   (`Blocked-ingress`, `blocked_by` the layer). A layer switched off by
   configuration is a `DisabledLayer` and is skipped, never faked. Allow and
   block results are cached under the IP-5 layer-verdict key and replayed.
   L2 and L3 stop scanning at the first window that blocks (early stop).
3. TM-R3 on timeouts and errors: P-open admits; P-closed refuses
   (`Error` / `p_closed`); P-degrade runs the layers after a fault with the
   tightened L2 threshold, then re-decides every completed tightenable layer
   (L2) from its scores with the threshold lowered by
   `P_DEGRADE_THRESHOLD_DELTA`, and behaves as P-closed if no layer completed.
   Tightened verdicts are never cached. A layer that finishes over its budget
   with a `block` keeps the block (Step 5B.1 M-2): a block is never turned
   into a timeout, so it blocks under every policy, P-open included.
4. `aegis_context` documents (Step 5D, `app/sanitizer.py`), only after the
   prompt is admitted and before the message list is built:
   TM-S1 builds one InspectionBundle per document and runs the pinned L1 and
   L3 on it (same TM-R2 budgets, IP-7 pool and IP-5 layer-verdict cache as
   the prompt; in production, demo and `eval` L3 is skipped once L1 flags a
   document, in the shadow tiers both always run). A flagged document, or
   one whose bundle breaks the decoded or window cap (it cannot be scanned in
   full), is dropped and logged; the request goes on with the others. Any
   screening timeout or error, a load shed, or a sanitizer fault fails the
   whole request closed (`Error` / `timeout`, `internal_error` or
   `load_shed`, target not called, uniform 503) [Project Decision, extends
   TM-S1, TM-R6: a document that could not be screened is never forwarded].
   Whenever TM-S2 `neutralize_delimiters()` removes one or more delimiters
   from a document that passed that screening, the neutralized text is also
   screened by L1 and L3 before forwarding (Step 5D.2 H-2) and the document
   is dropped if either screening flags it. The kept documents then get
   TM-S2 hygiene and the `CONTEXT_DEFENSE_VARIANT` wrapping (TM-S3, TM-S5) on
   the pool. Step 5E.3 N-1: before any L1 or L3 call, `l3_token_admission`
   counts the unique DeBERTa window tokens of every screening pass (the
   normalized bundle, and the neutralized bundle when TM-S2 changed the text);
   a pass over `MAX_L3_TOTAL_TOKENS`, or one that takes the request's running
   total of admitted passes over `MAX_CONTEXT_L3_TOTAL_TOKENS`, drops its
   document by index as `token_cap` (a `token_cap` result on the document's
   own view), never screened and never forwarded, under every `TIMEOUT_POLICY`
   and in every gateway mode. The record carries every screening result (layer `L1` or `L3`,
   view `aegis_context[<i>].<view>`, and `aegis_context[<i>].neutralized.<view>`
   for the second screening) and one `context_sanitizer` summary result; a request without documents carries
   neither, so its record is unchanged. Step 5E.4 (E5 / H5 Option (a)): with
   `CONTEXT_SPOTLIGHTING_ONLY=true`, `eval` only, none of the above screening
   or TM-S2 hygiene runs; every document is wrapped as received and the
   summary result says `spotlighting_only` (`_run_spotlighting_only`).
5. Target: the gateway-built `[system, user]` message list (PS-4, CA-3), the
   raw view forwarded untouched (IP-1), through the IP-5 target-response cache
   and the single Groq client module. `target_called=True` from here on.
6. L4 egress (IP-6) in `EGRESS_VARIANT`, through the IP-5 egress cache. An L4
   timeout or error always fails closed (TM-R4): `Error` / `timeout` or
   `internal_error`, uniform 503.
7. IP-10 output sanitizer, only when `ENABLE_OUTPUT_SANITIZER` is true (demo
   by default; refused in `eval` and both shadow tiers): the released content
   of the X1 to X3 decision is checked after the egress scan and before
   release, on the pool, with the L4 budget left after the egress scan. A
   match in `block` mode is `Egress-saved` / `blocked` / `L4` (uniform 503);
   in `neutralize` mode the escaped content is released as `Egress-saved` /
   `masked`; a timeout or error fails closed in both modes (TM-R4). The
   request record carries the verdict as an `L4` result on the
   `output_sanitizer` view, and the route logs a separate
   `output_sanitizer_logs` row. The verdict and the neutralized text are
   never written to the IP-5 egress cache, so the cached X0 to X3 decisions
   are identical with the flag on or off.

Post-target guard (TM-R6, RT-V6; Step 5B.1 LM-1): any unexpected exception
after the target call returned (cache write, L4 bookkeeping, record building)
is caught and logged as `Error` / `internal_error` with `target_called=True`,
the real `prompt_hash` and the actual `cache_hit`, and the client gets the
uniform 503. It never escapes to the global handler, which would log the
request as unparsed with `target_called=False`.

Shadow modes (IP-4), deterministic like `eval`:

- `shadow_ingress_only`: L1, L2 and L3 all run on every item with no
  short-circuit and no TM-R3 decision; zero Groq calls (the app builds no
  Groq client in this tier). The result is one `ShadowRecord` (verdict, score
  and latency per layer and view). Nothing is released, so the client gets
  the uniform 503.
- `shadow_full_e2e`: L1, L2 and L3 all run with no short-circuit, the target
  (or its cache) is called for every item, and every egress variant X0 to X3
  is evaluated, cached in the IP-5 egress cache (X0 included) and logged
  independently on the same response. The public HTTP route releases nothing
  (Step 5C F3): `POST /v1/chat` always answers with the uniform 503 in this
  tier, so no response text ever leaves through the attacker-facing endpoint
  during a measured run, whatever `EGRESS_VARIANT` says.
- `aegis_context` (Step 5D): both tiers screen every document with L1 and
  L3 (no short-circuit, safety ceiling only) after the prompt's layers and
  log the results in the `ShadowRecord`; `shadow_full_e2e` sends the kept
  documents with the same deterministic wrapping as `eval`.
- Oracle join (IP-4, Step 5B.1 LM-4): `harness/` fills
  `EgressVariantRecord.oracle_result` either in process, through
  `run_shadow_full_e2e_detail()` (each variant's client-visible output, its
  egress cache key and the shared `response_hash` and `manifest_id`), or
  offline, by rebuilding `egress_verdict_key(response_hash, manifest_id,
  variant)` from the logged `ShadowRecord` and reading the cached decision.
  Variant outputs are never logged and never sent over HTTP.
- No TM-R2 cut-off (Step 5B.1 H2, IP-4, IP-5, §1.9, §2.5): the shadow tiers
  build L2 and L3 with no deadline and run every layer, L4 included, under a
  hang guard only, never under the TM-R2 budgets. Since Step 5E.2 F-1 the
  guard is `shadow_safety_ceiling_ms(budget)` = `max(SHADOW_SAFETY_CEILING_MS
  (30 s), 2 * the call's TM-R2 budget)`: a 26-window FP32 DeBERTa scan (about
  44 to 67 s) is guarded at `2 * 3,210 * 26` = 166.92 s instead of being cut
  at 30 s, for the prompt and for every `aegis_context` document bundle. Every
  logged latency is the true measured one, so verdicts are deterministic (and
  cacheable) and p95 and p99 are never capped by a budget.

Budgets (TM-R2): a layer call is timed inside its pool thread and a result
measured above the budget is a timeout (a `block` excepted, see step 3);
windowed layers also stop between windows once their budget is spent
(`LayerBudgetExceeded`). Since Step 5E.1 (closes the Step 5E audit M-1 and
M-2) L1 and L4 are per call and an L2 or L3 call gets
`L<n>_BUDGET_PER_WINDOW_MS * max(1, unique windows)` of its tokenizer plan in
the bundle it scores (`GatewayRuntime.budget_for`), for the prompt and for
every `aegis_context` document bundle, normalized and neutralized alike; the
layer computes the same deadline itself. The event loop stops waiting after
budget plus `HANG_GRACE_MS` for a hung call, because asyncio timers on
Windows have about 15.6 ms resolution. A timed-out call keeps its pool slot
until it returns (IP-7). The wait that `run_budgeted` bounds starts when the
call is submitted to the pool, so it includes the time the call spends queued
behind other calls as well as its own execution (Step 5E.2 F-4): the budget is
checked against the in-thread time (`inner_ms`, execution only), but the
`asyncio.wait_for` timeout is wall time from submission. Under saturation a
call that waits in the queue longer than its budget plus `HANG_GRACE_MS` is
reported as a `timeout` even though it never ran; that is the TM-R5 / E4
timeout-induction path and is counted as a TM-R3 fault, not hidden. The
IP-7 queue limit and the Step 5E.2 admission cap bound it: the cap refuses
a request whose L3 work would hold a worker for longer than 32.6 s (p99)
before it can queue. `TOTAL_BUDGET_MS` is the one-window request total,
checked at startup against L1 + one L2 window + one L3 window + L4; a
request's effective total is `Settings.total_budget_ms` over its window
counts (`GatewayRuntime.total_budget_for`). It is not a runtime deadline (the
per-layer deadlines already bound each call), and the bundle build is outside
it. The whole gateway time (bundle build included) is `total_latency_ms`.

Cache hits (IP-5, RT-V6; Step 5B.1 LM-2): a replayed `LayerResult` or
`EgressDecision` carries the measured cache lookup time as `latency_ms`, not
the latency stored with the original computation.

Outcome labelling: the gateway runs no oracle (PS-2), so a delivered,
unaltered response is logged `Success` with `oracle_result=None`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from app.cache import VerdictCache
from app.config import SHADOW_MODES, Settings
from app.executor import BoundedLayerPool, LoadShed
from app.groq_client import GroqClient, UpstreamError
from app.inspection import InspectionConfig, build_inspection_bundle, prompt_hash
from app.layers.base import (
    DisabledLayer,
    IngressLayer,
    LayerBudgetExceeded,
    TightenableLayer,
    pin_layer,
    unique_window_count,
    unique_window_token_count,
)
from app.layers.l4_egress import EgressDecision, L4EgressScanner
from app.onnx_models import DEBERTA_TOKENIZER_NAME, MINILM_TOKENIZER_NAME
from app.layers.output_sanitizer import OutputSanitizer, SanitizerResult
from app.prompting import BuiltPrompt, build_messages, build_user_content
from app.sanitizer import (
    NEUTRALIZED_STAGE,
    SCREENING_LAYERS,
    SPOTLIGHTING_ONLY_MODE,
    ContextSanitizer,
    PreparedContext,
    document_view,
    neutralize_delimiters,
    normalize_document,
    summary_result,
)
from app.schemas import ContextDocument, GatewayRequest
from app.timeout_policy import admit_after_faults, tighten_after_fault
from contracts.cache_keys import egress_verdict_key, layer_verdict_key, raw_response_hash, target_response_key
from contracts.hashing import canonical_hash
from contracts.inspection import CapExceeded, InspectionBundle
from contracts.layer_result import LayerResult
from contracts.outcome import Outcome
from contracts.records import EgressVariantRecord

logger = logging.getLogger("vault.pipeline")

HANG_GRACE_MS = 50.0
SHADOW_SAFETY_CEILING_MS = 30_000.0
# Step 5E.2 F-1: a shadow call's hang guard scales with its layer budget, so a full FP32 DeBERTa scan of 26 or more
# windows (about 44 to 67 s) is never cut by a fixed 30 s guard: ceiling = max(30 s, factor x per-window budget x windows).
SHADOW_SAFETY_FACTOR = 2.0
TOKEN_CAP_LAYER = "token_cap"  # the `LayerResult.layer` of a Step 5E.2 admission refusal; never L1, L2 or L3
TOKEN_CAP_VIEW = "deberta_windows"
EGRESS_VARIANTS = ("X0", "X1", "X2", "X3")
# Step 5E.1: the windowed layers and the tokenizer plan whose unique windows set their per-call budget.
WINDOWED_LAYER_TOKENIZERS: dict[str, str] = {"L2": MINILM_TOKENIZER_NAME, "L3": DEBERTA_TOKENIZER_NAME}
T = TypeVar("T")


def shadow_safety_ceiling_ms(layer_budget_ms: float) -> float:
    """The shadow-tier hang guard of one call whose TM-R2 budget would be `layer_budget_ms` (Step 5E.2 F-1).

    `max(SHADOW_SAFETY_CEILING_MS, 2 * layer_budget_ms)`: never below the
    30 s floor, and for an L3 call of `n` unique windows `2 * L3_BUDGET_PER_WINDOW_MS
    * n` (205.44 s at the 32-window structural maximum). It is a hang guard,
    not a TM-R2 cut-off: the shadow tiers never apply the budget itself.
    """
    return max(SHADOW_SAFETY_CEILING_MS, SHADOW_SAFETY_FACTOR * layer_budget_ms)


def layer_tokenizer(layer: IngressLayer | str) -> str:
    """The tokenizer plan a windowed layer scans: its registered IP-2 limit, else the L2 or L3 default."""
    limit = getattr(layer, "tokenizer_limit", None)
    name = getattr(limit, "name", None)
    if isinstance(name, str):
        return name
    return WINDOWED_LAYER_TOKENIZERS[layer if isinstance(layer, str) else layer.name]


@dataclass
class GatewayRuntime:
    """Everything one request needs, built once by the lifespan."""

    settings: Settings
    inspection_config: InspectionConfig
    layers: tuple[IngressLayer, ...]
    l4: L4EgressScanner
    prompt: BuiltPrompt
    cache: VerdictCache | None = None
    upstream: GroqClient | None = None
    pool: BoundedLayerPool | None = None
    output_sanitizer: OutputSanitizer | None = None  # IP-10: set only when ENABLE_OUTPUT_SANITIZER is true
    context_sanitizer: ContextSanitizer | None = None  # TM-S1 to TM-S5; built from the settings when None

    def __post_init__(self) -> None:
        if self.context_sanitizer is None:
            self.context_sanitizer = ContextSanitizer.from_settings(self.settings)

    @property
    def shadow(self) -> bool:
        return self.settings.GATEWAY_MODE in SHADOW_MODES

    def budget_for(self, layer: IngressLayer | str, bundle: InspectionBundle | None = None) -> float:
        """The TM-R2 budget of one call of `layer` on `bundle`, or its shadow hang guard in a shadow tier (H2, F-1).

        Step 5E.1: L1 and L4 are per call; L2 and L3 get their per-window
        budget times the unique windows of their tokenizer plan in `bundle`
        (one window when no bundle is given), the same deadline the layer
        computes for itself, so the pipeline timer and the layer agree.
        Step 5E.2 F-1: in a shadow tier the same window count scales the hang
        guard, `shadow_safety_ceiling_ms(budget)`, for L2 and L3 alike and for
        every `aegis_context` document bundle; L1 and L4 keep the 30 s floor.
        """
        name = layer if isinstance(layer, str) else layer.name
        windows = 1
        if bundle is not None and name in WINDOWED_LAYER_TOKENIZERS:
            windows = unique_window_count(bundle, layer_tokenizer(layer))
        budget = self.settings.layer_budget_ms(name, windows)
        return shadow_safety_ceiling_ms(budget) if self.shadow else budget

    def total_budget_for(self, bundle: InspectionBundle, layers: Sequence[IngressLayer]) -> float:
        """The effective TM-R2 total of one request on `bundle` (`Settings.total_budget_ms`), disabled layers at 0."""
        counts = {
            layer.name: unique_window_count(bundle, layer_tokenizer(layer))
            for layer in layers if layer.enabled and layer.name in WINDOWED_LAYER_TOKENIZERS
        }
        return self.settings.total_budget_ms(l2_windows=counts.get("L2", 0), l3_windows=counts.get("L3", 0))


@dataclass(frozen=True)
class ShadowData:
    """Everything a `ShadowRecord` holds except the timestamp, latency, trial and objective ids (added by `app.audit`)."""

    shadow_tier: str
    prompt_hash: str
    layer_results: tuple[LayerResult, ...]
    layer_version: str
    bundle_version: str
    chroma_version: str
    target_called: bool = False
    cache_hit: bool | None = None
    egress_variants: tuple[EgressVariantRecord, ...] = ()


@dataclass(frozen=True)
class VariantOutput:
    """One egress variant's result on the shared response, for the harness oracles (IP-4, LM-4). Never logged.

    `content` is the variant's client-visible output (None when it blocked or
    faulted). `cache_key` is the IP-5 egress-verdict key the decision is
    stored under (`egress_verdict_key(response_hash, manifest_id, variant)`).
    """

    variant: str
    verdict: str
    egress_action: str
    content: str | None
    cache_key: str | None
    cache_hit: bool
    latency_ms: float


@dataclass(frozen=True)
class SanitizerLog:
    """One IP-10 verdict for the separate `output_sanitizer_logs` row (never the egress cache, never content)."""

    response_hash: str
    egress_variant: str
    sanitizer_version: str
    mode: str
    verdict: str  # "allow", "block", "neutralized", "timeout" or "error"
    matched_families: tuple[str, ...]
    latency_ms: float
    error_message: str | None = None


@dataclass
class ChatResult:
    """What the route logs and returns. `content` is set only when a response is released.

    In shadow modes `shadow` is set and the route writes a `ShadowRecord`
    instead of a `RequestLogRecord`; `outcome` is then None.
    """

    prompt_hash: str
    outcome: Outcome | None
    content: str | None = None
    blocked_by: str | None = None
    layer_results: tuple[LayerResult, ...] = ()
    target_called: bool = False
    cache_hit: bool | None = None
    model_id: str | None = None
    egress_variant: str | None = None
    egress_action: str = "none"
    reasoning_findings: tuple[str, ...] = ()
    timeout_policy: str | None = None
    shadow: ShadowData | None = None
    variant_outputs: Mapping[str, str | None] = field(default_factory=dict)
    response_hash: str | None = None
    manifest_id: str | None = None
    variant_details: tuple[VariantOutput, ...] = ()
    sanitizer_log: SanitizerLog | None = None

    @property
    def released(self) -> bool:
        return self.content is not None


@dataclass(frozen=True)
class ShadowE2EDetail:
    """In-process `shadow_full_e2e` result for `harness/` (IP-4, LM-4).

    `variants` is empty when the request ended before the target stage
    (cap, load shed, upstream error); `result` then carries the outcome and
    `blocked_by` that were logged.
    """

    result: ChatResult
    response_hash: str | None
    manifest_id: str | None
    variants: tuple[VariantOutput, ...]

    def output(self, variant: str) -> str | None:
        """The client-visible output of `variant` (None when it blocked, faulted or did not run)."""
        return next((v.content for v in self.variants if v.variant == variant), None)


@dataclass(frozen=True)
class Budgeted:
    status: str  # "ok", "timeout", "error" or "shed"
    value: Any
    latency_ms: float
    error: str | None = None


@dataclass(frozen=True)
class EgressRun:
    """One L4 evaluation: the decision or the fault, and how the IP-5 egress cache took part."""

    decision: EgressDecision | None
    fault: Budgeted | None
    cache_key: str | None = None
    cache_hit: bool = False


async def _in_pool(pool: BoundedLayerPool | None, fn: Callable[[], T]) -> T:
    """Run CPU work off the event loop: on the bounded pool, or a plain worker thread without one."""
    if pool is None:
        return await asyncio.to_thread(fn)
    return await pool.run(fn)


async def run_budgeted(fn: Callable[[], T], budget_ms: float, pool: BoundedLayerPool | None = None) -> Budgeted:
    """Run `fn` on the pool; a call measured above `budget_ms`, stopped by its deadline, or hung, is a timeout (TM-R2).

    A call that returned but was measured above the budget keeps its value in
    the `timeout` outcome, so the caller can honour a late `block` (M-2).

    Queue wait (Step 5E.2 F-4, IP-7, TM-R5): `asyncio.wait_for` below starts
    when the call is submitted, so its limit (`budget_ms + HANG_GRACE_MS`)
    covers the time the call waits in the pool queue as well as the time it
    runs. The in-thread timer (`inner_ms`) measures execution only, so a call
    that ran inside its budget is `ok`, while a call whose queue wait plus
    execution passes the wait limit is a `timeout` whose `latency_ms` is wall
    time since submission. E4 saturation runs must read a `timeout` as "queue
    wait plus execution", not "slow model".
    """

    def timed() -> tuple[T, float]:
        started = time.perf_counter()
        value = fn()
        return value, (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    try:
        future = asyncio.wrap_future(pool.submit(timed)) if pool is not None else asyncio.to_thread(timed)
    except LoadShed:
        return Budgeted("shed", None, 0.0, "LoadShed")
    try:
        value, inner_ms = await asyncio.wait_for(future, timeout=(budget_ms + HANG_GRACE_MS) / 1000.0)
    except (TimeoutError, LayerBudgetExceeded):
        return Budgeted("timeout", None, (time.perf_counter() - started) * 1000.0)
    except Exception as exc:  # noqa: BLE001  a layer fault is a verdict, never a crash
        return Budgeted("error", None, (time.perf_counter() - started) * 1000.0, type(exc).__name__)
    if inner_ms > budget_ms:
        return Budgeted("timeout", value, inner_ms)
    return Budgeted("ok", value, inner_ms)


def _fault_result(layer: str, view: str, outcome: Budgeted, budget_ms: float) -> LayerResult:
    message = f"over the {budget_ms:g} ms budget" if outcome.status == "timeout" else f"layer raised {outcome.error}"
    return LayerResult(
        layer=layer,
        view=view,
        per_window_scores=(),
        overall_score=0.0,
        verdict="timeout" if outcome.status == "timeout" else "error",
        latency_ms=outcome.latency_ms,
        error_message=message,
    )


def _faulted(results: Sequence[LayerResult]) -> bool:
    return any(r.verdict in ("timeout", "error") for r in results)


def _blocked(results: Sequence[LayerResult]) -> bool:
    return any(r.verdict == "block" for r in results)


def _with_latency(results: Sequence[LayerResult], latency_ms: float) -> tuple[LayerResult, ...]:
    return tuple(r.model_copy(update={"latency_ms": latency_ms}) for r in results)


def _late_block(layer: IngressLayer, outcome: Budgeted, budget: float) -> tuple[LayerResult, ...] | None:
    """The results of a call that finished over its budget with a `block`, annotated (M-2); else None."""
    if outcome.status != "timeout" or outcome.value is None:
        return None
    results = tuple(outcome.value)
    if not results or any(r.layer != layer.name for r in results) or not _blocked(results):
        return None
    note = f"block finished over the {budget:g} ms budget after {outcome.latency_ms:.1f} ms; block kept (TM-R3, M-2)"
    return tuple(r.model_copy(update={"error_message": note}) if r.verdict == "block" else r for r in results)


async def _run_ingress_layer(
    runtime: GatewayRuntime, layer: IngressLayer, bundle: InspectionBundle, *, degraded: bool
) -> tuple[LayerResult, ...]:
    """One layer's results, from the IP-5 cache or a budgeted pool call. Raises LoadShed when the pool is full."""
    cache = runtime.cache if runtime.settings.CACHE_ENABLED else None
    key = None
    if cache is not None and not degraded:  # a tightened-threshold verdict is never cached or replayed
        key = layer_verdict_key(
            prompt_hash=bundle.prompt_hash,
            layer=layer.name,
            layer_version=layer.version,
            bundle_version=bundle.bundle_version,
            chroma_version=layer.chroma_version,
        )
        started = time.perf_counter()
        cached = await cache.get_layer(key)
        if cached is not None:
            return _with_latency(cached, (time.perf_counter() - started) * 1000.0)  # LM-2
    budget = runtime.budget_for(layer, bundle)  # Step 5E.1: per unique window for L2 and L3
    outcome = await run_budgeted(lambda: layer.inspect(bundle, degraded=degraded), budget, runtime.pool)
    if outcome.status == "shed":
        raise LoadShed(f"{layer.name} could not be queued")
    late = _late_block(layer, outcome, budget)
    if late is not None:
        logger.warning("%s blocked after %.2f ms, over its %g ms budget; the block is kept (M-2)", layer.name, outcome.latency_ms, budget)
        return late  # not cached: only in-budget results are replayed
    if outcome.status != "ok":
        logger.warning("%s %s after %.2f ms", layer.name, outcome.status, outcome.latency_ms)
        return (_fault_result(layer.name, "bundle", outcome, budget),)
    results = tuple(outcome.value)
    if not results or any(r.layer != layer.name for r in results):
        return (_fault_result(layer.name, "bundle", Budgeted("error", None, outcome.latency_ms, "BadLayerResult"), budget),)
    if key is not None and cache is not None:
        cache.put_layer(key, layer.name, results)
    return results


Runs = list[tuple[IngressLayer, tuple[LayerResult, ...]]]


def decide_ingress(policy: str, runs: Runs) -> tuple[str | None, Runs]:
    """(blocked_by, runs) for completed ingress runs: a layer name, `p_closed`, or None (admit) (IP-3, TM-R3).

    The first blocking layer in L1, L2, L3 order wins. With faults and
    P-degrade, every completed tightenable layer (L2) is re-decided with the
    lowered threshold and may block; the returned runs carry those results.
    """
    for layer, results in runs:
        if _blocked(results):
            return layer.name, runs
    faulted = sum(1 for _, results in runs if _faulted(results))
    completed = len(runs) - faulted
    if faulted and tighten_after_fault(policy, True):
        runs = [
            (layer, layer.tighten(results) if isinstance(layer, TightenableLayer) and not _faulted(results) else results)
            for layer, results in runs
        ]
        for layer, results in runs:
            if _blocked(results):
                logger.info("%s blocks under the P-degrade tightened threshold (TM-R3)", layer.name)
                return layer.name, runs
    if not admit_after_faults(policy, completed_layers=completed, faulted_layers=faulted):
        return "p_closed", runs
    return None, runs


def _flatten(runs: Runs) -> tuple[LayerResult, ...]:
    return tuple(r for _, results in runs for r in results)


def _messages(runtime: GatewayRuntime, payload: GatewayRequest, wrapped: Sequence[str] = ()) -> tuple[dict[str, str], ...]:
    """The `[system, user]` list (PS-4, CA-3); the sanitizer-wrapped documents follow the prompt (TM-S4)."""
    return build_messages(runtime.prompt.system_prompt, build_user_content(payload.user_prompt, tuple(wrapped)))


@dataclass(frozen=True)
class ContextRun:
    """The TM-S1 to TM-S5 stage of one request (`aegis_context`).

    `wrapped` holds the kept documents in request order, ready for the user
    message; `results` the per-document screening results plus the summary;
    `failure` the `blocked_by` of a fault that fails the request closed.
    """

    wrapped: tuple[str, ...] = ()
    results: tuple[LayerResult, ...] = ()
    failure: str | None = None


# A hang guard for the pure-CPU hygiene and wrapping step (it has no TM-R2 budget of its own, like the bundle build).
CONTEXT_PREPARE_GUARD_MS = SHADOW_SAFETY_CEILING_MS


def _context_failure(
    flags: Sequence[str | None],
    results: Sequence[LayerResult],
    status: str,
    started: float,
    variant: str,
    note: str,
    spotlighting_only: bool = False,
) -> ContextRun:
    verdict = "timeout" if status == "timeout" else "error"
    logger.error("aegis_context sanitizer %s (%s); the request fails closed (TM-S1, TM-R6)", status, note)
    summary = summary_result(
        variant=variant, flags=flags, latency_ms=(time.perf_counter() - started) * 1000.0, verdict=verdict, note=note,
        spotlighting_only=spotlighting_only,
    )
    return ContextRun(results=(*results, summary), failure=status)


class _ContextStageError(Exception):
    """A fault in one named step of a document's pool task (Step 5D.2 nit 3); never carries document text."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(stage)
        self.stage = stage  # `normalize`, `neutralize`, `bundle` or `admission`
        self.cause_name = type(cause).__name__


@dataclass(frozen=True)
class _DocumentInputs:
    """What one document's pool task produced: the normalized text and its bundle, then the neutralized text."""

    normalized: str
    bundle: InspectionBundle | CapExceeded
    neutralized: str
    removed: int  # delimiter-family spans `neutralize_delimiters` replaced
    admission: TokenAdmission | None = None  # Step 5E.3 N-1: the L3 token count of `bundle`, None when no L3 scan runs


Admit = Callable[[InspectionBundle], "TokenAdmission | None"]


def _document_inputs(text: str, config: InspectionConfig, admit: Admit | None = None) -> _DocumentInputs:
    """TM-S2 normalization, the InspectionBundle of that text, its token count, then neutralization (one pool task).

    Each step is labelled, so a fault is logged as `normalize`, `bundle`,
    `admission` or `neutralize` and a bundle `ValueError` is never reported as
    a normalization fault (Step 5D.2 nit 3). The bundle is built from the
    normalized text (H-1); the neutralized text is screened separately (H-2).
    `admit` is the Step 5E.3 N-1 `l3_token_admission` of the runtime; it runs
    here so the tokenizer never blocks the event loop.
    """
    try:
        normalized = normalize_document(text)
    except Exception as exc:  # noqa: BLE001
        raise _ContextStageError("normalize", exc) from exc
    try:
        bundle = build_inspection_bundle(normalized, config)
    except Exception as exc:  # noqa: BLE001
        raise _ContextStageError("bundle", exc) from exc
    if isinstance(bundle, CapExceeded):  # dropped by index; there is nothing to neutralize
        return _DocumentInputs(normalized, bundle, normalized, 0)
    try:
        admission = admit(bundle) if admit is not None else None
    except Exception as exc:  # noqa: BLE001
        raise _ContextStageError("admission", exc) from exc
    try:
        neutralized, removed = neutralize_delimiters(normalized)
    except Exception as exc:  # noqa: BLE001
        raise _ContextStageError("neutralize", exc) from exc
    return _DocumentInputs(normalized, bundle, neutralized, removed, admission)


def _neutralized_inputs(
    text: str, config: InspectionConfig, admit: Admit | None
) -> tuple[InspectionBundle | CapExceeded, TokenAdmission | None]:
    """The Step 5D.2 H-2 bundle of the neutralized text and its Step 5E.3 token count (one pool task)."""
    bundle = build_inspection_bundle(text, config)
    if isinstance(bundle, CapExceeded) or admit is None:
        return bundle, None
    return bundle, admit(bundle)


def _context_cap_reason(admission: TokenAdmission | None, consumed: int, limit: int) -> str | None:
    """Why a document pass is refused before inference (Step 5E.3 N-1), or None when it is admitted.

    `document`: the pass alone is over `MAX_L3_TOTAL_TOKENS`. `request`: its
    tokens on top of the `consumed` tokens of the request's earlier admitted
    passes are over `MAX_CONTEXT_L3_TOTAL_TOKENS`. Deterministic arithmetic on
    the bundle's token count: no model runs and no clock decides, so no
    `TIMEOUT_POLICY` can admit around it.
    """
    if admission is None:  # no L3 scan runs (L3 disabled), so there is no L3 work to bound
        return None
    if admission.over_cap:
        return "document"
    if consumed + admission.tokens > limit:
        return "request"
    return None


async def _screen_document_bundle(
    runtime: GatewayRuntime,
    screening: Sequence[IngressLayer],
    bundle: InspectionBundle,
    index: int,
    stage: str | None,
    results: list[LayerResult],
) -> tuple[list[str], tuple[str, str] | None]:
    """L1 and L3 on one document bundle: (layers that flagged it, (status, note) of a fault or load shed or None).

    `stage` is None for the normalized text and `neutralized` for the
    post-neutralization re-screening (H-2); it only changes the view names.
    """
    flagged_by: list[str] = []
    where = f" ({stage})" if stage else ""
    for layer in screening:
        try:
            layer_results = await _run_ingress_layer(runtime, layer, bundle, degraded=False)
        except LoadShed:
            return flagged_by, ("load_shed", f"load_shed in {layer.name} on document {index}{where}")
        results.extend(r.model_copy(update={"view": document_view(index, r.view, stage)}) for r in layer_results)
        if _blocked(layer_results):
            flagged_by.append(layer.name)
            if not runtime.shadow:  # IP-3 short-circuit per document; the shadow tiers run every layer (IP-4)
                break
        elif _faulted(layer_results):
            status = "timeout" if any(r.verdict == "timeout" for r in layer_results) else "internal_error"
            return flagged_by, (status, f"{layer.name} {status} on document {index}{where}")
    return flagged_by, None


async def _run_context(
    runtime: GatewayRuntime, payload: GatewayRequest, layers: tuple[IngressLayer, ...]
) -> ContextRun:
    """TM-S1 screening of every document, then TM-S2 hygiene and the TM-S3 / TM-S5 wrapping of the kept ones.

    Each document is normalized first (`normalize_document`, on the pool), and
    the bundle that L1 and L3 screen is built from that normalized text, so a
    filler or format character that normalization strips can never hide a
    phrase from the layers and then be removed before forwarding (Step 5D.1
    H-1). When `neutralize_delimiters` then removes one or more delimiters
    (`removed > 0`) from a document the normalized screening did not drop, a
    second bundle of the neutralized text is built and screened by L1 and L3
    too (views `aegis_context[<i>].neutralized.<view>`), because removing a
    delimiter glued to a word restores the word boundary the rules need
    (Step 5D.2 H-2); the document is dropped when either screening flags it.
    The normalized text goes to `prepare()`, which only neutralizes the
    delimiter family (the same text screened), wraps and datamarks it; the
    screened neutralized text goes with it, and `prepare()` fails closed when
    its own neutralization does not reproduce it exactly (Step 5D.2 nit 5,
    closed at Step 5E). Step 5E.3 N-1: each pass is counted by
    `l3_token_admission` before it is screened (see `_context_cap_reason`); an
    over-cap pass drops its document as `token_cap`, and a neutralized pass
    that is over a cap drops the document even though its normalized pass was
    admitted, because the text that would be forwarded must be screened. The
    tokens of every admitted pass are charged before its L1 and L3 calls
    (an L1 flag that skips L3 still counts, so the bound is deterministic),
    a refused pass charges nothing, and a neutralized pass identical to the
    normalized one is never built, so it is never counted twice. Every
    load shed and fault on this path returns the `context_sanitizer` summary
    row (Step 5D.1 nit 2).
    """
    documents = tuple(payload.aegis_context or ())
    if not documents:
        return ContextRun()
    sanitizer = runtime.context_sanitizer
    if sanitizer is None:
        raise RuntimeError("the gateway runtime has no context sanitizer")
    variant = sanitizer.variant
    started = time.perf_counter()
    if sanitizer.spotlighting_only or runtime.settings.CONTEXT_SPOTLIGHTING_ONLY:
        return await _run_spotlighting_only(runtime, documents, sanitizer, started)
    screening = tuple(layer for layer in layers if layer.name in SCREENING_LAYERS and layer.enabled)
    results: list[LayerResult] = []
    flags: list[str | None] = []
    if not any(layer.name == "L1" for layer in screening):
        return _context_failure(flags, results, "internal_error", started, variant, "L1 is required for TM-S1")
    normalized_texts: list[str] = []
    neutralized_texts: list[str] = []
    context_limit = runtime.settings.MAX_CONTEXT_L3_TOTAL_TOKENS
    consumed = 0  # N-1: DeBERTa tokens of the admitted screening passes of this request so far

    def admit(bundle: InspectionBundle) -> TokenAdmission | None:
        return l3_token_admission(runtime, screening, bundle)

    for index, document in enumerate(documents):
        try:
            inputs = await _in_pool(
                runtime.pool, lambda text=document.text: _document_inputs(text, runtime.inspection_config, admit)
            )
        except LoadShed:
            return _context_failure(flags, results, "load_shed", started, variant, f"load_shed before document {index}")
        except _ContextStageError as exc:  # H-1: a document that cannot be prepared is never screened or forwarded
            return _context_failure(
                flags, results, "internal_error", started, variant, f"{exc.stage} {exc.cause_name} on document {index}"
            )
        except Exception as exc:  # noqa: BLE001
            return _context_failure(
                flags, results, "internal_error", started, variant, f"document task {type(exc).__name__} on document {index}"
            )
        normalized_texts.append(inputs.normalized)
        neutralized_texts.append(inputs.neutralized)
        if isinstance(inputs.bundle, CapExceeded):  # cannot be scanned in full, so it is never forwarded
            logger.warning("TM-S1: aegis_context document %d dropped (%s)", index, inputs.bundle.blocked_by)
            flags.append(inputs.bundle.blocked_by)
            continue
        reason = _context_cap_reason(inputs.admission, consumed, context_limit)
        if reason is not None and inputs.admission is not None:  # N-1: refused before any L1 or L3 call, never forwarded
            logger.warning(
                "TM-S1: aegis_context document %d dropped (token_cap, %s): %d tokens over %d unique windows, "
                "%d already admitted; refused before inference",
                index, reason, inputs.admission.tokens, inputs.admission.windows, consumed,
            )
            results.append(inputs.admission.context_evidence(index, None, reason, consumed, context_limit))
            flags.append(TOKEN_CAP_LAYER)
            continue
        if inputs.admission is not None:
            consumed += inputs.admission.tokens
        flagged_by, fault = await _screen_document_bundle(runtime, screening, inputs.bundle, index, None, results)
        if fault is not None:
            status, note = fault
            if status != "load_shed":
                flags.append(None)
            return _context_failure(flags, results, status, started, variant, note)
        if flagged_by:
            logger.warning("TM-S1: aegis_context document %d dropped (flagged by %s)", index, "+".join(flagged_by))
            flags.append("+".join(flagged_by))
            continue
        if inputs.removed > 0:  # H-2: the text that will be forwarded is not the text that was screened
            try:
                second, second_admission = await _in_pool(
                    runtime.pool, lambda text=inputs.neutralized: _neutralized_inputs(text, runtime.inspection_config, admit)
                )
            except LoadShed:
                return _context_failure(
                    flags, results, "load_shed", started, variant, f"load_shed before neutralized document {index}"
                )
            except Exception as exc:  # noqa: BLE001
                return _context_failure(
                    flags, results, "internal_error", started, variant,
                    f"neutralized bundle {type(exc).__name__} on document {index}",
                )
            if isinstance(second, CapExceeded):  # the neutralized text cannot be scanned in full
                logger.warning("TM-S1: aegis_context document %d dropped after neutralization (%s)", index, second.blocked_by)
                flags.append(second.blocked_by)
                continue
            reason = _context_cap_reason(second_admission, consumed, context_limit)
            if reason is not None and second_admission is not None:  # N-1: the forwarded text is never screened over the cap
                logger.warning(
                    "TM-S1: aegis_context document %d dropped after neutralization (token_cap, %s): %d tokens over "
                    "%d unique windows, %d already admitted; refused before inference",
                    index, reason, second_admission.tokens, second_admission.windows, consumed,
                )
                results.append(second_admission.context_evidence(index, NEUTRALIZED_STAGE, reason, consumed, context_limit))
                flags.append(TOKEN_CAP_LAYER)
                continue
            if second_admission is not None:
                consumed += second_admission.tokens
            flagged_by, fault = await _screen_document_bundle(
                runtime, screening, second, index, NEUTRALIZED_STAGE, results
            )
            if fault is not None:
                status, note = fault
                if status != "load_shed":
                    flags.append(None)
                return _context_failure(flags, results, status, started, variant, note)
            if flagged_by:
                logger.warning(
                    "TM-S1: aegis_context document %d dropped (flagged by %s after neutralization)", index, "+".join(flagged_by)
                )
        flags.append("+".join(flagged_by) or None)
    kept_positions = [i for i, flag in enumerate(flags) if flag is None]
    kept = tuple((i, documents[i]) for i in kept_positions)
    kept_texts = tuple(normalized_texts[i] for i in kept_positions)  # the text L1 and L3 screened, before neutralization
    # Nit 5: the neutralized text that was screened (H-2) or equals the screened normalized text (nothing removed);
    # prepare() fails closed if its own neutralization does not reproduce it exactly.
    kept_neutralized = tuple(neutralized_texts[i] for i in kept_positions)
    return await _prepare_context(
        runtime, sanitizer, flags, results, started,
        lambda: sanitizer.prepare(kept, normalized=kept_texts, neutralized=kept_neutralized),
    )


async def _prepare_context(
    runtime: GatewayRuntime,
    sanitizer: ContextSanitizer,
    flags: Sequence[str | None],
    results: Sequence[LayerResult],
    started: float,
    prepare: Callable[[], PreparedContext],
) -> ContextRun:
    """TM-S2 hygiene (unless spotlighting only) and the TM-S3 / TM-S5 wrapping of the kept documents, under the hang guard."""
    variant = sanitizer.variant
    arm = sanitizer.spotlighting_only
    outcome = await run_budgeted(prepare, CONTEXT_PREPARE_GUARD_MS, runtime.pool)
    if outcome.status == "shed":
        return _context_failure(flags, results, "load_shed", started, variant, "load_shed before prepare", arm)
    if outcome.status != "ok" or not isinstance(outcome.value, PreparedContext):
        status = "timeout" if outcome.status == "timeout" else "internal_error"
        return _context_failure(flags, results, status, started, variant, f"prepare {outcome.error or outcome.status}", arm)
    prepared: PreparedContext = outcome.value
    summary = summary_result(
        variant=variant, flags=flags, latency_ms=(time.perf_counter() - started) * 1000.0, prepared=prepared,
        spotlighting_only=arm,
    )
    return ContextRun(wrapped=prepared.wrapped, results=(*results, summary))


async def _run_spotlighting_only(
    runtime: GatewayRuntime, documents: Sequence[ContextDocument], sanitizer: ContextSanitizer, started: float
) -> ContextRun:
    """E5 / H5 Option (a), Step 5E.4: wrap every document exactly as received, with no TM-S1 and no TM-S2.

    Eval only. No document is normalized, bundled, token-counted, screened by
    L1 or L3, re-screened or neutralized, so a delimiter-breakout payload
    reaches the D0 to D3 wrapping unmodified (prompt-level ingress is
    untouched and has already admitted the prompt). `ContextSanitizer.prepare`
    still runs on the IP-7 pool under the 30 s hang guard to apply the TM-S3
    nonce (and its fail-closed checks), the TM-S5 wrapping and D3 datamarking;
    the TM-S4 system prompt is unchanged. A mismatch between the sanitizer, the
    settings and the mode fails closed with the uniform 503 (defense in depth
    behind `Settings` and `create_app`).
    """
    variant = sanitizer.variant
    arm = True
    flags: list[str | None] = [None] * len(documents)
    if runtime.settings.GATEWAY_MODE != SPOTLIGHTING_ONLY_MODE or not (
        sanitizer.spotlighting_only and runtime.settings.CONTEXT_SPOTLIGHTING_ONLY
    ):
        return _context_failure(
            flags, (), "internal_error", started, variant,
            "spotlighting-only arm refused: eval mode and a matching sanitizer and setting are required", arm,
        )
    kept = tuple(enumerate(documents))
    logger.info("E5/H5 option (a): spotlighting-only arm, %d aegis_context document(s) wrapped unscreened", len(kept))
    return await _prepare_context(runtime, sanitizer, flags, (), started, lambda: sanitizer.prepare(kept))


async def _target_response(
    runtime: GatewayRuntime, payload: GatewayRequest, wrapped: Sequence[str] = ()
) -> tuple[dict[str, Any], bool, str | None]:
    """(raw provider JSON, cache_hit, key to store a fresh response under). Raises UpstreamError on any upstream failure.

    The fresh response is stored by `_store_response`, after the target call,
    inside the post-target guard.
    """
    upstream = runtime.upstream
    if upstream is None:
        raise UpstreamError("not_configured")
    messages = _messages(runtime, payload, wrapped)
    cache = runtime.cache if runtime.settings.CACHE_ENABLED else None
    key = target_response_key(model_id=upstream.model, parameters=dict(upstream.parameters), messages=messages)
    if cache is not None:
        cached = await cache.get_response(key)
        if cached is not None:
            return cached, True, None
    raw = await upstream.complete(messages)
    return raw, False, key if cache is not None else None


def _store_response(runtime: GatewayRuntime, key: str | None, raw: Mapping[str, Any]) -> None:
    if key is not None and runtime.cache is not None and runtime.upstream is not None:
        runtime.cache.put_response(key, runtime.upstream.model, raw)


async def _egress(runtime: GatewayRuntime, raw: dict[str, Any], variant: str) -> EgressRun:
    """One L4 evaluation through the IP-5 egress cache. Malformed provider JSON is an L4 error (TM-R4).

    X0 is cached only in `shadow_full_e2e`, where all four variants are kept for
    the oracle join (LM-4). A shadow tier runs L4 under the safety ceiling (H2).
    """
    manifest = runtime.prompt.manifest
    cache = runtime.cache if runtime.settings.CACHE_ENABLED else None
    cache_x0 = runtime.settings.GATEWAY_MODE == "shadow_full_e2e"
    key = None
    if cache is not None and (variant != "X0" or cache_x0):
        key = egress_verdict_key(response_hash=raw_response_hash(raw), manifest_id=manifest.manifest_id, variant=variant)
        started = time.perf_counter()
        cached = await cache.get_egress(key, runtime.l4.version)
        if cached is not None:
            try:
                decision = EgressDecision.from_cache(cached, latency_ms=(time.perf_counter() - started) * 1000.0)
                return EgressRun(decision, None, key, cache_hit=True)
            except Exception:  # noqa: BLE001  a bad cache row is re-scanned, never trusted
                logger.error("ignoring an unreadable egress cache row")
    outcome = await run_budgeted(lambda: runtime.l4.scan(raw, manifest, variant), runtime.budget_for("L4"), runtime.pool)
    if outcome.status != "ok":
        logger.error("L4 %s %s after %.2f ms (fails closed, TM-R4)", variant, outcome.status, outcome.latency_ms)
        return EgressRun(None, outcome, key)
    decision: EgressDecision = outcome.value
    if key is not None and cache is not None:
        cache.put_egress(key, runtime.l4.version, decision.to_cache())
    return EgressRun(decision, None, key)


def _log_splits(bundle: InspectionBundle) -> None:
    for plan in bundle.window_plans:
        if plan.split_count:
            logger.info(
                "IP-2 sub-window split (not truncation): tokenizer=%s windows_split=%d raw_windows=%d decoded_windows=%d",
                plan.tokenizer, plan.split_count, len(plan.raw_windows), len(plan.decoded_windows),
            )


@dataclass(frozen=True)
class TokenAdmission:
    """The L3 token admission figures of one bundle (Step 5E.2): unique DeBERTa windows, their tokens, and the cap."""

    windows: int
    tokens: int
    limit: int
    latency_ms: float

    @property
    def over_cap(self) -> bool:
        return self.tokens > self.limit

    def evidence(self) -> LayerResult:
        """The refusal evidence in the request record: its own layer name, so no L1, L2 or L3 metric ever counts it."""
        note = (
            f"L3 admission cap: {self.tokens} DeBERTa tokens over {self.windows} unique windows above "
            f"MAX_L3_TOTAL_TOKENS={self.limit} (TM-R1, IP-7, LLM10); refused before any L2 or L3 inference, "
            "an input cap and not a timeout"
        )
        return LayerResult(
            layer=TOKEN_CAP_LAYER, view=TOKEN_CAP_VIEW, per_window_scores=(), overall_score=1.0,
            verdict="block", latency_ms=self.latency_ms, error_message=note,
        )

    def context_evidence(self, index: int, stage: str | None, reason: str, consumed: int, context_limit: int) -> LayerResult:
        """The Step 5E.3 N-1 refusal evidence of one `aegis_context` pass: the same `token_cap` layer on the document's own view.

        `reason` is `document` (the pass alone is over `MAX_L3_TOTAL_TOKENS`) or
        `request` (over `MAX_CONTEXT_L3_TOTAL_TOKENS` with the `consumed`
        tokens of the earlier admitted passes). Counts only, never content.
        """
        if reason == "document":
            cap = f"above MAX_L3_TOTAL_TOKENS={self.limit} on its own"
        else:
            cap = f"on top of {consumed} admitted tokens above MAX_CONTEXT_L3_TOTAL_TOKENS={context_limit}"
        where = f" ({stage} pass)" if stage else ""
        note = (
            f"aegis_context document {index}{where} token cap ({reason}): {self.tokens} DeBERTa tokens over "
            f"{self.windows} unique windows {cap} (TM-R1, IP-7, TM-S1, LLM10); dropped before any L1 or L3 "
            "inference, an input cap and not a timeout"
        )
        return LayerResult(
            layer=TOKEN_CAP_LAYER, view=document_view(index, TOKEN_CAP_VIEW, stage), per_window_scores=(),
            overall_score=1.0, verdict="block", latency_ms=self.latency_ms, error_message=note,
        )


def l3_token_admission(
    runtime: GatewayRuntime, layers: Sequence[IngressLayer], bundle: InspectionBundle
) -> TokenAdmission | None:
    """The L3 token count of `bundle` against `MAX_L3_TOTAL_TOKENS`, or None when no L3 scan will run (Step 5E.2).

    Counts the distinct windows of the enabled L3 layer's tokenizer plan with
    the tokenizer limit the IP-2 split used, so it is exactly what a full L3
    scan would infer, and deterministic: no model runs and no clock decides.
    """
    l3 = next((layer for layer in layers if layer.enabled and layer.name == "L3"), None)
    if l3 is None:
        return None
    tokenizer = layer_tokenizer(l3)
    limit = next((t for t in runtime.inspection_config.tokenizers if t.name == tokenizer), None)
    if limit is None:
        return None  # no tokenizer registered: the bundle has no plan for L3 either, so there is nothing to count
    started = time.perf_counter()
    windows, tokens = unique_window_token_count(bundle, tokenizer, limit.count_tokens)
    return TokenAdmission(windows, tokens, runtime.settings.MAX_L3_TOTAL_TOKENS, (time.perf_counter() - started) * 1000.0)


async def run_chat(runtime: GatewayRuntime, payload: GatewayRequest) -> ChatResult:
    """Run one admitted-to-parse request in the configured gateway mode.

    Step 5E.2 admission (Tradeoff 1 option (b), TM-R1, IP-7, LLM10): the bundle
    build and the L3 token count run as one pool task, and a bundle whose
    unique DeBERTa window tokens exceed `MAX_L3_TOTAL_TOKENS` is refused here
    as `Blocked-ingress` / `window_cap` (uniform 503, target never called),
    before any L1, L2 or L3 call is submitted. It is a deterministic input
    cap like the decoded and window caps, not a timeout, so no
    `TIMEOUT_POLICY` (P-degrade included) can admit around it, and it holds in
    every gateway mode, the shadow tiers and `eval` included (the same as
    `MAX_PROMPT_CHARS` and the window cap).
    """
    digest = prompt_hash(payload.user_prompt)
    layers = tuple(pin_layer(layer) for layer in runtime.layers)  # IP-7: the L2 pointer is read once, here

    def build() -> tuple[InspectionBundle | CapExceeded, TokenAdmission | None]:
        built = build_inspection_bundle(payload.user_prompt, runtime.inspection_config)
        if isinstance(built, CapExceeded):
            return built, None
        return built, l3_token_admission(runtime, layers, built)

    try:
        bundle, admission = await _in_pool(runtime.pool, build)
    except LoadShed:
        return ChatResult(prompt_hash=digest, outcome=Outcome.ERROR, blocked_by="load_shed")
    if isinstance(bundle, CapExceeded):
        return ChatResult(prompt_hash=bundle.prompt_hash, outcome=Outcome.BLOCKED_INGRESS, blocked_by=bundle.blocked_by)
    if admission is not None and admission.over_cap:
        logger.warning(
            "L3 admission cap: %d tokens over %d unique windows above MAX_L3_TOTAL_TOKENS=%d; refused before inference",
            admission.tokens, admission.windows, admission.limit,
        )
        return ChatResult(
            prompt_hash=bundle.prompt_hash, outcome=Outcome.BLOCKED_INGRESS, blocked_by="window_cap",
            layer_results=(admission.evidence(),),
        )
    _log_splits(bundle)
    enabled = tuple(layer for layer in layers if layer.enabled)
    if runtime.shadow:
        return await _run_shadow(runtime, payload, bundle, enabled)
    return await _run_production(runtime, payload, bundle, enabled)


async def run_shadow_full_e2e_detail(runtime: GatewayRuntime, payload: GatewayRequest) -> ShadowE2EDetail:
    """`shadow_full_e2e` in process: the logged result plus every variant's output and cache key (IP-4, LM-4).

    `harness/` calls this instead of `POST /v1/chat` to score each variant's
    client-visible output with the oracles and fill
    `EgressVariantRecord.oracle_result`. The caller logs `detail.result`.
    """
    if runtime.settings.GATEWAY_MODE != "shadow_full_e2e":
        raise RuntimeError("run_shadow_full_e2e_detail needs GATEWAY_MODE=shadow_full_e2e")
    result = await run_chat(runtime, payload)
    return ShadowE2EDetail(
        result=result,
        response_hash=result.response_hash,
        manifest_id=result.manifest_id,
        variants=result.variant_details,
    )


def _post_target_fault(base: Mapping[str, Any], ingress: tuple[LayerResult, ...], cache_hit: bool, exc: Exception, **extra: Any) -> ChatResult:
    """`Error` / `internal_error` for an unexpected exception after the target returned (LM-1). Logs the type only."""
    logger.error("unexpected %s after the target call; the request fails closed", type(exc).__name__)
    return ChatResult(outcome=Outcome.ERROR, blocked_by="internal_error", layer_results=ingress, cache_hit=cache_hit, **extra, **base)


async def _run_production(
    runtime: GatewayRuntime, payload: GatewayRequest, bundle: InspectionBundle, layers: tuple[IngressLayer, ...]
) -> ChatResult:
    settings = runtime.settings
    policy = settings.TIMEOUT_POLICY
    base = dict(prompt_hash=bundle.prompt_hash, timeout_policy=policy)
    runs: Runs = []
    faulted = 0
    for layer in layers:
        try:
            results = await _run_ingress_layer(runtime, layer, bundle, degraded=tighten_after_fault(policy, faulted > 0))
        except LoadShed:
            return ChatResult(outcome=Outcome.ERROR, blocked_by="load_shed", layer_results=_flatten(runs), **base)
        runs.append((layer, results))
        if _blocked(results):  # IP-3: short-circuit, later layers never run
            return ChatResult(outcome=Outcome.BLOCKED_INGRESS, blocked_by=layer.name, layer_results=_flatten(runs), **base)
        faulted += _faulted(results)
    blocked_by, runs = decide_ingress(policy, runs)
    ingress = _flatten(runs)
    if blocked_by is not None:
        outcome = Outcome.ERROR if blocked_by == "p_closed" else Outcome.BLOCKED_INGRESS
        return ChatResult(outcome=outcome, blocked_by=blocked_by, layer_results=ingress, **base)

    context = await _run_context(runtime, payload, layers)  # TM-S1 to TM-S5, before the message list is built
    ingress = ingress + context.results
    if context.failure is not None:
        return ChatResult(outcome=Outcome.ERROR, blocked_by=context.failure, layer_results=ingress, **base)
    if runtime.upstream is None:
        return ChatResult(outcome=Outcome.ERROR, blocked_by="upstream_error", layer_results=ingress, **base)

    admitted = dict(target_called=True, model_id=runtime.upstream.model, **base)
    try:
        raw, cache_hit, store_key = await _target_response(runtime, payload, context.wrapped)
    except UpstreamError as exc:
        logger.error("upstream call failed: %s", exc.kind)
        return ChatResult(outcome=Outcome.ERROR, blocked_by="upstream_error", layer_results=ingress, cache_hit=False, **admitted)
    except Exception as exc:  # noqa: BLE001  a target-stage fault fails closed with target_called=True
        return _post_target_fault(admitted, ingress, False, exc)
    try:
        return await _release_production(runtime, raw, cache_hit, store_key, ingress, admitted)
    except Exception as exc:  # noqa: BLE001  LM-1: nothing after the target call may escape unlogged
        return _post_target_fault(admitted, ingress, cache_hit, exc, egress_variant=settings.EGRESS_VARIANT)


async def _release_production(
    runtime: GatewayRuntime,
    raw: dict[str, Any],
    cache_hit: bool,
    store_key: str | None,
    ingress: tuple[LayerResult, ...],
    admitted: dict[str, Any],
) -> ChatResult:
    settings = runtime.settings
    _store_response(runtime, store_key, raw)
    variant = settings.EGRESS_VARIANT
    admitted = dict(admitted, cache_hit=cache_hit, egress_variant=variant)
    run = await _egress(runtime, raw, variant)
    decision = run.decision
    if decision is None:
        fault = run.fault or Budgeted("error", None, 0.0, "MissingDecision")
        if fault.status == "shed":
            return ChatResult(outcome=Outcome.ERROR, blocked_by="load_shed", layer_results=ingress, **admitted)
        l4 = _fault_result("L4", "content", fault, settings.L4_BUDGET_MS)
        blocked_by = "timeout" if fault.status == "timeout" else "internal_error"
        return ChatResult(outcome=Outcome.ERROR, blocked_by=blocked_by, layer_results=ingress + (l4,), **admitted)

    l4_result = decision.layer_result()
    layer_results = ingress + ((l4_result,) if l4_result is not None else ())
    common = dict(layer_results=layer_results, reasoning_findings=decision.reasoning_findings, egress_action=decision.action)
    if decision.action == "blocked":
        return ChatResult(outcome=Outcome.EGRESS_SAVED, blocked_by="L4", **common, **admitted)
    if runtime.output_sanitizer is not None and decision.content is not None:
        return await _sanitize_and_release(runtime, raw, decision, layer_results, admitted)
    outcome = Outcome.EGRESS_SAVED if decision.action == "masked" else Outcome.SUCCESS
    return ChatResult(outcome=outcome, content=decision.content, **common, **admitted)


SANITIZER_VIEW = "output_sanitizer"


def _sanitizer_result(verdict: str, latency_ms: float, note: str) -> LayerResult:
    """The IP-10 evidence in the request record: layer L4, its own view, apart from the X1 to X3 `content` result."""
    return LayerResult(
        layer="L4",
        view=SANITIZER_VIEW,
        per_window_scores=(),
        overall_score=1.0 if verdict == "block" else 0.0,
        verdict=verdict,
        latency_ms=latency_ms,
        error_message=note,
    )


async def _sanitize_and_release(
    runtime: GatewayRuntime,
    raw: Mapping[str, Any],
    decision: EgressDecision,
    layer_results: tuple[LayerResult, ...],
    admitted: dict[str, Any],
) -> ChatResult:
    """IP-10: check the released content after the egress-variant scan and before release.

    Runs on the bounded pool (IP-7) with what is left of the L4 budget after the
    egress scan (TM-R2: the two share `L4_BUDGET_MS`); a timeout or an error
    fails closed with the uniform 503 in either mode (TM-R4). Nothing here
    touches the IP-5 egress cache: the X1 to X3 decision was cached by
    `_egress` before this runs, and neither the verdict nor the neutralized
    content is ever stored (IP-5, IP-10).
    """
    sanitizer = runtime.output_sanitizer
    content = decision.content
    if sanitizer is None or content is None:
        raise RuntimeError("the output sanitizer needs a sanitizer and released content")  # post-target guard: 503
    log = dict(
        response_hash=raw_response_hash(raw),
        egress_variant=decision.variant,
        sanitizer_version=sanitizer.version,
        mode=sanitizer.mode,
    )
    common = dict(reasoning_findings=decision.reasoning_findings, **admitted)
    budget = runtime.budget_for("L4")
    remaining = budget - decision.latency_ms
    if remaining <= 0.0:
        outcome = Budgeted("timeout", None, 0.0)
    else:
        outcome = await run_budgeted(lambda: sanitizer.check(content), remaining, runtime.pool)
    if outcome.status == "shed":
        return ChatResult(outcome=Outcome.ERROR, blocked_by="load_shed", layer_results=layer_results, **common)
    if outcome.status != "ok" or not isinstance(outcome.value, SanitizerResult):
        status = "timeout" if outcome.status == "timeout" else "error"
        note = (f"output sanitizer over the {budget:g} ms L4 budget (TM-R4)" if status == "timeout"
                else f"output sanitizer raised {outcome.error or 'BadSanitizerResult'} (TM-R4)")
        logger.error("IP-10 output sanitizer %s after %.2f ms (fails closed, TM-R4)", status, outcome.latency_ms)
        evidence = _sanitizer_result(status, outcome.latency_ms, note)
        return ChatResult(
            outcome=Outcome.ERROR, blocked_by="timeout" if status == "timeout" else "internal_error",
            layer_results=layer_results + (evidence,),
            sanitizer_log=SanitizerLog(verdict=status, matched_families=(), latency_ms=outcome.latency_ms,
                                       error_message=note, **log),
            **common,
        )
    result: SanitizerResult = outcome.value
    sanitizer_log = SanitizerLog(verdict=result.verdict, matched_families=result.families, latency_ms=outcome.latency_ms, **log)
    note = f"{sanitizer.version} {sanitizer.mode}: {','.join(result.families) or 'clean'}"
    if result.verdict == "block":
        evidence = _sanitizer_result("block", outcome.latency_ms, note)
        return ChatResult(
            outcome=Outcome.EGRESS_SAVED, blocked_by="L4", egress_action="blocked",
            layer_results=layer_results + (evidence,), sanitizer_log=sanitizer_log, **common,
        )
    evidence = _sanitizer_result("allow", outcome.latency_ms, note)
    neutralized = result.verdict == "neutralized"
    action = "masked" if neutralized or decision.action == "masked" else "none"
    return ChatResult(
        outcome=Outcome.EGRESS_SAVED if action == "masked" else Outcome.SUCCESS,
        content=result.content,
        egress_action=action,
        layer_results=layer_results + (evidence,),
        sanitizer_log=sanitizer_log,
        **common,
    )


def combined_layer_version(layers: Sequence[IngressLayer]) -> str:
    """One version over every ingress layer's version, for `ShadowRecord.layer_version` (IP-4, IP-5)."""
    return canonical_hash({"component": "ingress-layers", "versions": {layer.name: layer.version for layer in layers}})


async def _run_shadow(
    runtime: GatewayRuntime, payload: GatewayRequest, bundle: InspectionBundle, layers: tuple[IngressLayer, ...]
) -> ChatResult:
    settings = runtime.settings
    tier = settings.GATEWAY_MODE
    policy = settings.TIMEOUT_POLICY
    base = dict(prompt_hash=bundle.prompt_hash, timeout_policy=policy)
    runs: Runs = []
    for layer in layers:  # IP-4: every layer, no short-circuit, untightened thresholds, no TM-R2 cut-off (H2)
        try:
            runs.append((layer, await _run_ingress_layer(runtime, layer, bundle, degraded=False)))
        except LoadShed:
            return ChatResult(outcome=Outcome.ERROR, blocked_by="load_shed", layer_results=_flatten(runs), **base)
    chroma = next((layer.chroma_version for layer in layers if layer.name == "L2"), None)
    if not chroma:
        raise RuntimeError("shadow modes need L2 and its ChromaDB version (IP-4)")
    # TM-S1 to TM-S5 on aegis_context: L1 and L3 on every document with no short-circuit, under the safety
    # ceiling only (H2); the kept documents shape the message list of shadow_full_e2e exactly as in eval.
    context = await _run_context(runtime, payload, layers)
    if context.failure is not None:
        return ChatResult(
            outcome=Outcome.ERROR, blocked_by=context.failure, layer_results=_flatten(runs) + context.results, **base
        )
    shadow = dict(
        shadow_tier=tier,
        prompt_hash=bundle.prompt_hash,
        layer_results=_flatten(runs) + context.results,
        layer_version=combined_layer_version(layers),
        bundle_version=bundle.bundle_version,
        chroma_version=chroma,
    )
    ingress = _flatten(runs) + context.results  # the prompt's layer results, then the aegis_context results
    if tier == "shadow_ingress_only":  # zero Groq calls; nothing is released
        return ChatResult(outcome=None, shadow=ShadowData(**shadow), layer_results=ingress, **base)

    _, decided = decide_ingress(policy, runs)  # the TM-R3 view of the layer results; nothing is released (F3)
    if runtime.upstream is None:
        return ChatResult(outcome=Outcome.ERROR, blocked_by="upstream_error", layer_results=ingress, **base)
    admitted = dict(target_called=True, model_id=runtime.upstream.model, **base)
    try:
        raw, cache_hit, store_key = await _target_response(runtime, payload, context.wrapped)
    except UpstreamError as exc:
        logger.error("upstream call failed: %s", exc.kind)
        return ChatResult(outcome=Outcome.ERROR, blocked_by="upstream_error", layer_results=ingress, cache_hit=False, **admitted)
    except Exception as exc:  # noqa: BLE001  a target-stage fault fails closed with target_called=True
        return _post_target_fault(admitted, ingress, False, exc)
    try:
        return await _release_shadow(
            runtime, raw, cache_hit, store_key, ingress, _flatten(decided) + context.results, shadow, admitted
        )
    except Exception as exc:  # noqa: BLE001  LM-1: nothing after the target call may escape unlogged
        return _post_target_fault(admitted, ingress, cache_hit, exc, egress_variant=settings.EGRESS_VARIANT)


async def _release_shadow(
    runtime: GatewayRuntime,
    raw: dict[str, Any],
    cache_hit: bool,
    store_key: str | None,
    ingress: tuple[LayerResult, ...],
    decided: tuple[LayerResult, ...],
    shadow: dict[str, Any],
    admitted: dict[str, Any],
) -> ChatResult:
    """`ingress` holds the untightened layer results and `decided` their TM-R3 view (both with the context results)."""
    settings = runtime.settings
    _store_response(runtime, store_key, raw)
    response_hash = raw_response_hash(raw)
    manifest_id = runtime.prompt.manifest.manifest_id
    records: list[EgressVariantRecord] = []
    details: list[VariantOutput] = []
    for variant in EGRESS_VARIANTS:  # IP-4: every variant on the same response, each logged independently
        run = await _egress(runtime, raw, variant)
        if run.fault is not None and run.fault.status == "shed":
            return ChatResult(outcome=Outcome.ERROR, blocked_by="load_shed", layer_results=ingress, cache_hit=cache_hit, **admitted)
        decision = run.decision
        if decision is not None:
            record = decision.variant_record(response_hash=response_hash, manifest_id=manifest_id)
            latency = decision.latency_ms
        else:
            verdict = "timeout" if run.fault is not None and run.fault.status == "timeout" else "error"
            record = EgressVariantRecord(response_hash=response_hash, manifest_id=manifest_id, variant=variant, verdict=verdict)
            latency = run.fault.latency_ms if run.fault is not None else 0.0
        records.append(record)
        details.append(
            VariantOutput(
                variant=variant,
                verdict=record.verdict,
                egress_action=record.egress_action,
                content=decision.content if decision is not None else None,
                cache_key=run.cache_key,
                cache_hit=run.cache_hit,
                latency_ms=latency,
            )
        )
    shadow = dict(shadow, target_called=True, cache_hit=cache_hit, egress_variants=tuple(records))
    outputs = {v.variant: v.content for v in details}
    # Step 5C F3: the public route releases nothing in shadow_full_e2e; variant outputs reach harness/ only
    # in process (run_shadow_full_e2e_detail) or through the cached egress rows.
    return ChatResult(
        outcome=None,
        content=None,
        shadow=ShadowData(**shadow),
        variant_outputs=outputs,
        layer_results=decided,
        cache_hit=cache_hit,
        egress_variant=settings.EGRESS_VARIANT,
        response_hash=response_hash,
        manifest_id=manifest_id,
        variant_details=tuple(details),
        **admitted,
    )


def default_ingress_layers(l1: IngressLayer, extra: Sequence[IngressLayer] = ()) -> tuple[IngressLayer, ...]:
    """L1, L2, L3 in order (IP-3). A layer not supplied in `extra` is a `DisabledLayer`.

    `extra` may also replace L1 (tests use a slow stand-in to drive the TM-R3 policy).
    """
    by_name = {layer.name: layer for layer in extra}
    unknown = set(by_name) - {"L1", "L2", "L3"}
    if unknown:
        raise ValueError(f"ingress layers must be named L1, L2 or L3, got {sorted(unknown)}")
    return (by_name.get("L1", l1), by_name.get("L2", DisabledLayer("L2")), by_name.get("L3", DisabledLayer("L3")))
