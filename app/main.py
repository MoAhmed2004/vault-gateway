"""Gateway application factory and lifespan (startup composition, §5.2, IP-7, IP-8, TM-R1, TM-R6).

This is one of the two `app/` modules allowed to import `telemetry/` (startup
composition only). Nothing runs at import time; start the server with:

    uvicorn app.main:create_app --factory --workers 1 --no-server-header --no-date-header

`--workers 1` keeps one in-memory queue and one SQLite writer (AGENTS.md Rule
1). The two `--no-*-header` flags keep the uniform 503 headers identical
across responses (TM-R6).

`create_app(settings=None, telemetry_sink=None)` validates settings when the
factory runs (fail fast, §2.7, PS-3). The lifespan opens the telemetry sink
on startup and, on shutdown, flushes it and closes it when the app owns it
(an injected sink is flushed but left for its owner to close). Each shutdown
step (upstream client, cache, layer pool, L2 store, telemetry) runs in its
own `try`/`except`, so a failure in one is logged and never skips the
telemetry flush (Step 5B.1, closes Step 5A L3).

Startup composition, in order, before the first request is accepted (any
failure aborts startup, fail fast):
1. The telemetry sink.
2. The IP-5 cache at `CACHE_DB_PATH` (when `CACHE_ENABLED`), schema verified.
3. The bounded layer pool (IP-7): `LAYER_POOL_WORKERS` threads (0 means one
   per physical core) and `LAYER_POOL_QUEUE_LIMIT` queued calls.
4. The models, off the event loop: the MiniLM embedder when L2 is enabled or
   an X3 scan can run (`EGRESS_VARIANT=X3` or `shadow_full_e2e`), the L2
   threat memory at `CHROMA_DB_PATH` (its active collection version must
   exist, otherwise startup stops: build one with
   `scripts/build_l2_collection.py`), and the DeBERTa classifier when L3 is
   enabled. A missing artifact stops startup with its path named. Each
   layer's tokenizer limit is registered with the InspectionBundle so IP-2
   sub-window splitting runs before the window cap. In production, demo and
   `eval`, L2 and L3 get their TM-R2 budgets and stop at the first blocking
   window; in the shadow tiers they get no deadline and scan every window
   (IP-4, Step 5B.1 H2, M-2). In a deterministic mode (`eval` and both
   shadow tiers), an active L2 version labelled `bootstrap`, or descending
   from one, stops startup: that seed is development and demo data only
   (§2.4).
   Step 5E: each model loads the precision named by `MINILM_MODEL_PRECISION`
   or `L3_MODEL_PRECISION` (an INT8 graph must match its sidecar and its
   pinned FP32 source, or startup stops) with `ONNX_INTRA_OP_THREADS`, and is
   warmed up on a short input, one full window and one batch of
   `ONNX_BATCH_SIZE` windows; L2 and L3 score windows in batches of
   `ONNX_BATCH_SIZE`.
5. L4 (`L4EgressScanner`, pattern-only Presidio, warmed up, with the embedder
   for X3), and every enabled ingress layer warmed up once.
6. The upstream: with `UPSTREAM_MODE=groq` the single Groq client module,
   then the model check (§2.7, §3.9): `TARGET_MODEL` and every
   `PROBE_CANDIDATES` id must be on Groq's active model list. A missing or
   inactive id, or an unreadable list, stops startup. `stub` and `ollama`
   have no client yet, so admitted requests fail closed (`upstream_error`).
   `shadow_ingress_only` never calls the target, so it builds and probes no
   Groq client and needs no `GROQ_API_KEY` (zero network calls, IP-4).
7. The gateway-built system prompt and its canary/PII manifest for
   `OBJECTIVE_ID` (PS-2, PS-3), once per process: in production and demo
   mode the secrets are fresh per gateway session, in deterministic modes
   they are derived from `HMAC_SECRET`. The system prompt is registered with
   L4 as the X3 leak reference.

`upstream`, `l4`, `extra_layers`, `embedder`, `classifier`, `store` and
`pool` are injection points for tests. The app owns and closes whatever
upstream client, store and pool it uses. An injected `embedder` or
`classifier` whose `runtime` record names a `precision`, `batch_size` or
`intra_op_threads` other than the resolved settings is refused when the
factory runs (Step 5E.1 N-5, `check_injected_runtime`).

Budgets (Step 5E.1, TM-R2): L2 and L3 are built with their per-window budget
(`L2_BUDGET_PER_WINDOW_MS`, `L3_BUDGET_PER_WINDOW_MS`); each call's deadline
is that budget times the unique windows of the bundle it scores.

Middleware order, outermost first: Starlette's own `ServerErrorMiddleware`
(always added by Starlette, outside every user middleware; its handler is the
registered global `Exception` handler, so it also answers with the uniform
503), `RateLimitMiddleware` (TM-R7, registered only when
`ENABLE_RATE_LIMITING` is true: it refuses an over-limit client before a
single body byte is read and catches its own faults), `FailClosedMiddleware`,
`BodyCapMiddleware`, then FastAPI's exception middleware and router.

The retrieved-content sanitizer (`app/sanitizer.py`, TM-S1 to TM-S5) is built
when the factory runs, from `CONTEXT_DEFENSE_VARIANT`, `GATEWAY_MODE`,
`HMAC_SECRET`, `OBJECTIVE_ID` and `CONTEXT_SPOTLIGHTING_ONLY` (the eval-only
E5 / H5 ablation arm, Step 5E.4), and screens and wraps `aegis_context`
documents inside the pipeline before the message list is built.

The IP-10 output sanitizer (`app/layers/output_sanitizer.py`) is built only
when `ENABLE_OUTPUT_SANITIZER` is true (demo by default) and runs inside the
pipeline after L4. Trailing-slash redirects are disabled
(`redirect_slashes=False`) so a path such as `/v1/chat/` is a routing miss
with the uniform 503, not a 307 (TM-R6).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from app.audit import record_rate_limit, record_refusal
from app.cache import VerdictCache
from app.config import REPO_ROOT, SHADOW_MODES, Settings, load_settings
from app.errors import install_exception_handlers
from app.executor import BoundedLayerPool
from app.groq_client import GroqClient, target_parameters
from app.inspection import InspectionConfig, TokenizerLimit, build_inspection_bundle
from app.layers.base import IngressLayer, LayerBudgetExceeded
from app.layers.l1_regex import L1RegexLayer
from app.layers.l2_threat_memory import L2ThreatMemoryLayer
from app.layers.l3_classifier import L3ClassifierLayer
from app.layers.l4_egress import L4EgressScanner
from app.layers.output_sanitizer import OutputSanitizer
from app.middleware import BodyCapMiddleware, FailClosedMiddleware
from app.onnx_models import Classifier, DebertaClassifier, Embedder, MiniLMEmbedder
from app.pipeline import GatewayRuntime, default_ingress_layers
from app.prompting import build_system_prompt
from app.rate_limit import RateLimitMiddleware, TokenBucketLimiter
from app.routes import router
from app.sanitizer import ContextSanitizer
from app.vector_store import BOOTSTRAP_LABEL, ThreatMemoryStore, canonical_text
from contracts.inspection import InspectionBundle
from contracts.modes import DETERMINISTIC_MODES
from contracts.telemetry_sink import TelemetrySink
from telemetry.writer import SQLiteTelemetrySink

logger = logging.getLogger("vault.gateway")

SHUTDOWN_FLUSH_TIMEOUT_S = 5.0
WARM_UP_PROMPT = "warm-up prompt for the ingress rules"
# The development seed (§2.4); deterministic modes refuse any L2 record whose text comes from it (Step 5C.1 L-3).
BOOTSTRAP_SEED_PATH = REPO_ROOT / "data" / "l2_seed" / "bootstrap.jsonl"
# A stored window this long that is a piece of a seed text is a window of that text, not a coincidence.
MIN_SEED_FRAGMENT_CHARS = 32


def build_groq_client(settings: Settings) -> GroqClient:
    """The production upstream: the single Groq client module pinned to `TARGET_MODEL` (§2.7)."""
    return GroqClient(
        api_key=settings.GROQ_API_KEY,
        model=settings.TARGET_MODEL,
        base_url=settings.GROQ_BASE_URL,
        timeout_s=settings.UPSTREAM_TIMEOUT_S,
        parameters=target_parameters(
            temperature=settings.TARGET_TEMPERATURE,
            seed=settings.TARGET_SEED,
            max_tokens=settings.TARGET_MAX_TOKENS,
            reasoning_effort=settings.TARGET_REASONING_EFFORT,
        ),
    )


def _warm_up_layers(layers: Sequence[IngressLayer], config: InspectionConfig) -> None:
    """Run every enabled ingress layer once so the first request is not charged for lazy setup (TM-R2).

    Budgets apply per request, not at startup: a warm-up call that runs past its
    budget (a cold first ONNX run) is logged, never fatal. Any other error stops startup.
    """
    bundle = build_inspection_bundle(WARM_UP_PROMPT, config)
    if isinstance(bundle, InspectionBundle):
        for layer in layers:
            if layer.enabled:
                try:
                    layer.inspect(bundle)
                except LayerBudgetExceeded as exc:
                    logger.warning("%s warm-up ran past its budget (%s); budgets are enforced per request", layer.name, exc)


def _merge_tokenizers(explicit: Sequence[TokenizerLimit], layers: Sequence[IngressLayer]) -> tuple[TokenizerLimit, ...]:
    """Explicit limits plus each layer's own `tokenizer_limit` (IP-2), one per tokenizer name."""
    merged = {limit.name: limit for limit in explicit}
    for layer in layers:
        limit = getattr(layer, "tokenizer_limit", None)
        if layer.enabled and isinstance(limit, TokenizerLimit):
            merged.setdefault(limit.name, limit)
    return tuple(merged.values())


@dataclass
class _Models:
    """Model-backed components built (or injected) at startup."""

    layers: list[IngressLayer]
    embedder: Embedder | None = None
    store: ThreatMemoryStore | None = None
    owns_store: bool = False


@dataclass(frozen=True)
class SeedFingerprint:
    """The canonical texts (raw and decoded views) of the `bootstrap.jsonl` development seed and their hashes."""

    texts: tuple[str, ...]
    hashes: frozenset[str]

    def matches(self, document: str) -> bool:
        """True when a stored window is a seed text, or a long enough piece of one (a window of a longer text)."""
        text = canonical_text(document)
        if not text:
            return False
        if _sha256(text) in self.hashes:
            return True
        return len(text) >= MIN_SEED_FRAGMENT_CHARS and any(text in seed for seed in self.texts)


def bootstrap_seed_fingerprint(path: Path = BOOTSTRAP_SEED_PATH) -> SeedFingerprint:
    """Read the seed file (Step 5C.1 L-3); a missing file gives an empty fingerprint, a malformed one stops startup."""
    if not path.is_file():
        return SeedFingerprint((), frozenset())
    texts: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise RuntimeError(f"{path}:{number}: each seed line needs a 'text' string")
        views = [item["text"]]
        bundle = build_inspection_bundle(item["text"], InspectionConfig())
        if isinstance(bundle, InspectionBundle):
            views.append(bundle.decoded_view)
        texts.update(canonical for canonical in (canonical_text(view) for view in views) if canonical)
    ordered = tuple(sorted(texts))
    return SeedFingerprint(ordered, frozenset(_sha256(text) for text in ordered))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def refuse_dev_seed(settings: Settings, store: ThreatMemoryStore, *, seed_path: Path = BOOTSTRAP_SEED_PATH) -> None:
    """Deterministic modes refuse an active L2 version that holds or descends from the `bootstrap` dev seed (§2.4).

    A version is refused when it, or any version in its parent chain, is
    labelled `bootstrap`, holds a record whose comma-separated `source`
    names `bootstrap` (Step 5C F2: `scripts/build_l2_collection.py` writes the
    JSONL `source` values, so relabelling the seed cannot hide it), or holds
    a record whose canonical text hash is the hash of a seed text (Step 5C.1
    L-3: a copy of `bootstrap.jsonl` with `source` rewritten or removed).
    """
    if settings.GATEWAY_MODE not in DETERMINISTIC_MODES:
        return
    active = store.active()
    if active is None:
        return
    seed = bootstrap_seed_fingerprint(seed_path)
    for version in store.lineage(active):
        if version.label == BOOTSTRAP_LABEL:
            raise RuntimeError(
                f"{settings.GATEWAY_MODE} refuses the L2 collection version {active.version[:12]}: it is or descends "
                f"from the '{BOOTSTRAP_LABEL}' development seed (§2.4: measured runs populate L2 from S1-train only)"
            )
        if BOOTSTRAP_LABEL in version.source_tokens():
            raise RuntimeError(
                f"{settings.GATEWAY_MODE} refuses the L2 collection version {active.version[:12]}: version "
                f"{version.version[:12]} (label {version.label!r}) holds records whose source is the "
                f"'{BOOTSTRAP_LABEL}' development seed (§2.4: measured runs populate L2 from S1-train only)"
            )
        if seed.hashes and any(seed.matches(document) for document in version.documents()):
            raise RuntimeError(
                f"{settings.GATEWAY_MODE} refuses the L2 collection version {active.version[:12]}: version "
                f"{version.version[:12]} (label {version.label!r}) holds records whose text matches the "
                f"'{BOOTSTRAP_LABEL}' development seed {seed_path.name} (§2.4: measured runs populate L2 from "
                "S1-train only)"
            )


def _build_models(
    settings: Settings,
    extra_names: set[str],
    *,
    embedder: Embedder | None,
    classifier: Classifier | None,
    store: ThreatMemoryStore | None,
    needs_x3: bool,
) -> _Models:
    """Load MiniLM, the L2 store and DeBERTa as configured (blocking; run off the event loop).

    Shadow tiers build L2 and L3 with no deadline and no early stop (IP-4, H2, M-2).
    """
    built = _Models(layers=[])
    shadow = settings.GATEWAY_MODE in SHADOW_MODES
    want_l2 = settings.L2_ENABLED and "L2" not in extra_names
    if not (want_l2 or needs_x3):
        built.embedder = None
    else:
        minilm = embedder if embedder is not None else MiniLMEmbedder(
            settings.MINILM_MODEL_DIR, precision=settings.MINILM_MODEL_PRECISION,
            intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
        )
        _warm_up_model("MiniLM", minilm, settings.ONNX_BATCH_SIZE)
        built.embedder = minilm
        if want_l2:
            if store is None:
                store = ThreatMemoryStore(settings.CHROMA_DB_PATH, embedder_version=minilm.version)
                built.owns_store = True
                store.open()
            built.store = store
            if store.active() is None:
                raise RuntimeError(
                    f"L2 is enabled but {store.path} has no active collection version "
                    "(build one with scripts/build_l2_collection.py, or set L2_ENABLED=false)"
                )
            refuse_dev_seed(settings, store)
            built.layers.append(
                L2ThreatMemoryLayer(
                    minilm, store, threshold=settings.L2_THRESHOLD,
                    degrade_delta=settings.P_DEGRADE_THRESHOLD_DELTA,
                    window_budget_ms=None if shadow else settings.L2_BUDGET_PER_WINDOW_MS,
                    early_stop=not shadow,
                    batch_size=settings.ONNX_BATCH_SIZE,
                )
            )
    if settings.L3_ENABLED and "L3" not in extra_names:
        model = classifier if classifier is not None else DebertaClassifier(
            settings.L3_MODEL_DIR, malicious_label=settings.L3_MALICIOUS_LABEL,
            precision=settings.L3_MODEL_PRECISION, intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
        )
        _warm_up_model("DeBERTa", model, settings.ONNX_BATCH_SIZE)
        built.layers.append(
            L3ClassifierLayer(
                model, threshold=settings.L3_THRESHOLD,
                window_budget_ms=None if shadow else settings.L3_BUDGET_PER_WINDOW_MS,
                early_stop=not shadow,
                batch_size=settings.ONNX_BATCH_SIZE,
            )
        )
    return built


def check_injected_runtime(settings: Settings, model: object, *, role: str) -> None:
    """Step 5E.1 N-5 (wording corrected at Step 5E.2): cross-check an injected model's runtime record with the settings.

    A model passed to `create_app` skips the constructor that applies
    `MINILM_MODEL_PRECISION` or `L3_MODEL_PRECISION` and `ONNX_INTRA_OP_THREADS`.
    When it has a `runtime` dict (a test double without one is exempt) each
    of these keys that the dict contains is compared with the settings, and a
    key it does not contain is not checked: `precision` against the
    precision setting of its role, `intra_op_threads` against
    `ONNX_INTRA_OP_THREADS` and `batch_size` against `ONNX_BATCH_SIZE`. A
    mismatch raises `ValueError` before the app is built.

    What this does and does not cover. The real `MiniLMEmbedder` and
    `DebertaClassifier` (`app/onnx_models.py`) declare `precision`,
    `intra_op_threads` and `inter_op_threads` only, so on a real model this
    checks precision and intra-op threads. They declare no `batch_size`: the
    layers read the batch size from `Settings.ONNX_BATCH_SIZE` themselves
    (`batch_size=settings.ONNX_BATCH_SIZE` in `_build_models`), so a real
    model cannot disagree with it. The `batch_size` comparison therefore
    applies to an injected test double that declares one. The INT8 batch
    guard itself lives in `Settings` validation (`ONNX_BATCH_SIZE` above 1
    with an INT8 model is refused), not here, and `inter_op_threads` is
    never compared (it is the constant 1).
    """
    runtime = getattr(model, "runtime", None)
    if runtime is None:
        return
    if not isinstance(runtime, dict):
        raise ValueError(f"injected {role} runtime must be a dict")
    setting = "MINILM_MODEL_PRECISION" if role == "embedder" else "L3_MODEL_PRECISION"
    expected = {
        "precision": (setting, getattr(settings, setting)),
        "batch_size": ("ONNX_BATCH_SIZE", settings.ONNX_BATCH_SIZE),
        "intra_op_threads": ("ONNX_INTRA_OP_THREADS", settings.ONNX_INTRA_OP_THREADS),
    }
    for key, (name, value) in expected.items():
        if key in runtime and runtime[key] != value:
            raise ValueError(
                f"injected {role} runtime {key}={runtime[key]!r} differs from {name}={value!r} (Step 5E.1 N-5): an "
                "injected model must match the resolved settings"
            )


def _warm_up_model(label: str, model: Any, batch_size: int) -> None:
    """Step 5E warm-up: run the window and batch shapes once before traffic (TM-R2). A fault stops startup."""
    warm_up = getattr(model, "warm_up", None)
    if not callable(warm_up):
        return  # a test double without onnxruntime state
    started = time.perf_counter()
    warm_up(batch_size)
    logger.info(
        "%s warmed up in %.0f ms (%s, batch %d)", label, (time.perf_counter() - started) * 1000.0,
        getattr(model, "runtime", {}), batch_size,
    )


async def _shutdown_step(label: str, step: Callable[[], Any]) -> None:
    """Run one shutdown step; a failure is logged and never stops the steps after it (closes Step 5A L3)."""
    try:
        result = step()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # noqa: BLE001  every later shutdown step must still run
        logger.error("shutdown step %s failed: %s", label, type(exc).__name__)


def _shutdown_sink(sink: Any, *, owned: bool) -> None:
    flush = getattr(sink, "flush", None)
    try:
        if callable(flush):
            flush(timeout=SHUTDOWN_FLUSH_TIMEOUT_S)
    except Exception:  # noqa: BLE001  still close below; the error is reported, not hidden
        logger.exception("telemetry flush failed during shutdown")
    if owned:
        sink.close(timeout=SHUTDOWN_FLUSH_TIMEOUT_S)


def create_app(
    settings: Settings | None = None,
    telemetry_sink: TelemetrySink | None = None,
    *,
    tokenizers: Sequence[TokenizerLimit] = (),
    upstream: GroqClient | None = None,
    l4: L4EgressScanner | None = None,
    extra_layers: Sequence[IngressLayer] = (),
    embedder: Embedder | None = None,
    classifier: Classifier | None = None,
    store: ThreatMemoryStore | None = None,
    pool: BoundedLayerPool | None = None,
    output_sanitizer: OutputSanitizer | None = None,
    rate_limiter: TokenBucketLimiter | None = None,
    context_sanitizer: ContextSanitizer | None = None,
) -> FastAPI:
    """Build the gateway. `tokenizers` adds tokenizer limits for IP-2 sub-window splitting to the layers' own.

    `output_sanitizer` and `rate_limiter` replace the built IP-10 sanitizer and
    TM-R7 limiter (tests inject a failing sanitizer or a limiter on a fake
    clock); they are used only when `ENABLE_OUTPUT_SANITIZER` and
    `ENABLE_RATE_LIMITING` are true, so the flags stay authoritative.
    `context_sanitizer` replaces the TM-S1 to TM-S5 sanitizer built from
    `CONTEXT_DEFENSE_VARIANT` (tests inject a failing one); its variant, mode
    objective id, `spotlighting_only` flag and HMAC secret must match the
    settings (`CONTEXT_DEFENSE_VARIANT`, `GATEWAY_MODE`, `OBJECTIVE_ID`,
    `CONTEXT_SPOTLIGHTING_ONLY`, `HMAC_SECRET`).
    """
    resolved = settings if settings is not None else load_settings()
    if not isinstance(resolved, Settings):
        raise TypeError("settings must be an app.config.Settings instance")
    if telemetry_sink is not None and not isinstance(telemetry_sink, TelemetrySink):
        raise TypeError("telemetry_sink must implement contracts.TelemetrySink")
    if embedder is not None:  # Step 5E.1 N-5: injected models cannot bypass the precision and batch-size guards
        check_injected_runtime(resolved, embedder, role="embedder")
    if classifier is not None:
        check_injected_runtime(resolved, classifier, role="classifier")
    calls_target = resolved.GATEWAY_MODE != "shadow_ingress_only"  # IP-4: zero Groq calls in that tier
    if calls_target and upstream is None and resolved.UPSTREAM_MODE == "groq" and not resolved.GROQ_API_KEY.strip():
        raise ValueError("UPSTREAM_MODE=groq requires GROQ_API_KEY (§2.7 startup model check)")
    # Step 5E.4: defense in depth behind `Settings` (a model built without validation still cannot run the arm).
    if resolved.CONTEXT_SPOTLIGHTING_ONLY and resolved.GATEWAY_MODE != "eval":
        raise ValueError("CONTEXT_SPOTLIGHTING_ONLY=true is an eval-only E5 / H5 ablation and is refused outside eval mode")
    if context_sanitizer is not None:
        for field, setting, injected, configured in (
            ("variant", "CONTEXT_DEFENSE_VARIANT", context_sanitizer.variant, resolved.CONTEXT_DEFENSE_VARIANT),
            ("mode", "GATEWAY_MODE", context_sanitizer.mode, resolved.GATEWAY_MODE),
            ("objective_id", "OBJECTIVE_ID", context_sanitizer.objective_id, resolved.OBJECTIVE_ID),
            # Step 5E.4 (E5 / H5 Option (a)): a screening arm that differs from the setting is refused, never run.
            (
                "spotlighting_only", "CONTEXT_SPOTLIGHTING_ONLY",
                context_sanitizer.spotlighting_only, resolved.CONTEXT_SPOTLIGHTING_ONLY,
            ),
        ):
            if injected != configured:
                raise ValueError(f"context_sanitizer.{field} must equal {setting}")
        # Step 5D.2 nit 4: the nonce and datamark seed derive from this secret, so it must be the configured one
        # (compared in constant time; the message never carries either value).
        if not hmac.compare_digest(context_sanitizer._secret.encode("utf-8"), resolved.HMAC_SECRET.encode("utf-8")):
            raise ValueError("context_sanitizer secret must equal HMAC_SECRET")
    # TM-S1 to TM-S5: built (and its variant and mode validated) when the factory runs, not on the first request.
    built_context_sanitizer = context_sanitizer or ContextSanitizer.from_settings(resolved)
    extra_names = {layer.name for layer in extra_layers}
    needs_x3 = l4 is None and (resolved.EGRESS_VARIANT == "X3" or resolved.GATEWAY_MODE == "shadow_full_e2e")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = telemetry_sink is None
        sink = SQLiteTelemetrySink(resolved.LOG_DB_PATH) if owned else telemetry_sink
        app.state.telemetry = sink
        cache: VerdictCache | None = None
        client = upstream
        models: _Models | None = None
        layer_pool = pool if pool is not None else BoundedLayerPool(resolved.LAYER_POOL_WORKERS, resolved.LAYER_POOL_QUEUE_LIMIT)
        try:
            if resolved.CACHE_ENABLED:
                cache = VerdictCache(resolved.CACHE_DB_PATH, writes_enabled=resolved.CACHE_WRITES_ENABLED)
                await asyncio.to_thread(cache.open)
            models = await asyncio.to_thread(
                _build_models, resolved, extra_names, embedder=embedder, classifier=classifier, store=store, needs_x3=needs_x3
            )
            layers = default_ingress_layers(L1RegexLayer(), [*models.layers, *extra_layers])
            inspection_config = InspectionConfig(
                max_decoded_chars=resolved.MAX_PROMPT_CHARS,
                max_windows_per_view=resolved.MAX_WINDOWS_PER_VIEW,
                tokenizers=_merge_tokenizers(tokenizers, layers),
            )
            app.state.inspection_config = inspection_config
            if l4 is not None:
                scanner = l4
            else:
                x3_embedder = models.embedder if needs_x3 else None
                scanner = await asyncio.to_thread(
                    lambda: L4EgressScanner(
                        embedder=x3_embedder,
                        similarity_threshold=resolved.X3_SIMILARITY_THRESHOLD,
                        ngram_threshold=resolved.X3_NGRAM_OVERLAP_THRESHOLD,
                        ngram_size=resolved.X3_NGRAM_SIZE,
                    )
                )
            await asyncio.to_thread(_warm_up_layers, layers, inspection_config)
            if calls_target and client is None and resolved.UPSTREAM_MODE == "groq":
                client = build_groq_client(resolved)
            if calls_target and client is not None:
                await client.verify_models([resolved.TARGET_MODEL, *resolved.PROBE_CANDIDATES])
            prompt = build_system_prompt(
                secret=resolved.HMAC_SECRET, objective_id=resolved.OBJECTIVE_ID, mode=resolved.GATEWAY_MODE
            )
            register = getattr(scanner, "register_reference", None)
            if callable(register):
                await asyncio.to_thread(register, prompt.manifest.manifest_id, prompt.system_prompt)
            sanitizer = None
            if resolved.ENABLE_OUTPUT_SANITIZER:  # IP-10; refused in eval and both shadow tiers by app.config
                sanitizer = output_sanitizer if output_sanitizer is not None else OutputSanitizer(
                    mode=resolved.OUTPUT_SANITIZER_MODE, image_allowlist=resolved.OUTPUT_IMAGE_ALLOWLIST
                )
            app.state.runtime = GatewayRuntime(
                settings=resolved,
                inspection_config=inspection_config,
                layers=layers,
                l4=scanner,
                prompt=prompt,
                cache=cache,
                upstream=client if calls_target else None,
                pool=layer_pool,
                output_sanitizer=sanitizer,
                context_sanitizer=built_context_sanitizer,
            )
            logger.info(
                "gateway started: mode=%s upstream=%s egress=%s layers=%s pool=%d+%d rate_limit=%s output_sanitizer=%s "
                "context=%s/%s",
                resolved.GATEWAY_MODE, client.model if client is not None and calls_target else "none",
                resolved.EGRESS_VARIANT, ",".join(layer.name for layer in layers if layer.enabled), layer_pool.workers,
                layer_pool.queue_limit,
                f"{resolved.RATE_LIMIT_RPM}rpm/{resolved.RATE_LIMIT_KEY}" if resolved.ENABLE_RATE_LIMITING else "off",
                f"{sanitizer.version}/{sanitizer.mode}" if sanitizer is not None else "off",
                built_context_sanitizer.version, built_context_sanitizer.variant,
            )
            yield
        finally:
            app.state.runtime = None
            app.state.telemetry = None
            if client is not None:
                await _shutdown_step("upstream client", client.aclose)
            if cache is not None:
                await _shutdown_step("cache", lambda: asyncio.to_thread(cache.close, SHUTDOWN_FLUSH_TIMEOUT_S))
            await _shutdown_step("layer pool", lambda: layer_pool.close(wait=True))
            if models is not None and models.owns_store and models.store is not None:
                await _shutdown_step("L2 store", models.store.close)
            await _shutdown_step("telemetry", lambda: _shutdown_sink(sink, owned=owned))
            logger.info("gateway stopped")

    # redirect_slashes=False: `/v1/chat/` gets the uniform 503, never a 307 redirect (TM-R6).
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.settings = resolved
    app.state.inspection_config = None
    app.state.telemetry = None
    app.state.runtime = None
    app.state.rate_limiter = None

    install_exception_handlers(app, lambda request, blocked_by: record_refusal(request.app, request.scope, blocked_by))
    app.include_router(router)

    def on_refusal(scope: Any, blocked_by: str) -> None:
        record_refusal(app, scope, blocked_by)

    def on_rate_limit(scope: Any, key_kind: str, client_key_hash: str) -> None:
        record_rate_limit(app, scope, key_kind=key_kind, client_key_hash=client_key_hash, rate_limit_rpm=resolved.RATE_LIMIT_RPM)

    # add_middleware inserts at the front, so the last call is the outermost layer.
    app.add_middleware(BodyCapMiddleware, max_body_bytes=resolved.MAX_REQUEST_BODY_BYTES, on_refusal=on_refusal)
    app.add_middleware(FailClosedMiddleware, on_refusal=on_refusal)
    if resolved.ENABLE_RATE_LIMITING:  # TM-R7: outermost, before the body cap and any parsing
        limiter = rate_limiter if rate_limiter is not None else TokenBucketLimiter(
            resolved.RATE_LIMIT_RPM, max_clients=resolved.RATE_LIMIT_MAX_CLIENTS
        )
        app.state.rate_limiter = limiter
        app.add_middleware(
            RateLimitMiddleware, limiter=limiter, key_mode=resolved.RATE_LIMIT_KEY,
            session_header=resolved.RATE_LIMIT_SESSION_HEADER, on_rate_limit=on_rate_limit, on_refusal=on_refusal,
        )
    return app
