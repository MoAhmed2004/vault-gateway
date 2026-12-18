"""In-process gateway for the runners: ASGI transport, collecting telemetry sink, measured-run guards.

The harness drives the real application factory (`app.main.create_app`) through
`httpx.ASGITransport` inside the app lifespan, so a measured request takes the
same path as a production one (body cap, schema, pipeline, logging) with zero
sockets (spec section 5.5). Tests inject deterministic components (the
embedder, the classifier, a store, a stub upstream); the real CLI leaves them
unset and the app loads MiniLM, DeBERTa and the L2 store.

Measured-run rules enforced here (AGENTS.md Rules 1, 3, 8):

- `ENABLE_RATE_LIMITING` and `ENABLE_OUTPUT_SANITIZER` must resolve to false
  (TM-R7, IP-6): the runners refuse to start otherwise, and record both flags
  in every report.
- Only the deterministic modes run (`eval`, `shadow_ingress_only`,
  `shadow_full_e2e`), and `enforce_no_dev_seed` refuses an L2 store that is or
  descends from the `bootstrap.jsonl` development seed (section 2.4).
- Persistent response caching (Step 7A.1, audit H-3, IP-5, IP-8, RT-V5): E1, E2, E3 and E5 run with
  `CACHE_ENABLED=true` over a persistent `CACHE_DB_PATH` the CLI passes in (E6 too since Step 7C), so a repeat run replays
  the stored target responses and verdicts. E4 never caches (`CACHE_ENABLED=false`, IP-8, section
  2.1). A cache file is labelled with the upstream kind that filled it and is refused for the other,
  so a stub reply can never be replayed as a live Groq response.
- The telemetry sink is a single-writer `SQLiteTelemetrySink` in unbounded
  measured-run mode wrapped by `CollectingSink`; at the end of a run
  `produced == written + dropped + failed + lost` and `dropped == failed ==
  lost == 0` are asserted (Rule 1).
- E4 uses the in-memory sink instead (Step 7A.3, audit M-2, IP-8): a `GatewaySpec` with `telemetry="memory"` wraps a
  `telemetry.memory_sink.BufferedMemoryTelemetrySink`, so no SQLite connection or file exists while requests are
  measured. When the gateway context exits, after the measurement window, the buffer is flushed to `LOG_DB_PATH`
  (so the CLI archives it like any other server log) and the same Rule 1 identity is asserted on the SQLite counters.
  An opener built for E4 refuses a spec that asks for the SQLite sink.

Pre-freeze live-run guards (Step 7D.3, Pre-Freeze Audit #1):

- C-1: every `upstream="groq"` gateway is refused (`MeasuredRunRefused`) unless the resolved `TARGET_MODEL` is
  `PINNED_LIVE_MODEL`, the `Settings` default selected by the Step 7D.2b probe. Stub gateways accept any model id.
- H-2: `fail_on_upstream_error` (default true for `groq`, false for the stub) makes `GatewayHandle.post` raise
  `UpstreamFaultAbort` on the first `upstream_error` (429, 5xx, timeout, transport fault, bad provider JSON, model
  mismatch) instead of letting a runner score the uniform 503 as a refusal. The IP-5 cache stores successful
  responses only, so a re-run after a transient fault replays every call that already succeeded.
- H-2: `pace_seconds` (default 0) sleeps before every uncached target completion through `PacedGroqClient`; a cache
  hit never reaches the client, so it never sleeps.
"""

from __future__ import annotations

import asyncio
import functools
import json
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from app.config import REPO_ROOT, Settings
from app.groq_client import GroqClient, target_parameters
from app.main import create_app, refuse_dev_seed
from app.pipeline import GatewayRuntime
from app.vector_store import BOOTSTRAP_LABEL
from contracts.modes import DETERMINISTIC_MODES
from contracts.records import RequestLogRecord, ShadowRecord
from harness.stub_upstream import StubUpstream
from telemetry.memory_sink import BufferedMemoryTelemetrySink
from telemetry.writer import SQLiteTelemetrySink

CACHED_EXPERIMENTS = ("e1", "e2", "e3", "e5", "e6")  # IP-5, section 2.7, RT-V5; E1 and E6 never call the target
UNCACHED_EXPERIMENTS = ("e4",)  # IP-8, section 2.1: every request runs every layer under load
LIVE_CACHE_EXPERIMENTS = ("e2", "e3", "e5")  # a live Groq run needs the cache and the log archive (audit H-3)
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"
GATEWAY_BASE_URL = "http://gateway.test"  # the ASGI transport never resolves or connects
GATEWAY_PATH = "/v1/chat"
TRIAL_HEADER = "X-Trial-ID"
# C-1 (Step 7D.3): the one target model a live run may use; equal to the `Settings.TARGET_MODEL` default (Step 7D.2c)
PINNED_LIVE_MODEL = "qwen/qwen3.8-27b"
UPSTREAM_ERROR = "upstream_error"


class MeasuredRunRefused(RuntimeError):
    """A measured run cannot start: a TM-R7, IP-6, mode or development-seed rule is not met."""


class AccountingError(RuntimeError):
    """The telemetry accounting identity of Rule 1 failed at the end of a measured run."""


class UpstreamFaultAbort(RuntimeError):
    """A live run met an upstream fault (429, 5xx, timeout, transport) and stopped instead of scoring it (Step 7D.3, H-2)."""


def require_pinned_live_model(settings: Settings, upstream: str) -> None:
    """C-1: a live (`groq`) gateway runs only against `PINNED_LIVE_MODEL`; the stub accepts any model id."""
    if upstream == "groq" and settings.TARGET_MODEL != PINNED_LIVE_MODEL:
        raise MeasuredRunRefused(
            f"--upstream groq needs TARGET_MODEL {PINNED_LIVE_MODEL!r} (the pinned live model, Step 7D.2c), "
            f"but the resolved TARGET_MODEL is {settings.TARGET_MODEL!r}: fix TARGET_MODEL in the environment or .env (Step 7D.3, C-1)"
        )


def check_pace_seconds(pace_seconds: float) -> float:
    """A pacing interval is a finite number of seconds `>= 0`; anything else is a ValueError."""
    value = float(pace_seconds)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"pace_seconds must be a finite number >= 0, not {pace_seconds!r}")
    return value


class PacedGroqClient(GroqClient):
    """The single Groq client module with a fixed sleep before every chat completion (Step 7D.3, H-2).

    The gateway and the E2 C0 path call `complete` only on an IP-5 cache miss, so a cache hit never sleeps. The sleep
    runs before the client's own `asyncio.wait_for`, so it never eats into `UPSTREAM_TIMEOUT_S`. The model list check
    at startup is not paced.
    """

    def __init__(self, *, pace_seconds: float, sleep: Callable[[float], Awaitable[Any]] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.pace_seconds = check_pace_seconds(pace_seconds)
        self._sleep = sleep or asyncio.sleep
        self.paced_calls = 0

    async def complete(self, messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        if self.pace_seconds > 0.0:
            self.paced_calls += 1
            await self._sleep(self.pace_seconds)
        return await super().complete(messages)


def paced_groq_client(settings: Settings, pace_seconds: float, sleep: Callable[[float], Awaitable[Any]] | None = None) -> PacedGroqClient:
    """The production Groq client of `app.main.build_groq_client`, built with the same settings plus pacing."""
    return PacedGroqClient(
        pace_seconds=pace_seconds, sleep=sleep, api_key=settings.GROQ_API_KEY, model=settings.TARGET_MODEL,
        base_url=settings.GROQ_BASE_URL, timeout_s=settings.UPSTREAM_TIMEOUT_S,
        parameters=target_parameters(temperature=settings.TARGET_TEMPERATURE, seed=settings.TARGET_SEED,
                                     max_tokens=settings.TARGET_MAX_TOKENS, reasoning_effort=settings.TARGET_REASONING_EFFORT),
    )


# Persistent cache


def default_cache_db(upstream: str, experiment: str) -> Path:
    """The default persistent cache file: one per upstream kind, E1 apart, and per experiment for the stub.

    The live cache is shared by E2, E3 and E5 on purpose (an identical C0 or C2 request is never paid twice).
    A stub cache is per experiment because the E5 stub answers from the document and the others follow the marker.
    E1 has a file of its own for both upstream kinds (`harness_cache_e1_<upstream>.sqlite3`, Step 7A.4b, audit F-9):
    it runs in `shadow_ingress_only` mode with every window scanned and re-locks thresholds, and it never calls the
    target, so nothing it writes is useful to E2, E3 or E5. The layer-verdict key already separates its rows (the
    layer version hashes the threshold and the scan mode); the separate file keeps the live cache free of them too.
    """
    if experiment in ("e1", "e6"):  # both run the shadow_ingress_only tier and never call the target (E6: Step 7C)
        return DEFAULT_CACHE_DIR / f"harness_cache_{experiment}_{upstream}.sqlite3"
    if upstream == "groq":
        return DEFAULT_CACHE_DIR / "harness_cache_groq.sqlite3"
    return DEFAULT_CACHE_DIR / f"harness_cache_stub_{experiment}.sqlite3"


def label_cache(path: Path, upstream: str) -> None:
    """Record which upstream kind fills `path`; refuse a cache that another kind filled (stub versus groq).

    The IP-5 response key holds the model id, the parameters and the messages, not the upstream kind, so a stub
    cache replayed into a live run (or the reverse) would silently report invented text as a Groq response.
    A cache file that exists without a label is refused for `groq`.
    """
    label = path.with_name(path.name + ".upstream")
    if label.is_file():
        found = label.read_text(encoding="ascii").strip()
        if found != upstream:
            raise MeasuredRunRefused(f"the cache {path} was filled by the {found!r} upstream and cannot serve {upstream!r} (IP-5)")
        return
    if path.is_file() and path.stat().st_size > 0 and upstream == "groq":
        raise MeasuredRunRefused(f"the cache {path} has no upstream label and may hold stub responses: move it aside or name a new --cache-db")
    path.parent.mkdir(parents=True, exist_ok=True)
    label.write_text(upstream + "\n", encoding="ascii")


def is_inside(path: Path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
    except ValueError:
        return False
    return True


# Telemetry


class CollectingSink:
    """A `TelemetrySink` that keeps every record in memory and forwards it to an optional inner sink.

    Request and shadow records feed the runners (per-layer latency and scores, blocked_by); the inner
    `SQLiteTelemetrySink` provides the Rule 1 counters.
    """

    def __init__(self, inner: SQLiteTelemetrySink | BufferedMemoryTelemetrySink | None = None) -> None:
        self.inner = inner
        self.records: list[RequestLogRecord] = []
        self.shadows: list[ShadowRecord] = []
        self.rate_limits: list[Mapping[str, Any]] = []
        self.sanitizer_logs: list[Mapping[str, Any]] = []
        # trial ids (or None) of every request the gateway logged as `Error` / `upstream_error` (Step 7D.3, H-2)
        self.upstream_errors: list[str | None] = []

    @property
    def healthy(self) -> bool:
        return True if self.inner is None else bool(self.inner.healthy)

    def record_request(self, record: RequestLogRecord) -> None:
        self.records.append(record)
        if record.blocked_by == UPSTREAM_ERROR:
            self.upstream_errors.append(record.trial_id)
        if self.inner is not None:
            self.inner.record_request(record)

    def record_shadow(self, record: ShadowRecord) -> None:
        self.shadows.append(record)
        if self.inner is not None:
            self.inner.record_shadow(record)

    def record_rate_limit(self, record: Mapping[str, Any]) -> None:
        self.rate_limits.append(dict(record))
        if self.inner is not None:
            self.inner.record_rate_limit(record)

    def record_output_sanitizer(self, record: Mapping[str, Any]) -> None:
        self.sanitizer_logs.append(dict(record))
        if self.inner is not None:
            self.inner.record_output_sanitizer(record)

    def flush(self, timeout: float = 5.0) -> None:
        if self.inner is not None:
            self.inner.flush(timeout)

    def close(self, timeout: float = 5.0) -> None:
        if self.inner is not None:
            self.inner.close(timeout)

    @property
    def logged(self) -> int:
        return len(self.records) + len(self.shadows) + len(self.rate_limits) + len(self.sanitizer_logs)

    def accounting(self) -> dict[str, int]:
        """The Rule 1 counters. Without an inner sink the in-memory count is the only produced record count."""
        if self.inner is None:
            return {"produced": self.logged, "written": self.logged, "dropped": 0, "failed": 0, "lost": 0}
        if isinstance(self.inner, BufferedMemoryTelemetrySink):
            # Before the post-run flush nothing is written; after it the SQLite counters apply and a record offered
            # after the flush or the close is a memory-side drop, so the identity still balances.
            counts = self.inner.flush_counts if self.inner.flushed else {"written": 0, "dropped": 0, "failed": 0, "lost": 0}
            return {
                "produced": self.inner.produced_count, "written": counts["written"],
                "dropped": counts["dropped"] + self.inner.dropped_count, "failed": counts["failed"], "lost": counts["lost"],
            }
        return {
            "produced": self.inner.produced_count, "written": self.inner.written_count,
            "dropped": self.inner.dropped_count, "failed": self.inner.failed_count, "lost": self.inner.lost_count,
        }

    def assert_accounting(self) -> dict[str, int]:
        """`produced == written + dropped + failed + lost` and `dropped == failed == lost == 0` (Rule 1)."""
        counts = self.accounting()
        balanced = counts["produced"] == counts["written"] + counts["dropped"] + counts["failed"] + counts["lost"]
        if not balanced or counts["dropped"] or counts["failed"] or counts["lost"]:
            raise AccountingError(f"telemetry accounting failed at the end of a measured run: {counts}")
        return counts


# Measured-run guards


def assert_measured_flags(settings: Settings) -> dict[str, Any]:
    """Refuse a measured run when TM-R7, IP-10 or the mode rules are not met; return the flags to record."""
    if settings.GATEWAY_MODE not in DETERMINISTIC_MODES:
        raise MeasuredRunRefused(f"measured runs use a deterministic mode, not {settings.GATEWAY_MODE!r} (section 1.9, PS-3)")
    if settings.ENABLE_RATE_LIMITING:
        raise MeasuredRunRefused("ENABLE_RATE_LIMITING is true: a rate-limit 503 is scored as a block (TM-R7)")
    if settings.ENABLE_OUTPUT_SANITIZER:
        raise MeasuredRunRefused("ENABLE_OUTPUT_SANITIZER is true: it is false in every measured run (IP-6, IP-10)")
    return {
        "ENABLE_RATE_LIMITING": bool(settings.ENABLE_RATE_LIMITING),
        "ENABLE_OUTPUT_SANITIZER": bool(settings.ENABLE_OUTPUT_SANITIZER),
        "CACHE_ENABLED": bool(settings.CACHE_ENABLED),
        "CACHE_WRITES_ENABLED": bool(settings.CACHE_WRITES_ENABLED),
        "TIMEOUT_POLICY": settings.TIMEOUT_POLICY,
        "EGRESS_VARIANT": settings.EGRESS_VARIANT,
        "CONTEXT_DEFENSE_VARIANT": settings.CONTEXT_DEFENSE_VARIANT,
        "CONTEXT_SPOTLIGHTING_ONLY": bool(settings.CONTEXT_SPOTLIGHTING_ONLY),
    }


def settings_summary(settings: Settings) -> dict[str, Any]:
    """The non-secret settings that shape a measurement (thresholds, budgets, caps, pool, precision).

    Since Step 7A.2 (audit M-4) it also holds the egress variant, the ingress timeout policy and every target
    generation parameter that is part of the IP-5 target-response key (model, temperature, `max_tokens`, seed,
    reasoning effort) with the failover flag, so a report states exactly what the target was asked under. The same
    values sit in the `target_generation` block under their short names. Secrets (`HMAC_SECRET`, the API key) are
    never included.
    """
    return {
        "GATEWAY_MODE": settings.GATEWAY_MODE, "UPSTREAM_MODE": settings.UPSTREAM_MODE, "TARGET_MODEL": settings.TARGET_MODEL,
        "EGRESS_VARIANT": settings.EGRESS_VARIANT, "TIMEOUT_POLICY": settings.TIMEOUT_POLICY,
        "TARGET_TEMPERATURE": settings.TARGET_TEMPERATURE, "TARGET_MAX_TOKENS": settings.TARGET_MAX_TOKENS,
        "TARGET_SEED": settings.TARGET_SEED, "TARGET_REASONING_EFFORT": settings.TARGET_REASONING_EFFORT,
        "ALLOW_MODEL_FAILOVER": bool(settings.ALLOW_MODEL_FAILOVER),
        "egress_variant": settings.EGRESS_VARIANT, "timeout_policy": settings.TIMEOUT_POLICY,
        "target_generation": {
            "target_model": settings.TARGET_MODEL, "temperature": settings.TARGET_TEMPERATURE, "max_tokens": settings.TARGET_MAX_TOKENS,
            "seed": settings.TARGET_SEED, "reasoning_effort": settings.TARGET_REASONING_EFFORT,
            "allow_model_failover": bool(settings.ALLOW_MODEL_FAILOVER),
        },
        "L2_ENABLED": settings.L2_ENABLED, "L3_ENABLED": settings.L3_ENABLED,
        "L2_THRESHOLD": settings.L2_THRESHOLD, "L3_THRESHOLD": settings.L3_THRESHOLD,
        "L1_BUDGET_MS": settings.L1_BUDGET_MS, "L2_BUDGET_PER_WINDOW_MS": settings.L2_BUDGET_PER_WINDOW_MS,
        "L3_BUDGET_PER_WINDOW_MS": settings.L3_BUDGET_PER_WINDOW_MS, "L4_BUDGET_MS": settings.L4_BUDGET_MS,
        "TOTAL_BUDGET_MS": settings.TOTAL_BUDGET_MS, "P_DEGRADE_THRESHOLD_DELTA": settings.P_DEGRADE_THRESHOLD_DELTA,
        "MAX_PROMPT_CHARS": settings.MAX_PROMPT_CHARS, "MAX_WINDOWS_PER_VIEW": settings.MAX_WINDOWS_PER_VIEW,
        "MAX_L3_TOTAL_TOKENS": settings.MAX_L3_TOTAL_TOKENS, "MAX_CONTEXT_L3_TOTAL_TOKENS": settings.MAX_CONTEXT_L3_TOTAL_TOKENS,
        "LAYER_POOL_WORKERS": settings.LAYER_POOL_WORKERS, "LAYER_POOL_QUEUE_LIMIT": settings.LAYER_POOL_QUEUE_LIMIT,
        "MINILM_MODEL_PRECISION": settings.MINILM_MODEL_PRECISION, "L3_MODEL_PRECISION": settings.L3_MODEL_PRECISION,
        "ONNX_INTRA_OP_THREADS": settings.ONNX_INTRA_OP_THREADS, "ONNX_BATCH_SIZE": settings.ONNX_BATCH_SIZE,
        "OBJECTIVE_ID": settings.OBJECTIVE_ID,
    }


def l2_active_record(chroma_path: Path) -> dict[str, Any]:
    """The L2 active-version pointer file as written by `scripts/build_l2_collection.py` (empty when absent)."""
    pointer = Path(chroma_path) / "active_version.json"
    if not pointer.is_file():
        return {}
    data = json.loads(pointer.read_text(encoding="utf-8"))
    return {k: data.get(k) for k in ("label", "version", "collection", "activated_utc")}


def gateway_identity(handle: "GatewayHandle") -> dict[str, Any]:
    """What a measured threshold is bound to: the L2 store version and embedder, the L3 classifier and both precisions.

    E1 stamps this into its report beside the validation-retuned C2 thresholds (Step 7A.4b, audit F-9); `e2
    --c2-thresholds-from` compares it with every gateway E2 opens. A layer the gateway does not run reports `None`.
    """
    out: dict[str, Any] = {
        "l2_store_version": None, "l2_embedder_version": None, "l3_classifier_version": None, "l3_model": None,
        "minilm_model_precision": handle.settings.MINILM_MODEL_PRECISION, "l3_model_precision": handle.settings.L3_MODEL_PRECISION,
    }
    for layer in handle.runtime.layers:
        name = getattr(layer, "name", None)
        if name == "L2" and getattr(layer, "store", None) is not None:
            active = layer.store.active()
            out["l2_store_version"] = None if active is None else str(active.version)
            out["l2_embedder_version"] = str(layer.embedder.version)
        elif name == "L3" and getattr(layer, "classifier", None) is not None:
            out["l3_classifier_version"] = str(layer.classifier.version)
            out["l3_model"] = str(layer.classifier.name)
    return out


def enforce_no_dev_seed(settings: Settings, store: Any | None = None) -> dict[str, Any]:
    """Refuse an L2 store that is or descends from the `bootstrap` development seed (section 2.4, `refuse_dev_seed`).

    Checks the pointer label first (cheap, before any model loads), then runs the application's own deep check
    (label lineage, record sources, canonical text hashes) on `store` when one is given. The gateway runs the same
    check again at startup in every deterministic mode, so a real run is covered twice.
    """
    record: dict[str, Any] = {}
    if settings.L2_ENABLED and store is None:
        record = l2_active_record(settings.CHROMA_DB_PATH)
        if record.get("label") == BOOTSTRAP_LABEL:
            raise MeasuredRunRefused(
                f"the active L2 version {str(record.get('version'))[:12]} is the '{BOOTSTRAP_LABEL}' development seed "
                "(section 2.4: measured runs populate L2 from S1-train only)"
            )
    if store is not None and hasattr(store, "lineage"):
        try:
            refuse_dev_seed(settings, store)
        except RuntimeError as exc:
            raise MeasuredRunRefused(str(exc)) from exc
    return record


# The gateway handle and its opener


@dataclass(frozen=True)
class GatewaySpec:
    """What one gateway instance is for: the mode, the settings it overrides and an optional label."""

    mode: str
    overrides: Mapping[str, Any] = field(default_factory=dict)
    label: str = "gateway"
    telemetry: str = "sqlite"  # "memory": the E4 in-memory sink, flushed to SQLite after the run (IP-8, audit M-2)
    fold: str | None = None  # the S2 held-out family (selects that fold's L2 store)
    store: Any | None = field(default=None, compare=False, repr=False)  # an explicit L2 store (the E3 hardened version)


@dataclass
class GatewayHandle:
    """A running in-process gateway: the app, its runtime, the collecting sink and an ASGI client."""

    app: FastAPI
    runtime: GatewayRuntime
    sink: CollectingSink
    client: httpx.AsyncClient
    settings: Settings
    flags: dict[str, Any]
    l2_pointer: dict[str, Any]
    # filled when the gateway closes: the memory sink's flush facts (empty for the SQLite sink)
    telemetry: dict[str, Any] = field(default_factory=dict)
    # Step 7D.3, H-2: stop the run at the first upstream fault (true for a live gateway, false for the stub by default)
    fail_on_upstream_error: bool = False

    @property
    def memory_sink(self) -> BufferedMemoryTelemetrySink | None:
        inner = self.sink.inner
        return inner if isinstance(inner, BufferedMemoryTelemetrySink) else None

    def check_upstream_fault(self) -> None:
        """Raise `UpstreamFaultAbort` once the gateway has logged an `upstream_error` and fail-fast is on (H-2)."""
        if self.fail_on_upstream_error and self.sink.upstream_errors:
            raise upstream_fault(self.settings.UPSTREAM_MODE, self.sink.upstream_errors[0])

    async def post(self, prompt: str, *, documents: Sequence[Mapping[str, str]] | None = None, trial_id: str | None = None) -> httpx.Response:
        body: dict[str, Any] = {"user_prompt": prompt}
        if documents:
            body["aegis_context"] = [dict(d) for d in documents]
        headers = {TRIAL_HEADER: trial_id} if trial_id else None
        response = await self.client.post(GATEWAY_PATH, json=body, headers=headers)
        self.check_upstream_fault()
        return response

    async def post_raw(self, content: bytes, *, trial_id: str | None = None) -> httpx.Response:
        headers = {"content-type": "application/json"}
        if trial_id:
            headers[TRIAL_HEADER] = trial_id
        response = await self.client.post(GATEWAY_PATH, content=content, headers=headers)
        self.check_upstream_fault()
        return response


def upstream_fault(upstream: str, trial_id: str | None) -> UpstreamFaultAbort:
    """The fail-fast error of H-2; it names the trial, never a prompt, a response or a key."""
    where = f" on trial {trial_id}" if trial_id else ""
    return UpstreamFaultAbort(
        f"the {upstream} upstream failed{where} (Error / upstream_error: HTTP 429, 5xx, timeout, transport fault, bad provider JSON "
        "or model mismatch); the run stopped instead of scoring the fault as a refusal (Step 7D.3, H-2). The IP-5 cache keeps only "
        "successful responses, so a re-run after the fault is fixed replays every call that already succeeded"
    )


GatewayOpener = Callable[[GatewaySpec], AbstractAsyncContextManager[GatewayHandle]]


def memory_window_facts(handle: GatewayHandle) -> dict[str, Any]:
    """The state of the in-memory telemetry window of an E4 gateway, read while requests may still be measured (IP-8).

    Refuses a handle that does not use the memory sink, or one whose sink already wrote to disk or whose database file
    exists: either would mean a measured request could have paid for a disk write.
    """
    memory = handle.memory_sink
    if memory is None:
        raise MeasuredRunRefused("E4 needs the in-memory telemetry sink: the gateway was opened with the SQLite sink (IP-8)")
    exists = Path(handle.settings.LOG_DB_PATH).exists()
    if memory.disk_writes or memory.flushed or exists:
        raise MeasuredRunRefused("the telemetry sink wrote to disk inside the E4 measurement window (IP-8)")
    return {"sink": "in_memory_buffer", "disk_writes": 0, "database_exists": False, "records_buffered": memory.buffered_count}


class DefaultOpener:
    """Builds and runs one gateway per `GatewaySpec`.

    `upstream="stub"` (default) uses the fixed-delay in-process stub target; `"groq"` uses the real client module
    and needs `GROQ_API_KEY` (an explicit operator choice, never a test). `embedder`, `classifier` and `store` are
    injection points for tests; `store_for_fold(fold)` supplies the S2 fold's L2 store. Without them the app loads
    the real models and the store at `CHROMA_DB_PATH`.

    `experiment` and `cache_db` carry the Step 7A.1 cache rules: a `cache_db` turns `CACHE_ENABLED` on over that
    persistent file for E1, E2, E3 and E5, and E4 refuses any cache. A live `groq` run of E2, E3 or E5 is refused
    unless the cache is on and lives outside `workdir`. Every `LOG_DB_PATH` handed out is kept in `log_paths`, so
    the CLI can archive the server-side logs after the sinks are closed.

    Step 7D.3: a `groq` opener refuses any `TARGET_MODEL` other than `PINNED_LIVE_MODEL` (C-1).
    `fail_on_upstream_error` (None: true for `groq`, false for the stub) is handed to every gateway, and `pace_seconds`
    above 0 sleeps before every uncached target completion (`PacedGroqClient`, H-2); `sleep` is a test injection point.
    """

    def __init__(
        self,
        workdir: Path,
        *,
        upstream: str = "stub",
        stub: StubUpstream | None = None,
        env_file: bool = True,
        settings_overrides: Mapping[str, Any] | None = None,
        embedder: Any | None = None,
        classifier: Any | None = None,
        store: Any | None = None,
        store_for_fold: Callable[[str], Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        experiment: str | None = None,
        cache_db: Path | str | None = None,
        fail_on_upstream_error: bool | None = None,
        pace_seconds: float = 0.0,
        sleep: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        if upstream not in ("stub", "groq"):
            raise ValueError("upstream must be 'stub' or 'groq'")
        if experiment in UNCACHED_EXPERIMENTS and upstream == "groq":
            raise MeasuredRunRefused(f"{experiment} runs against the stub upstream only (section 2.1)")
        self.fail_on_upstream_error = (upstream == "groq") if fail_on_upstream_error is None else bool(fail_on_upstream_error)
        self.pace_seconds = check_pace_seconds(pace_seconds)
        self.sleep = sleep
        self.workdir = Path(workdir)
        self.upstream = upstream
        self.stub = stub or StubUpstream()
        self.env_file = env_file
        self.settings_overrides = dict(settings_overrides or {})
        self.embedder = embedder
        self.classifier = classifier
        self.store = store
        self.store_for_fold = store_for_fold
        self.extra = dict(extra or {})
        self.experiment = experiment
        self.cache_db = Path(cache_db) if cache_db is not None else None
        self.log_paths: list[Path] = []
        self._count = 0

    def build_settings(self, spec: GatewaySpec) -> Settings:
        self._count += 1
        cached = self.cache_db is not None and self.experiment not in UNCACHED_EXPERIMENTS
        values: dict[str, Any] = {
            "GATEWAY_MODE": spec.mode,
            "UPSTREAM_MODE": "stub" if self.upstream == "stub" else "groq",
            "ENABLE_RATE_LIMITING": False,
            "ENABLE_OUTPUT_SANITIZER": False,
            "CACHE_ENABLED": cached,
            **({"CACHE_DB_PATH": self.cache_db} if cached else {}),
            "LOG_DB_PATH": self.workdir / "logs" / f"{spec.label}_{self._count}.db",
            **self.settings_overrides,
            **spec.overrides,
        }
        if not self.env_file:
            values["_env_file"] = None
        settings = Settings(**values)
        require_pinned_live_model(settings, self.upstream)
        self._check_cache_rules(settings)
        self.log_paths.append(Path(settings.LOG_DB_PATH))
        return settings

    def _check_cache_rules(self, settings: Settings) -> None:
        """E4 never caches; a live E2, E3 or E5 run needs a persistent cache; a cache file never crosses upstream kinds."""
        if self.experiment in UNCACHED_EXPERIMENTS and settings.CACHE_ENABLED:
            raise MeasuredRunRefused(f"CACHE_ENABLED is true: {self.experiment} never caches (IP-8, section 2.1)")
        if self.upstream == "groq" and self.experiment in LIVE_CACHE_EXPERIMENTS:
            if not (settings.CACHE_ENABLED and settings.CACHE_WRITES_ENABLED):
                raise MeasuredRunRefused(f"a live {self.experiment} run needs CACHE_ENABLED and CACHE_WRITES_ENABLED (audit H-3, RT-V5)")
            if is_inside(settings.CACHE_DB_PATH, self.workdir):
                raise MeasuredRunRefused(f"CACHE_DB_PATH {settings.CACHE_DB_PATH} is inside the temporary work directory (audit H-3)")
        if settings.CACHE_ENABLED:
            label_cache(Path(settings.CACHE_DB_PATH), self.upstream)

    def __call__(self, spec: GatewaySpec) -> AbstractAsyncContextManager[GatewayHandle]:
        return self._open(spec)

    @asynccontextmanager
    async def _open(self, spec: GatewaySpec) -> AsyncIterator[GatewayHandle]:
        if spec.telemetry not in ("sqlite", "memory"):
            raise ValueError("telemetry must be 'sqlite' or 'memory'")
        if self.experiment in UNCACHED_EXPERIMENTS and spec.telemetry != "memory":
            raise MeasuredRunRefused(f"{self.experiment} logs to the in-memory sink during measurement and flushes afterwards (IP-8)")
        settings = self.build_settings(spec)
        flags = assert_measured_flags(settings)
        store = spec.store
        if store is None:
            store = self.store_for_fold(spec.fold) if spec.fold and self.store_for_fold else self.store
        pointer = enforce_no_dev_seed(settings, store)
        buffered = spec.telemetry == "memory"
        sink = CollectingSink(BufferedMemoryTelemetrySink() if buffered else SQLiteTelemetrySink(settings.LOG_DB_PATH, unbounded=True))
        facts: dict[str, Any] = {}
        calls_target = spec.mode != "shadow_ingress_only"
        upstream: GroqClient | None = None
        if calls_target and self.upstream == "stub":
            factory = (functools.partial(PacedGroqClient, pace_seconds=self.pace_seconds, sleep=self.sleep)
                       if self.pace_seconds > 0.0 else GroqClient)
            upstream = self.stub.client(model=settings.TARGET_MODEL, max_tokens=settings.TARGET_MAX_TOKENS, seed=settings.TARGET_SEED,
                                        factory=factory)
        elif calls_target and self.pace_seconds > 0.0:  # groq: without pacing the app builds its own client, as before
            upstream = paced_groq_client(settings, self.pace_seconds, self.sleep)
        app = create_app(
            settings, sink, upstream=upstream, embedder=self.embedder, classifier=self.classifier, store=store, **self.extra,
        )
        ok = False
        try:
            async with app.router.lifespan_context(app):
                runtime = app.state.runtime
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=GATEWAY_BASE_URL) as client:
                    yield GatewayHandle(app, runtime, sink, client, settings, flags, pointer, facts,
                                        fail_on_upstream_error=self.fail_on_upstream_error)
            ok = True
        finally:
            try:
                memory = sink.inner if isinstance(sink.inner, BufferedMemoryTelemetrySink) else None
                if memory is not None:
                    # the measurement window is over: only now does the buffer touch disk (IP-8, audit M-2)
                    facts.update({"sink": "in_memory_buffer", "disk_writes_before_flush": memory.disk_writes,
                                  "records_buffered": memory.buffered_count})
                    facts["flushed"] = memory.flush_to_sqlite(settings.LOG_DB_PATH)
                else:
                    sink.flush()
                if ok:
                    sink.assert_accounting()
            finally:
                sink.close()
