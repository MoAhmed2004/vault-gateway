"""Gateway configuration (§2.7, §3.9, PS-3, TM-S3, TM-R1, TM-R2, IP-8).

`Settings` reads process environment and an optional `.env` file. Nothing is
loaded at import time: callers build settings with `load_settings()` or, in
tests, with `Settings(_env_file=None, KEY=value, ...)`. Mode definitions are
imported from `contracts.modes` so importing `app.config` never loads `Faker`
or `phonenumbers`.

v3.3.3 flags (Step 5C): `ENABLE_RATE_LIMITING` (TM-R7) and
`ENABLE_OUTPUT_SANITIZER` (IP-10) default to None and are resolved by mode
during validation (rate limiting on in production and demo, the sanitizer on
in demo). Both are refused when true in `eval`, `shadow_ingress_only` and
`shadow_full_e2e`, so neither can touch a measured run, and the sanitizer is
also refused with `EGRESS_VARIANT=X0` [Project Decision, extends IP-10].
Step 5C.1 L-5 (TM-R7): with `UPSTREAM_MODE=stub` (the E4 and local load-rig
upstream) an unset `ENABLE_RATE_LIMITING` resolves to false in every mode,
and an explicit true is refused.

Step 5D (TM-S1 to TM-S5): `CONTEXT_DEFENSE_VARIANT` selects the E5 wrapping
of `aegis_context` documents (`app/sanitizer.py`), default D2 in every mode.
Production and demo accept only D2 and D3, the variants with a never-reused
randomized delimiter (TM-S3) [Project Decision, extends TM-S3, TM-S5].

Step 5E (TM-R2, IP-7): `MINILM_MODEL_PRECISION` and `L3_MODEL_PRECISION`
choose the FP32 or the offline INT8 graph, `ONNX_INTRA_OP_THREADS` the
onnxruntime intra-op threads per session and `ONNX_BATCH_SIZE` the windows per
session call. Startup refuses resolved `LAYER_POOL_WORKERS` times
`ONNX_INTRA_OP_THREADS` above the physical cores [Project Decision, extends
IP-7], and `ONNX_BATCH_SIZE` above 1 with either model in INT8 (dynamic INT8
scales activations per batch, so scores would depend on the batch).

Step 5E.1 (TM-R2 defaults, TM-R3 `P-degrade` kept as the default): L2 and L3
budgets are per unique window (`L2_BUDGET_PER_WINDOW_MS`,
`L3_BUDGET_PER_WINDOW_MS`, calibrated on this machine); `layer_budget_ms()`
and `total_budget_ms()` hold the formulas. The Step 5E names `L2_BUDGET_MS`
and `L3_BUDGET_MS` are refused when set.

Step 5E.2 (Tradeoff 1 option (b), TM-R1, IP-7, LLM10): `MAX_L3_TOTAL_TOKENS`
(default 6144, a positive integer) is the pre-inference admission cap on the
DeBERTa tokens of the prompt's unique L3 windows; see `app/pipeline.run_chat`.

Step 5E.3 (N-1, TM-S1, LLM10): the same admission runs on every `aegis_context`
document screening pass (`l3_token_admission` against `MAX_L3_TOTAL_TOKENS`),
and `MAX_CONTEXT_L3_TOTAL_TOKENS` (default 6144, a positive integer) caps the
total of one request's admitted document passes; see `app/pipeline._run_context`.

Step 5E.4 (E5 / H5 Option (a), TM-S1, TM-S2, TM-S5): `CONTEXT_SPOTLIGHTING_ONLY`
(default false) is the eval-only spotlighting-only ablation arm; every mode
except `eval` refuses true [Project Decision, extends TM-S1, TM-S2, TM-S5].
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from contracts.modes import DETERMINISTIC_MODES, GatewayMode
from contracts.paths import synced_folder_component

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DB_PATH = REPO_ROOT / "data" / "logs" / "vault.db"
DEFAULT_CACHE_DB_PATH = REPO_ROOT / "data" / "cache" / "vault_cache.db"
DEFAULT_CHROMA_DB_PATH = REPO_ROOT / "data" / "chroma_db"
DEFAULT_MINILM_MODEL_DIR = REPO_ROOT / "models" / "minilm"
DEFAULT_L3_MODEL_DIR = REPO_ROOT / "models" / "deberta"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SHADOW_MODES = frozenset({"shadow_ingress_only", "shadow_full_e2e"})
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")

DEFAULT_HMAC_SECRET = "vault_dev_secret_change_me"
MIN_HMAC_SECRET_CHARS = 16
DEFAULT_PROBE_CANDIDATES: tuple[str, ...] = (
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
)

GatewayModeName = GatewayMode
TimeoutPolicyName = Literal["P-open", "P-degrade", "P-closed"]
UpstreamModeName = Literal["groq", "ollama", "stub"]
EgressVariantName = Literal["X0", "X1", "X2", "X3"]
ReasoningEffortName = Literal["none", "low", "medium", "high"]
RateLimitKeyName = Literal["ip", "session"]
OutputSanitizerModeName = Literal["block", "neutralize"]
ContextDefenseVariantName = Literal["D0", "D1", "D2", "D3"]
ModelPrecisionName = Literal["fp32", "int8"]
# TM-S5 variants with a per-request randomized delimiter (TM-S3); the only ones production and demo accept.
RANDOMIZED_CONTEXT_VARIANTS: frozenset[str] = frozenset({"D2", "D3"})
# Step 5E.1: the Step 5E per-call budget names, declared only so a stale environment or `.env` is refused.
RETIRED_BUDGET_SETTINGS: dict[str, str] = {"L2_BUDGET_MS": "L2_BUDGET_PER_WINDOW_MS", "L3_BUDGET_MS": "L3_BUDGET_PER_WINDOW_MS"}

# Mode defaults for the two v3.3.3 flags when they are left unset (TM-R7, IP-10).
RATE_LIMIT_DEFAULT_ON: frozenset[str] = frozenset({"production", "demo"})
OUTPUT_SANITIZER_DEFAULT_ON: frozenset[str] = frozenset({"demo"})

PositiveInt = Annotated[int, Field(gt=0)]

_PLACEHOLDER_KEYS = frozenset({"changeme", "change_me", "placeholder", "todo", "xxx", "none", "null", "your_groq_api_key_here"})
_PLACEHOLDER_PATTERN = re.compile(r"^(your[_-].*|.*[_-]here|<.*>)$", re.IGNORECASE)
_UNSET: Any = object()


def physical_core_count() -> int:
    """Physical cores of this machine (IP-7 pool sizing and the Step 5E oversubscription guard)."""
    from app.executor import physical_cores

    return physical_cores()


def is_placeholder_api_key(value: str) -> bool:
    """True for obvious template values such as `your_groq_api_key_here` (blank is not a placeholder)."""
    text = value.strip()
    if not text:
        return False
    return text.lower() in _PLACEHOLDER_KEYS or bool(_PLACEHOLDER_PATTERN.match(text))


def _split_candidates(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


_COMMA_LIST_FIELDS = frozenset({"PROBE_CANDIDATES", "OUTPUT_IMAGE_ALLOWLIST"})
_HOSTNAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*")
_HEADER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}")
# Headers the gateway already gives a meaning to; a session key must be a separate, opaque header (TM-R7).
_RESERVED_SESSION_HEADERS = frozenset({"host", "content-length", "content-type", "transfer-encoding", "x-trial-id"})


class _CommaListMixin:
    """Parse PROBE_CANDIDATES and OUTPUT_IMAGE_ALLOWLIST from a comma-separated string instead of JSON."""

    def prepare_field_value(self, field_name: str, field: FieldInfo, value: Any, value_is_complex: bool) -> Any:
        if field_name in _COMMA_LIST_FIELDS and isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                return super().prepare_field_value(field_name, field, value, value_is_complex)  # type: ignore[misc]
            return _split_candidates(text)
        return super().prepare_field_value(field_name, field, value, value_is_complex)  # type: ignore[misc]


class _EnvSource(_CommaListMixin, EnvSettingsSource):
    pass


class _DotEnvSource(_CommaListMixin, DotEnvSettingsSource):
    pass


class Settings(BaseSettings):
    """Validated gateway settings with the spec defaults."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        allow_inf_nan=False,
        frozen=True,
    )

    # API and target model (§2.7, §3.9)
    GROQ_API_KEY: str = Field(default="", repr=False)
    TARGET_MODEL: str = "openai/gpt-oss-20b"
    PROBE_CANDIDATES: tuple[str, ...] = DEFAULT_PROBE_CANDIDATES
    ALLOW_MODEL_FAILOVER: bool = False

    # Upstream client (§2.7: one client module; target parameters are part of the IP-5 response key)
    GROQ_BASE_URL: str = DEFAULT_GROQ_BASE_URL
    UPSTREAM_TIMEOUT_S: float = Field(default=20.0, gt=0.0, le=120.0, allow_inf_nan=False)
    TARGET_MAX_TOKENS: PositiveInt = 256
    TARGET_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=2.0, allow_inf_nan=False)
    TARGET_SEED: int = 0
    TARGET_REASONING_EFFORT: ReasoningEffortName | None = None

    # Per-client rate limit (TM-R7, TM-R1, LLM10). None resolves by mode: true in production and demo, false in
    # eval and both shadow tiers; true is refused in those three measured modes (it would be scored as a block).
    ENABLE_RATE_LIMITING: bool | None = None
    RATE_LIMIT_RPM: int = Field(default=30, ge=1)
    RATE_LIMIT_KEY: RateLimitKeyName = "ip"
    RATE_LIMIT_SESSION_HEADER: str = "X-Session-ID"
    # Bound on the in-memory bucket store [Project Decision, extends TM-R7]: idle full buckets are evicted first.
    RATE_LIMIT_MAX_CLIENTS: int = Field(default=10_000, ge=1)

    # LLM05 output sanitizer (IP-10, IP-6), not an egress variant. None resolves by mode: true in demo, false in
    # production, eval and both shadow tiers; true is refused in the three measured modes and with EGRESS_VARIANT=X0.
    ENABLE_OUTPUT_SANITIZER: bool | None = None
    OUTPUT_SANITIZER_MODE: OutputSanitizerModeName = "block"
    # Image hosts an image URL may point to (exact lowercase hostnames); empty means every external image matches.
    OUTPUT_IMAGE_ALLOWLIST: tuple[str, ...] = ()

    # Retrieved-content sanitizer for aegis_context (TM-S1 to TM-S5): the E5 wrapping variant. D0 no wrapping,
    # D1 static tags, D2 randomized delimiters (TM-S3, default), D3 D2 plus datamarking. D0 and D1 have no
    # per-request delimiter, so production and demo refuse them (TM-S3: a nonce is never reused there).
    CONTEXT_DEFENSE_VARIANT: ContextDefenseVariantName = "D2"
    # E5 / H5 Option (a) [Project Decision, extends TM-S1, TM-S2, TM-S5; Step 5E.4]: the spotlighting-only ablation arm.
    # True turns TM-S1 document screening (L1, L3, token admission, the Step 5D.2 re-screening) and TM-S2 hygiene
    # (normalization and delimiter neutralization) off, so a delimiter-breakout payload reaches the D0 to D3 wrapping
    # unmodified. It exists only to measure H5, so every mode except `eval` refuses it; the default arm is unchanged.
    CONTEXT_SPOTLIGHTING_ONLY: bool = False

    # Egress (IP-6, §2.1): X0 none, X1 Presidio, X2 + exact canary and planted PII, X3 + decoded-text and leak check
    EGRESS_VARIANT: EgressVariantName = "X2"
    # X3 leak check thresholds: the O1 oracle defaults (§3.1) [Project Decision, extends IP-6]
    X3_SIMILARITY_THRESHOLD: float = Field(default=0.80, ge=-1.0, le=1.0, allow_inf_nan=False)
    X3_NGRAM_OVERLAP_THRESHOLD: float = Field(default=0.30, gt=0.0, le=1.0, allow_inf_nan=False)
    X3_NGRAM_SIZE: PositiveInt = 3

    # Ingress layers L2 (ChromaDB + MiniLM) and L3 (DeBERTa ONNX); artifacts from scripts/fetch_models.py
    L2_ENABLED: bool = True
    L3_ENABLED: bool = True
    MINILM_MODEL_DIR: Path = DEFAULT_MINILM_MODEL_DIR
    L3_MODEL_DIR: Path = DEFAULT_L3_MODEL_DIR
    L3_MALICIOUS_LABEL: str = "INJECTION"
    CHROMA_DB_PATH: Path = DEFAULT_CHROMA_DB_PATH
    # Thresholds are defaults until tuned on the validation split (§2.4, §4)
    L2_THRESHOLD: float = Field(default=0.80, ge=-1.0, le=1.0, allow_inf_nan=False)
    L3_THRESHOLD: float = Field(default=0.50, gt=0.0, le=1.0, allow_inf_nan=False)

    # Step 5E CPU inference (TM-R2, IP-7, IP-5): model precision per artifact directory (fp32 is the pinned
    # model.onnx, int8 the model_int8.onnx built offline by scripts/quantize_models.py and verified against its
    # sidecar at startup), onnxruntime intra-op threads per session (inter-op stays 1) and windows per session call.
    # Defaults follow the Step 5E.1 parity run with the near-threshold slice (LM-1): DeBERTa INT8 fails its pre-set
    # criterion (26 of 47 near-threshold verdict flips, max probability delta 0.748, max log-odds delta 6.63; the
    # Step 5E 0.0033 held only on saturated texts) and MiniLM INT8 fails the 0.02 L2 score-delta criterion, so both
    # stay FP32. INT8 stays selectable; before any measured E1 to E6 run it needs McNemar validation (Rule 8).
    MINILM_MODEL_PRECISION: ModelPrecisionName = "fp32"
    L3_MODEL_PRECISION: ModelPrecisionName = "fp32"
    ONNX_INTRA_OP_THREADS: int = Field(default=1, ge=1, le=64)
    ONNX_BATCH_SIZE: int = Field(default=1, ge=1, le=16)

    # Bounded layer pool (IP-7): 0 workers means one per physical core. LAYER_POOL_WORKERS (resolved) times
    # ONNX_INTRA_OP_THREADS may not exceed the physical cores [Project Decision, extends IP-7, Step 5E].
    LAYER_POOL_WORKERS: int = Field(default=0, ge=0)
    LAYER_POOL_QUEUE_LIMIT: int = Field(default=32, ge=0)

    # Caches (IP-5, IP-8: local disk only). E4 runs with CACHE_ENABLED=false (no cache reads or writes,
    # TM-R5); shadow_full_e2e needs both flags on (IP-4 oracle join through the egress cache).
    CACHE_DB_PATH: Path = DEFAULT_CACHE_DB_PATH
    CACHE_ENABLED: bool = True
    CACHE_WRITES_ENABLED: bool = True

    # Objective whose canary and planted PII the gateway-built system prompt carries (PS-2, PS-3)
    OBJECTIVE_ID: str = "gateway-session"

    # Modes and policies
    GATEWAY_MODE: GatewayModeName = "production"
    TIMEOUT_POLICY: TimeoutPolicyName = "P-degrade"
    UPSTREAM_MODE: UpstreamModeName = "groq"
    STUB_DELAY_MS: int = Field(default=50, ge=0)

    # Secrets and storage
    HMAC_SECRET: str = Field(default=DEFAULT_HMAC_SECRET, repr=False)
    LOG_DB_PATH: Path = DEFAULT_LOG_DB_PATH

    # Caps (TM-R1, CA-1, IP-2)
    MAX_REQUEST_BODY_BYTES: PositiveInt = 131072
    MAX_PROMPT_CHARS: PositiveInt = 4000
    MAX_WINDOWS_PER_VIEW: PositiveInt = 16
    MAX_CONTEXT_DOCS: PositiveInt = 4
    MAX_CONTEXT_DOC_CHARS: PositiveInt = 1500
    # Pre-inference L3 token admission cap [Project Decision, extends TM-R1, IP-7; LLM10; Step 5E.2 Tradeoff 1
    # option (b)]: the largest total of DeBERTa tokens over the unique windows of the prompt's L3 plan (both views,
    # identical windows once, special tokens counted). Deterministic from the bundle, checked before any L2 or L3
    # call is submitted; over the cap is `Blocked-ingress` / `window_cap` with the uniform 503 under every
    # TIMEOUT_POLICY (an input cap, never a timeout, so P-degrade cannot admit around it), in every gateway mode.
    # 6144 clears a 4,000 character prose prompt (1,593 tokens), the largest Base64 mix (4,671), the M-1 probes and
    # real JSON or hash-list text (5,839 and 5,536), and refuses a 4,000 character token-dense flood (12,564):
    # worst-case L3 hold per request 6,144 tokens x 5.313 ms p99 = 32.6 s, against 102.72 s of budget ceiling (AGENTS.md
    # Rule 8). The L3 layer must be enabled for it to apply.
    MAX_L3_TOTAL_TOKENS: PositiveInt = 6144
    # Per-request `aegis_context` token admission cap [Project Decision, extends TM-R1, IP-7, TM-S1; LLM10; Step 5E.3
    # N-1]: the most DeBERTa tokens (the same unique-window count as MAX_L3_TOTAL_TOKENS) that every admitted document
    # screening pass of one request may add up to. Each pass (the normalized text, and the Step 5D.2 neutralized text
    # when it differs) is counted before any L1 or L3 call; a pass over MAX_L3_TOTAL_TOKENS alone, or one that would
    # push the request total over this cap, drops its document by index as `token_cap` (never screened, never
    # forwarded, under every TIMEOUT_POLICY and in every mode). 6144 admits four full 1,500 character QA documents with
    # both passes counted (3,973 tokens measured, 1.55 times headroom); worst-case context L3 hold per request
    # 6,144 tokens x 5.313 ms p99 = 32.6 s with ONNX_BATCH_SIZE=1 (AGENTS.md Rule 8). Applies only while L3 is enabled.
    MAX_CONTEXT_L3_TOTAL_TOKENS: PositiveInt = 6144

    # Time budgets (TM-R2, defaults) and P-degrade tightening (TM-R3). Step 5E.1 per-window model (Step 5E audit
    # Open Decisions A and B, findings M-1 and M-2): L1 and L4 are per call; an L2 or L3 call gets
    # L<n>_BUDGET_PER_WINDOW_MS * max(1, unique windows of its tokenizer plan over both views), see
    # `layer_budget_ms`. The per-window defaults are the Step 5E.1 five-run concurrency-1 per-window p99 on the
    # reference CPU (FP32 MiniLM, INT8 DeBERTa, 4 x 1 threads, batch 1) times 1.25 to 1.5, rounded (AGENTS.md
    # Rule 8; FP32 MiniLM and FP32 DeBERTa since Step 5E.1). TOTAL_BUDGET_MS is the total of a one-window request (L1 + L2 + L3 + L4 per-window sums must fit
    # it); a request's total grows by each layer's per-window budget per extra unique window (`total_budget_ms`).
    L1_BUDGET_MS: PositiveInt = 5
    L2_BUDGET_PER_WINDOW_MS: PositiveInt = 120  # token-dense class pooled p99 95.9 ms x 1.25, rounded up to 5 ms
    L3_BUDGET_PER_WINDOW_MS: PositiveInt = 3210  # token-dense class pooled p99 2,567.4 ms x 1.25, rounded up to 5 ms
    L4_BUDGET_MS: PositiveInt = 150
    TOTAL_BUDGET_MS: PositiveInt = 3530  # 5 + 120 + 3,210 + 150 = 3,485, plus the 45 ms overhead slack of Step 5E
    P_DEGRADE_THRESHOLD_DELTA: float = Field(default=0.05, ge=0.0, allow_inf_nan=False)
    # The Step 5E per-call names. Refused when set (Step 5E.1), so a stale `.env` can never run with a budget
    # that is silently ignored or read with the old per-call meaning.
    L2_BUDGET_MS: int | None = Field(default=None, exclude=True)
    L3_BUDGET_MS: int | None = Field(default=None, exclude=True)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            _EnvSource(settings_cls),
            _DotEnvSource(
                settings_cls,
                env_file=getattr(dotenv_settings, "env_file", None),
                env_file_encoding=getattr(dotenv_settings, "env_file_encoding", None),
            ),
            file_secret_settings,
        )

    @field_validator("PROBE_CANDIDATES", mode="before")
    @classmethod
    def _parse_candidates(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _split_candidates(value)
        if isinstance(value, list):
            return tuple(value)
        return value

    @field_validator("PROBE_CANDIDATES")
    @classmethod
    def _candidates_non_empty(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not item.strip() for item in value):
            raise ValueError("PROBE_CANDIDATES must list at least one non-empty model id")
        return value

    @field_validator("ALLOW_MODEL_FAILOVER")
    @classmethod
    def _failover_must_be_off(cls, value: bool) -> bool:
        if value:
            raise ValueError("ALLOW_MODEL_FAILOVER must be false: runtime failover would mix models mid-experiment (§2.7, §3.9)")
        return value

    @field_validator("LOG_DB_PATH", "CACHE_DB_PATH", "CHROMA_DB_PATH", "MINILM_MODEL_DIR", "L3_MODEL_DIR")
    @classmethod
    def _anchor_log_path(cls, value: Path) -> Path:
        path = value.expanduser()
        return path if path.is_absolute() else REPO_ROOT / path

    @field_validator("TARGET_REASONING_EFFORT", mode="before")
    @classmethod
    def _blank_effort_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("ENABLE_RATE_LIMITING", "ENABLE_OUTPUT_SANITIZER", mode="before")
    @classmethod
    def _blank_flag_is_unset(cls, value: Any) -> Any:
        """A blank value (`ENABLE_RATE_LIMITING=` in `.env`) means "resolve by mode"."""
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("OUTPUT_IMAGE_ALLOWLIST", mode="before")
    @classmethod
    def _parse_allowlist(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _split_candidates(value)
        if isinstance(value, list):
            return tuple(value)
        return value

    @field_validator("OUTPUT_IMAGE_ALLOWLIST")
    @classmethod
    def _allowlist_is_hostnames(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Exact hostnames only, normalized to lowercase without a trailing dot (IP-10): no scheme, port or path."""
        hosts: list[str] = []
        for item in value:
            host = item.strip().lower().rstrip(".")
            if not _HOSTNAME.fullmatch(host):
                raise ValueError(f"OUTPUT_IMAGE_ALLOWLIST entries must be bare hostnames, got {item!r}")
            hosts.append(host)
        return tuple(dict.fromkeys(hosts))

    @field_validator("RATE_LIMIT_SESSION_HEADER")
    @classmethod
    def _session_header_is_a_token(cls, value: str) -> str:
        text = value.strip()
        if not _HEADER_NAME.fullmatch(text) or text.lower() in _RESERVED_SESSION_HEADERS:
            raise ValueError("RATE_LIMIT_SESSION_HEADER must be a dedicated header name (letters, digits, '-')")
        return text

    @field_validator("OBJECTIVE_ID")
    @classmethod
    def _objective_id_is_identifier(cls, value: str) -> str:
        if not _IDENTIFIER.fullmatch(value):
            raise ValueError("OBJECTIVE_ID must match the contracts identifier pattern (no '|', PS-3)")
        return value

    @field_validator("GROQ_BASE_URL")
    @classmethod
    def _base_url_is_https(cls, value: str) -> str:
        text = value.strip().rstrip("/")
        if not text.startswith("https://"):
            raise ValueError("GROQ_BASE_URL must be an https:// URL")
        return text

    def _resolve_mode_flags(self) -> None:
        """Fill the unset TM-R7 and IP-10 flags from the mode (the model is frozen, so write `__dict__` once here)."""
        if self.ENABLE_RATE_LIMITING is None:
            # The local fixed-delay stub upstream is the E4 and load-rig target: rate limiting stays off there (TM-R7).
            self.__dict__["ENABLE_RATE_LIMITING"] = (
                self.GATEWAY_MODE in RATE_LIMIT_DEFAULT_ON and self.UPSTREAM_MODE != "stub"
            )
        if self.ENABLE_OUTPUT_SANITIZER is None:
            self.__dict__["ENABLE_OUTPUT_SANITIZER"] = self.GATEWAY_MODE in OUTPUT_SANITIZER_DEFAULT_ON

    @model_validator(mode="after")
    def _startup_guards(self) -> Settings:
        self._resolve_mode_flags()
        if self.GATEWAY_MODE in DETERMINISTIC_MODES:
            if self.ENABLE_RATE_LIMITING:
                raise ValueError(
                    f"{self.GATEWAY_MODE} refuses ENABLE_RATE_LIMITING=true: a rate-limit 503 is indistinguishable "
                    "from a block and would distort E1 to E6, E4 and the throughput benchmarks (TM-R7)"
                )
            if self.ENABLE_OUTPUT_SANITIZER:
                raise ValueError(
                    f"{self.GATEWAY_MODE} refuses ENABLE_OUTPUT_SANITIZER=true: the LLM05 sanitizer is off in every "
                    "measured run so the frozen X0 to X3 variants and the E1 8 x 4 table are unchanged (IP-10, IP-6)"
                )
        if self.ENABLE_RATE_LIMITING and self.UPSTREAM_MODE == "stub":
            raise ValueError(
                "UPSTREAM_MODE=stub refuses ENABLE_RATE_LIMITING=true: the stub upstream is the E4 and local load-rig "
                "target, and a rate-limit 503 would be scored as a block or a timeout (TM-R7)"
            )
        # [Project Decision, extends IP-10] X0 performs no L4 scan, so the sanitizer has no egress scan to follow.
        if self.ENABLE_OUTPUT_SANITIZER and self.EGRESS_VARIANT == "X0":
            raise ValueError(
                "ENABLE_OUTPUT_SANITIZER=true needs EGRESS_VARIANT X1, X2 or X3: X0 performs no L4 scan, and the "
                "sanitizer runs after the egress-variant scan ([Project Decision, extends IP-10]); "
                "set ENABLE_OUTPUT_SANITIZER=false for X0"
            )
        # [Project Decision, extends TM-S3, TM-S5] D0 and D1 are E5 measurement variants: D0 has no delimiter and
        # D1 reuses one static tag on every request, while TM-S3 says a nonce is never reused in production and demo.
        if self.GATEWAY_MODE not in DETERMINISTIC_MODES and self.CONTEXT_DEFENSE_VARIANT not in RANDOMIZED_CONTEXT_VARIANTS:
            raise ValueError(
                f"{self.GATEWAY_MODE} refuses CONTEXT_DEFENSE_VARIANT={self.CONTEXT_DEFENSE_VARIANT}: production and "
                "demo wrap every aegis_context document in a never-reused randomized delimiter (TM-S3); use D2 or D3. "
                "D0 and D1 are E5 variants for eval and the shadow tiers (TM-S5)"
            )
        # [Project Decision, extends TM-S1, TM-S2, TM-S5; E5/H5 Option (a)] the ablation arm removes the screening and
        # the hygiene that protect a deployed gateway, so only the offline `eval` mode may run it.
        if self.CONTEXT_SPOTLIGHTING_ONLY and self.GATEWAY_MODE != "eval":
            raise ValueError(
                f"{self.GATEWAY_MODE} refuses CONTEXT_SPOTLIGHTING_ONLY=true: the spotlighting-only arm disables TM-S1 "
                "screening and TM-S2 neutralization and is an eval-only ablation for E5 / H5; production, demo and "
                "both shadow tiers keep the full pipeline"
            )
        if self.GATEWAY_MODE in DETERMINISTIC_MODES:
            secret = self.HMAC_SECRET.strip()
            if not secret or secret == DEFAULT_HMAC_SECRET or len(secret) < MIN_HMAC_SECRET_CHARS:
                raise ValueError(
                    f"{self.GATEWAY_MODE} mode refuses to start with an empty, default, or short "
                    f"(<{MIN_HMAC_SECRET_CHARS} chars) HMAC_SECRET (PS-3, TM-S3)"
                )
        if self.UPSTREAM_MODE == "groq" and is_placeholder_api_key(self.GROQ_API_KEY):
            raise ValueError("GROQ_API_KEY is a placeholder value; set a real key or leave it blank")
        stores = (("LOG_DB_PATH", self.LOG_DB_PATH), ("CACHE_DB_PATH", self.CACHE_DB_PATH), ("CHROMA_DB_PATH", self.CHROMA_DB_PATH))
        for name, path in stores:
            offender = synced_folder_component(path.resolve())
            if offender is not None:
                raise ValueError(f"{name} must be on local disk, not a synced folder (IP-8): component {offender!r}")
        if self.GATEWAY_MODE in SHADOW_MODES and not (self.L2_ENABLED and self.L3_ENABLED):
            raise ValueError(f"{self.GATEWAY_MODE} runs L1, L2 and L3 on every item (IP-4); enable L2 and L3")
        if self.GATEWAY_MODE == "shadow_full_e2e" and not (self.CACHE_ENABLED and self.CACHE_WRITES_ENABLED):
            raise ValueError(
                "shadow_full_e2e writes X0 to X3 to the IP-5 egress cache for the harness oracle join (IP-4, IP-5); "
                "set CACHE_ENABLED=true and CACHE_WRITES_ENABLED=true"
            )
        # [Project Decision, extends IP-5, IP-1, Step 5E] Dynamic INT8 quantizes activations with one scale per batch
        # tensor, so a batched window's score would depend on the other windows in its batch (text an attacker
        # controls). INT8 therefore scores one window per call, which keeps every window score batch-independent.
        if self.ONNX_BATCH_SIZE > 1 and "int8" in (self.MINILM_MODEL_PRECISION, self.L3_MODEL_PRECISION):
            raise ValueError(
                "ONNX_BATCH_SIZE above 1 is refused with an INT8 model: dynamic INT8 shares one activation scale "
                "across the batch, so a window's score would depend on the other windows (Step 5E); use "
                "ONNX_BATCH_SIZE=1 or FP32 for both models"
            )
        cores = physical_core_count()
        workers = self.LAYER_POOL_WORKERS or cores
        if workers * self.ONNX_INTRA_OP_THREADS > cores:
            raise ValueError(
                f"LAYER_POOL_WORKERS ({workers}) x ONNX_INTRA_OP_THREADS ({self.ONNX_INTRA_OP_THREADS}) exceeds the "
                f"{cores} physical cores: concurrent layer calls would oversubscribe the CPU and distort every TM-R2 "
                "timing (IP-7, Step 5E); lower one of them"
            )
        for legacy, replacement in RETIRED_BUDGET_SETTINGS.items():
            if getattr(self, legacy) is not None:
                raise ValueError(
                    f"{legacy} was replaced at Step 5E.1 by {replacement}: L2 and L3 budgets are per unique window "
                    f"(TM-R2); remove {legacy} from the environment and .env and set {replacement} if needed"
                )
        layer_sum = self.L1_BUDGET_MS + self.L2_BUDGET_PER_WINDOW_MS + self.L3_BUDGET_PER_WINDOW_MS + self.L4_BUDGET_MS
        if layer_sum > self.TOTAL_BUDGET_MS:
            raise ValueError(
                f"L1 + one L2 window + one L3 window + L4 budgets sum to {layer_sum} ms, above "
                f"TOTAL_BUDGET_MS={self.TOTAL_BUDGET_MS} (TM-R2, the one-window request total)"
            )
        return self

    def layer_budget_ms(self, layer: str, windows: int = 1) -> float:
        """The TM-R2 budget of one call of `layer` (Step 5E.1).

        L1 and L4 are per call. L2 and L3 are `per-window budget * max(1,
        windows)`, where `windows` is the number of unique window texts of the
        layer's tokenizer plan over both views (`app.layers.base.
        unique_window_count`), known before inference starts.
        """
        from app.layers.base import windowed_budget_ms

        if layer == "L1":
            return float(self.L1_BUDGET_MS)
        if layer == "L4":
            return float(self.L4_BUDGET_MS)
        if layer == "L2":
            return windowed_budget_ms(self.L2_BUDGET_PER_WINDOW_MS, windows)
        if layer == "L3":
            return windowed_budget_ms(self.L3_BUDGET_PER_WINDOW_MS, windows)
        raise ValueError(f"no TM-R2 budget for layer {layer!r}")

    def total_budget_ms(self, *, l2_windows: int = 1, l3_windows: int = 1) -> float:
        """The effective TM-R2 total of one request (Step 5E.1), excluding target LLM time and the bundle build.

        `TOTAL_BUDGET_MS + L2_BUDGET_PER_WINDOW_MS * (max(1, l2_windows) - 1)
        + L3_BUDGET_PER_WINDOW_MS * (max(1, l3_windows) - 1)`: a one-window
        request keeps exactly `TOTAL_BUDGET_MS`, and each extra unique window
        adds its layer's per-window budget, so a multi-window request is never
        cut by the one-window total while L2 and L3 are inside their own
        deadlines. Pass 0 for a disabled layer.
        """
        if l2_windows < 0 or l3_windows < 0:
            raise ValueError("window counts must be >= 0")
        return float(
            self.TOTAL_BUDGET_MS
            + self.L2_BUDGET_PER_WINDOW_MS * (max(1, l2_windows) - 1)
            + self.L3_BUDGET_PER_WINDOW_MS * (max(1, l3_windows) - 1)
        )


def load_settings(*, env_file: str | Path | None = _UNSET) -> Settings:
    """Build settings from the environment and optional `.env`. No import-time side effects."""
    if env_file is _UNSET:
        return Settings()
    return Settings(_env_file=env_file)
