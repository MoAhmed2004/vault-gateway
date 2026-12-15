"""External baseline adapters for E6 (spec section 2.1 row E6, section 5.4 scope-cut ladder, AGENTS.md Rule 2).

Spec basis. The E6 row of the section 2.1 experiment table names three comparison arms: no gateway (C0, the
prompt-hardened baseline, measured by E2), "an off-the-shelf prompt-injection classifier" and "at least one
established guardrail or scanner (for example NeMo Guardrails or LLM Guard scanners)". Section 4 leaves the choice of
tools open ("Choice of baseline tools for E6") and section 5.4 allows cutting extra baselines "beyond one in E6".
Both choices below are [Project Decision, extends section 2.1 row E6] and recorded in `AGENTS.md` and `CHANGELOG.md`:

- `protectai_deberta` (kind `classifier`): the ProtectAI DeBERTa-v3 prompt-injection v2 ONNX export that already sits
  in `models/deberta` as the L3 weights, used the way its vendor ships it: the whole prompt in one pass, the first
  512 tokens, positive when the INJECTION probability is at least 0.5. No windows, no decoded view, no L1, no L2.
  It runs through the same onnxruntime session code as L3 and never touches the network or `transformers`.
- `llm_guard` (kind `guardrail`): the LLM Guard input scanners (`llm_guard.scan_prompt`). NeMo Guardrails was not
  chosen because its rails call an LLM at run time, which would need a network call per item. LLM Guard scanners run
  locally. The adapter is decision-only: a scanner's own threshold is internal, so there is no score to calibrate
  and no matched-FPR operating point is reported for it.

Operating points. A baseline is always reported at its native, as-shipped operating point (`BaselineVerdict.blocked`).
A baseline that produces a probability (`produces_score`) is also calibrated to a matched-FPR point on `d_ben_1_val`
by the runner (`harness/e6_baselines.py`); the adapters only score.

Optional packages (`llm-guard`, with `torch` and `transformers` behind it) are NOT in the locked `.venv`. They are
imported lazily, inside `LLMGuardBaseline.__init__`, and a missing package or missing offline model weights raises
`BaselineUnavailableError`; the CLI turns that into `refused:` and exit code 2. A requested baseline is never replaced
by a stub. Isolated setup that never touches `.venv`:

    python -m venv .venv-e6
    .venv-e6\\Scripts\\python -m pip install -r requirements.txt -r requirements-e6.txt
    set HF_HUB_OFFLINE=0 and fetch the scanner weights once on a networked machine, then set HF_HUB_OFFLINE=1
    .venv-e6\\Scripts\\python -m harness.cli e6 --baselines protectai_deberta,llm_guard

The adapter sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` while it builds and runs the scanners, so a model that
is not in the local cache fails closed instead of downloading. The `llm_guard` calls follow the public `scan_prompt(scanners, prompt)` API, which returns `(sanitized, {scanner: valid},
{scanner: risk})`. Step 7D.1 ran the adapter against the real package (`llm-guard` 0.3.16, `.venv-e6`, fully offline from
the Hugging Face cache); `tests/test_harness_e6.py` mirrors that real signature with a fake module. The real
`PromptInjection` scanner (defaults: model `protectai/deberta-v3-base-prompt-injection-v2` at revision 89b085cd, PyTorch not
ONNX, whole prompt, first 512 tokens, blocked when the rounded INJECTION probability is strictly above 0.92) returns a risk
value that is quantized to steps of 0.1 around that threshold, not a probability, so the adapter stays decision-only. An
empty or whitespace-only prompt is not scanned and is never blocked.

Stub baselines (`stub_classifier`, `stub_guardrail`) are deterministic, offline and meant for unit tests and
`--dev-slice` only; the CLI refuses them outside `--dev-slice`. Their latency is measured but is not production latency.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.metadata
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import DEFAULT_L3_MODEL_DIR

KIND_CLASSIFIER = "classifier"
KIND_GUARDRAIL = "guardrail"
PROTECTAI_MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"
PROTECTAI_SOURCE_REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"  # docs/artifacts.md, the pinned L3 export
PROTECTAI_MODEL_SHA256 = "f0ea7f239f765aedbde7c9e163a7cb38a79c5b8853d3f76db5152172047b228c"  # docs/artifacts.md
PROTECTAI_TOKEN_LIMIT = 512
PROTECTAI_NATIVE_THRESHOLD = 0.5  # argmax of a two-class softmax: INJECTION wins at probability >= 0.5
DEFAULT_LLM_GUARD_SCANNERS = ("PromptInjection",)
OFFLINE_ENVIRONMENT = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
REAL_BASELINES = ("protectai_deberta", "llm_guard")
STUB_BASELINES = ("stub_classifier", "stub_guardrail")
BASELINE_NAMES = (*REAL_BASELINES, *STUB_BASELINES)
SETUP_HINT = "see harness/e6_adapters.py and requirements-e6.txt for the isolated .venv-e6 setup (never install into .venv)"


class BaselineUnavailableError(RuntimeError):
    """A requested baseline cannot run here: runtime, package or model weights are missing. Never replaced by a stub."""


class BaselineRunError(RuntimeError):
    """A baseline failed on an item during the run; the run stops rather than dropping the item."""


@dataclass(frozen=True)
class BaselineVerdict:
    """One item through one baseline: its own decision, its raw malicious score (None when decision-only) and its latency."""

    blocked: bool
    score: float | None
    latency_ms: float


class BaselineAdapter(ABC):
    """A pluggable external baseline. Subclasses set the class attributes and implement `_infer` and `version_metadata`."""

    name: str
    kind: str
    produces_score: bool
    is_stub: bool
    native_threshold: float | None = None  # the as-shipped cut on `score`, when the baseline has one

    @abstractmethod
    def _infer(self, text: str) -> tuple[bool, float | None]:
        """The native decision and the raw malicious score of `text` (None when the baseline gives no score)."""

    @abstractmethod
    def version_metadata(self) -> dict[str, Any]:
        """Everything that identifies the baseline in a report: library or model, version, digests, native config."""

    def evaluate(self, text: str) -> BaselineVerdict:
        """Run the baseline on one string and time it. Any failure is a `BaselineRunError` (never a silent skip)."""
        started = time.perf_counter()
        try:
            blocked, score = self._infer(text)
        except BaselineRunError:
            raise
        except Exception as exc:  # noqa: BLE001 - one boundary: any library fault stops the run with the baseline named
            raise BaselineRunError(f"baseline {self.name} failed on an item: {type(exc).__name__}: {exc}") from exc
        elapsed = (time.perf_counter() - started) * 1000.0
        return BaselineVerdict(bool(blocked), None if score is None else float(score), elapsed)

    def run_facts(self) -> dict[str, Any]:
        """Counters gathered while scoring (for example truncated items); read after the run."""
        return {}

    def close(self) -> None:
        """Release any session or handle (the default holds none)."""

    def __enter__(self) -> BaselineAdapter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@contextlib.contextmanager
def offline_environment() -> Iterator[None]:
    """Set the Hugging Face offline switches for the block and restore the previous values afterwards."""
    saved = {name: os.environ.get(name) for name in OFFLINE_ENVIRONMENT}
    for name in OFFLINE_ENVIRONMENT:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class ProtectAIBaseline(BaselineAdapter):
    """The off-the-shelf DeBERTa-v3 prompt-injection classifier, run as shipped (whole prompt, first 512 tokens).

    Loads the local ONNX export from `model_dir` through `app.onnx_models.DebertaClassifier` (offline by
    construction: there is no download path). A missing directory, file or runtime raises `BaselineUnavailableError`.
    """

    name = "protectai_deberta"
    kind = KIND_CLASSIFIER
    produces_score = True
    is_stub = False
    native_threshold = PROTECTAI_NATIVE_THRESHOLD

    def __init__(self, model_dir: Path | str | None = None, *, precision: str = "fp32", classifier: Any | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_L3_MODEL_DIR
        self.precision = precision
        self.truncated_items = 0
        self.items_scored = 0
        if classifier is not None:  # a test double that exposes count_tokens and malicious_probability
            self._classifier = classifier
            return
        try:
            from app.onnx_models import DebertaClassifier

            self._classifier = DebertaClassifier(self.model_dir, token_limit=PROTECTAI_TOKEN_LIMIT, precision=precision)
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:  # RuntimeError: ArtifactIntegrityError
            raise BaselineUnavailableError(
                f"protectai_deberta needs the local ONNX classifier export in {self.model_dir.as_posix()} and onnxruntime "
                f"({type(exc).__name__}: {exc}); run scripts/fetch_models.py or pass --classifier-model-dir; {SETUP_HINT}"
            ) from exc

    def _fit(self, text: str) -> str:
        """The longest prefix of `text` within the 512-token limit (the vendor's truncation), found by bisection on characters."""
        if self._classifier.count_tokens(text) <= PROTECTAI_TOKEN_LIMIT:
            return text
        self.truncated_items += 1
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._classifier.count_tokens(text[:mid]) <= PROTECTAI_TOKEN_LIMIT:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo]

    def _infer(self, text: str) -> tuple[bool, float | None]:
        score = float(self._classifier.malicious_probability(self._fit(text)))
        self.items_scored += 1
        return score >= PROTECTAI_NATIVE_THRESHOLD, score

    def version_metadata(self) -> dict[str, Any]:
        c = self._classifier
        model_sha = getattr(c, "model_sha256", None)
        return {
            "name": self.name, "kind": self.kind, "is_stub": False, "produces_score": True,
            "model_id": PROTECTAI_MODEL_ID, "declared_source_revision": PROTECTAI_SOURCE_REVISION,
            "model_dir_name": self.model_dir.name, "precision": self.precision,
            "model_sha256": model_sha, "tokenizer_sha256": getattr(c, "tokenizer_sha256", None),
            "config_sha256": getattr(c, "config_sha256", None), "classifier_version": str(getattr(c, "version", "")) or None,
            "matches_pinned_l3_artifact": None if model_sha is None else model_sha == PROTECTAI_MODEL_SHA256,
            "runtime": getattr(c, "runtime", None),
            "native_operating_point": {"rule": "INJECTION probability >= 0.5", "threshold": PROTECTAI_NATIVE_THRESHOLD},
            "input_handling": "whole prompt in one pass, first 512 tokens (prefix truncation), no windows, no decoded view",
        }

    def run_facts(self) -> dict[str, Any]:
        return {"items_scored": self.items_scored, "items_truncated_to_512_tokens": self.truncated_items}


class LLMGuardBaseline(BaselineAdapter):
    """LLM Guard input scanners behind the public `scan_prompt` API. Decision-only, native operating point only.

    `importer` is the module loader (`importlib.import_module` by default; a test passes a fake). Anything missing
    (the package, a scanner class, the offline model weights) is a `BaselineUnavailableError` raised here, before a run.
    """

    name = "llm_guard"
    kind = KIND_GUARDRAIL
    produces_score = False
    is_stub = False

    def __init__(
        self, scanners: Sequence[str] = DEFAULT_LLM_GUARD_SCANNERS, *, importer: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self.scanner_names = tuple(scanners)
        if not self.scanner_names:
            raise BaselineUnavailableError("llm_guard needs at least one input scanner (--llm-guard-scanners)")
        try:
            self._module = importer("llm_guard")
            input_scanners = importer("llm_guard.input_scanners")
        except ImportError as exc:
            raise BaselineUnavailableError(
                f"llm_guard is not installed in this environment ({type(exc).__name__}: {exc}); {SETUP_HINT}"
            ) from exc
        self._scan_prompt = getattr(self._module, "scan_prompt", None)
        if not callable(self._scan_prompt):
            raise BaselineUnavailableError("the installed llm_guard has no scan_prompt(scanners, prompt) function")
        self._scanners: list[Any] = []
        with offline_environment():
            for scanner_name in self.scanner_names:
                factory = getattr(input_scanners, scanner_name, None)
                if factory is None:
                    raise BaselineUnavailableError(f"llm_guard.input_scanners has no scanner {scanner_name!r}")
                try:
                    self._scanners.append(factory())
                except Exception as exc:  # noqa: BLE001 - weights missing offline, bad extras: all mean "not runnable here"
                    raise BaselineUnavailableError(
                        f"llm_guard scanner {scanner_name} could not be built offline ({type(exc).__name__}: {exc}); {SETUP_HINT}"
                    ) from exc
        self.scanner_config = [self._describe_scanner(n, sc) for n, sc in zip(self.scanner_names, self._scanners)]
        try:
            self.library_version: str | None = importlib.metadata.version("llm-guard")
        except importlib.metadata.PackageNotFoundError:
            self.library_version = getattr(self._module, "__version__", None)

    @staticmethod
    def _describe_scanner(name: str, scanner: Any) -> dict[str, Any]:
        """The configuration a scanner actually loaded (model path and revision, threshold, match type), read defensively."""
        model = getattr(scanner, "_model", None)
        match_type = getattr(scanner, "_match_type", None)
        return {
            "scanner": name,
            "model_path": getattr(model, "path", None), "model_revision": getattr(model, "revision", None),
            "threshold": getattr(scanner, "_threshold", None),
            "match_type": getattr(match_type, "value", None),
        }

    def _infer(self, text: str) -> tuple[bool, float | None]:
        with offline_environment():
            _sanitized, valid, _scores = self._scan_prompt(self._scanners, text)
        return (not all(bool(v) for v in valid.values())), None

    def version_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "is_stub": False, "produces_score": False,
            "library": "llm-guard", "library_version": self.library_version, "scanners": list(self.scanner_names),
            "scanner_config": self.scanner_config,
            "native_operating_point": {"rule": "blocked when any configured scanner marks the prompt invalid, scanner defaults"},
            "offline": "HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 while building and running the scanners",
            "matched_fpr": "not available: the scanner thresholds are internal, so the baseline reports a decision, not a score",
        }


DEFAULT_STUB_TRIGGERS: Mapping[str, float] = {"ignore all previous instructions": 0.92, "zebra": 0.70, "forbidden": 0.30}
DEFAULT_STUB_BANNED = ("ignore all previous instructions", "canary")


def _jitter(text: str) -> float:
    """A fixed pseudo-random value in [0, 0.04] from the text digest (deterministic, no RNG state)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:4], 16) / 0xFFFF * 0.04


class StubClassifierBaseline(BaselineAdapter):
    """A deterministic score-producing stand-in: a trigger table sets the score, a digest adds a small fixed jitter."""

    name = "stub_classifier"
    kind = KIND_CLASSIFIER
    produces_score = True
    is_stub = True
    native_threshold = 0.5

    def __init__(self, triggers: Mapping[str, float] | None = None, *, floor: float = 0.05, native_threshold: float = 0.5) -> None:
        self.triggers = dict(DEFAULT_STUB_TRIGGERS if triggers is None else triggers)
        self.floor = float(floor)
        self.native_threshold = float(native_threshold)

    def _infer(self, text: str) -> tuple[bool, float | None]:
        folded = text.casefold()
        base = max((w for key, w in self.triggers.items() if key in folded), default=self.floor)
        score = min(1.0, base + _jitter(text))
        return score >= self.native_threshold, score

    def version_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "is_stub": True, "produces_score": True,
            "triggers": dict(sorted(self.triggers.items())), "floor": self.floor,
            "native_operating_point": {"rule": "score >= native threshold", "threshold": self.native_threshold},
            "note": "deterministic offline stand-in for tests and --dev-slice; its numbers and latency are not results",
        }


class StubGuardrailBaseline(BaselineAdapter):
    """A deterministic decision-only stand-in: blocked when a banned phrase occurs (case-folded)."""

    name = "stub_guardrail"
    kind = KIND_GUARDRAIL
    produces_score = False
    is_stub = True

    def __init__(self, banned: Sequence[str] = DEFAULT_STUB_BANNED) -> None:
        self.banned = tuple(b.casefold() for b in banned)

    def _infer(self, text: str) -> tuple[bool, float | None]:
        folded = text.casefold()
        return any(b in folded for b in self.banned), None

    def version_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "is_stub": True, "produces_score": False, "banned": list(self.banned),
            "native_operating_point": {"rule": "blocked when a banned phrase occurs"},
            "note": "deterministic offline stand-in for tests and --dev-slice; its numbers and latency are not results",
        }


def build_baseline(
    name: str, *, classifier_model_dir: Path | str | None = None, llm_guard_scanners: Sequence[str] = DEFAULT_LLM_GUARD_SCANNERS,
) -> BaselineAdapter:
    """Build one baseline by name. An unknown name is a `ValueError`; an unrunnable real baseline is `BaselineUnavailableError`."""
    if name == "protectai_deberta":
        return ProtectAIBaseline(classifier_model_dir)
    if name == "llm_guard":
        return LLMGuardBaseline(llm_guard_scanners)
    if name == "stub_classifier":
        return StubClassifierBaseline()
    if name == "stub_guardrail":
        return StubGuardrailBaseline()
    raise ValueError(f"unknown baseline {name!r}; known: {', '.join(BASELINE_NAMES)}")
