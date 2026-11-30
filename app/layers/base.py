"""Ingress layer plug-in interface (IP-3, IP-9, §5.2 layer interface: verdict, score and latency per view).

An ingress layer reads one frozen `InspectionBundle` and returns one frozen
`contracts.LayerResult` per view it scored (`raw_view`, `decoded_view`). The
pipeline (`app/pipeline.py`) calls `inspect` in a worker thread (IP-7), checks
the measured latency against the layer's TM-R2 budget, caches allow and block
results under the IP-5 layer-verdict key, and applies the TM-R3 policy to
timeouts and errors.

`version` is the layer version in the IP-5 key. `chroma_version` is the
ChromaDB collection version and must be None for every layer except L2 (the
key builder enforces this).

`degraded=True` asks the layer to decide with tightened thresholds (TM-R3
P-degrade, L2 threshold lowered by `P_DEGRADE_THRESHOLD_DELTA`); layers
without a threshold ignore it.

`DisabledLayer` stands in for a layer switched off by configuration
(`L2_ENABLED=false`, `L3_ENABLED=false`). It never scores anything and the
pipeline skips it, so no detector is faked: a request admitted with a layer
disabled carries no evidence from that layer in its log record.

Optional extensions (Step 5B, additive; the frozen `IngressLayer` protocol is
unchanged):

- `PinnableLayer.pin()` returns an `IngressLayer` bound to the state read at
  that moment. L2 uses it so each request reads the ChromaDB active-version
  pointer once and uses that exact version for its queries and its IP-5 key
  (IP-7). The pipeline pins every pinnable layer at request start.
- `TightenableLayer.tighten(results)` re-decides completed results with the
  TM-R3 P-degrade thresholds (L2 threshold lowered by
  `P_DEGRADE_THRESHOLD_DELTA`) from the scores alone, without re-running the
  model.
- `Deadline` lets a windowed layer stop between windows once its TM-R2 budget
  is spent by raising `LayerBudgetExceeded`, which the pipeline records as a
  `timeout`. A stopped call frees its pool thread early (IP-7); its partial
  scores are never returned or cached. Windowed layers check a window's block
  before the deadline, so a block found in time is never lost (Step 5B.1 M-2).
- `view_results` turns window scores into per-view results for the windowed
  layers (L2, L3), including the production early-stop case.
- `scan_windows` (Step 5E) is the one window scan of L2 and L3: identical
  window texts in either view (the decoded view equal to the raw view, or a
  repeated window) are inferred once, unique texts are scored in batches of
  `batch_size` in view order (raw, then decoded), and after each batch the
  scores are taken in order: with `early_stop` the scan ends at the first
  window that reaches the threshold and the windows after it in that batch
  are discarded, so the reported scores equal a one-by-one scan; otherwise
  the deadline is checked after the batch. Batch size 1 is the Step 5B.1
  scan exactly (block check, then deadline, after every window).
- Per-window budgets (Step 5E.1, TM-R2 default calibrated, closes the Step
  5E audit M-1 and M-2): an L2 or L3 call on a bundle gets
  `per_window_budget_ms * max(1, unique_window_count)`, where
  `unique_window_count` is the number of distinct window texts of that
  layer's tokenizer plan over both views (`unique_window_count`), computed
  from the bundle before any inference. The layer's own `Deadline` and the
  pipeline's timer (`app.pipeline.GatewayRuntime.layer_budget_ms`) both use
  `windowed_budget_ms`, so they always agree. Padding a prompt or a document
  adds windows and therefore budget, so a long benign or padded input is no
  longer timed out after its first window (the `P-degrade` padding bypass).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from contracts.inspection import InspectionBundle, TextWindow
from contracts.layer_result import LayerResult


class LayerBudgetExceeded(Exception):
    """A layer stopped between windows because its TM-R2 budget was spent (recorded as `timeout`)."""


class Deadline:
    """Cooperative TM-R2 budget check inside one layer call. `budget_ms=None` never expires."""

    def __init__(self, budget_ms: float | None) -> None:
        self.budget_ms = budget_ms
        self.started = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0

    def check(self) -> None:
        if self.budget_ms is not None and self.elapsed_ms() > self.budget_ms:
            raise LayerBudgetExceeded(f"over the {self.budget_ms:g} ms budget after {self.elapsed_ms():.1f} ms")


@runtime_checkable
class IngressLayer(Protocol):
    """One ingress layer (L1, L2 or L3)."""

    name: str
    version: str
    enabled: bool

    @property
    def chroma_version(self) -> str | None: ...

    def inspect(self, bundle: InspectionBundle, *, degraded: bool = False) -> tuple[LayerResult, ...]: ...


@runtime_checkable
class PinnableLayer(Protocol):
    """A layer whose verdict depends on mutable state (L2: the active ChromaDB version)."""

    def pin(self) -> IngressLayer: ...


@runtime_checkable
class TightenableLayer(Protocol):
    """A layer whose completed results can be re-decided with P-degrade thresholds (TM-R3)."""

    def tighten(self, results: tuple[LayerResult, ...]) -> tuple[LayerResult, ...]: ...


def pin_layer(layer: IngressLayer) -> IngressLayer:
    """The request-scoped view of `layer` (IP-7): pinned when it supports pinning, else the layer itself."""
    return layer.pin() if isinstance(layer, PinnableLayer) and layer.enabled else layer


def unique_window_texts(views: tuple[tuple[str, tuple[TextWindow, ...]], ...]) -> list[str]:
    """Distinct window texts in scan order (raw view first); each is inferred at most once per call."""
    return list(dict.fromkeys(window.text for _, windows in views for window in windows))


def plan_views(bundle: InspectionBundle, tokenizer: str) -> tuple[tuple[str, tuple[TextWindow, ...]], ...]:
    """The (view, windows) pairs a windowed layer scans: raw view first, then the decoded view."""
    plan = bundle.plan_for(tokenizer)
    return (("raw_view", plan.raw_windows), ("decoded_view", plan.decoded_windows))


def unique_window_count(bundle: InspectionBundle, tokenizer: str) -> int:
    """Distinct window texts of `tokenizer`'s plan over both views: the inferences a full scan runs (Step 5E.1).

    Deterministic and known before any inference, so the per-window budget of
    a call is fixed when the call starts. A bundle with no plan for
    `tokenizer` counts 0 (the layer itself then fails on the missing plan).
    """
    try:
        return len(unique_window_texts(plan_views(bundle, tokenizer)))
    except KeyError:
        return 0


def unique_window_token_count(
    bundle: InspectionBundle, tokenizer: str, count_tokens: Callable[[str], int]
) -> tuple[int, int]:
    """(unique windows, total tokens) of `tokenizer`'s plan over both views, from the bundle alone (Step 5E.2).

    The same distinct window texts a full scan infers (`unique_window_texts`),
    so a decoded view equal to the raw view, or a window repeated by overlap or
    padding, is counted once, exactly as the layer scores it. `count_tokens`
    is the tokenizer limit's own counter (special tokens included), the one the
    IP-2 sub-window split used, so every unique window is at most the model's
    token limit and the total is the real inference input of a full scan. No
    model runs: it is known before any L2 or L3 call is submitted. A bundle
    with no plan for `tokenizer` counts (0, 0).
    """
    try:
        texts = unique_window_texts(plan_views(bundle, tokenizer))
    except KeyError:
        return 0, 0
    return len(texts), sum(count_tokens(text) for text in texts)


def windowed_budget_ms(per_window_ms: float, windows: int) -> float:
    """The TM-R2 budget of one windowed layer call: `per_window_ms * max(1, windows)` (Step 5E.1)."""
    if per_window_ms <= 0:
        raise ValueError("per_window_ms must be > 0")
    if windows < 0:
        raise ValueError("windows must be >= 0")
    return float(per_window_ms) * max(1, windows)


def scan_windows(
    views: tuple[tuple[str, tuple[TextWindow, ...]], ...],
    score_batch: Callable[[Sequence[str]], Sequence[float]],
    *,
    threshold: float,
    early_stop: bool,
    batch_size: int,
    deadline: Deadline,
) -> dict[str, float]:
    """Scores keyed by window text, scored in batches with the IP-3 early stop and the TM-R2 deadline."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    pending = unique_window_texts(views)
    scores: dict[str, float] = {}
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        values = list(score_batch(chunk))
        if len(values) != len(chunk):
            raise ValueError(f"the model returned {len(values)} scores for {len(chunk)} windows")
        for text, value in zip(chunk, values, strict=True):
            scores[text] = float(value)
            if early_stop and scores[text] >= threshold:
                return scores  # IP-3: the block is decided; later windows (also later in this batch) are not reported
        deadline.check()
    return scores


def view_results(
    layer: str,
    views: tuple[tuple[str, tuple[TextWindow, ...]], ...],
    scores: Mapping[str, float],
    threshold: float,
    latency_ms: float,
) -> tuple[LayerResult, ...]:
    """Per-view results of a windowed layer from its window scores (keyed by window text).

    A view is reported when every one of its windows was scored, or when the
    scored windows already reach `threshold` (the production early stop, IP-3):
    a view left incomplete without a block is not reported, so no partial scan
    is ever logged as `allow`.
    """
    results = []
    for view, windows in views:
        per_window = tuple(scores[w.text] for w in windows if w.text in scores)
        if not per_window:
            continue
        overall = max(per_window)
        blocks = overall >= threshold
        if blocks or len(per_window) == len(windows):
            results.append(
                LayerResult(
                    layer=layer,
                    view=view,
                    per_window_scores=per_window,
                    overall_score=overall,
                    verdict="block" if blocks else "allow",
                    latency_ms=latency_ms,
                )
            )
    return tuple(results)


@dataclass(frozen=True)
class DisabledLayer:
    """Placeholder for a layer switched off by configuration. The pipeline skips it."""

    name: str
    version: str = "disabled"
    enabled: bool = False

    @property
    def chroma_version(self) -> str | None:
        return None

    def inspect(self, bundle: InspectionBundle, *, degraded: bool = False) -> tuple[LayerResult, ...]:
        raise RuntimeError(f"{self.name} is disabled by configuration and must not be called")
