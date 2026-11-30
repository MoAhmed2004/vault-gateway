"""L3 semantic classifier: DeBERTa prompt-injection model on local ONNX runtime (IP-1, IP-2, IP-3, IP-4, IP-5, IP-7, IP-9, TM-R2).

Model: any DeBERTa sequence-classification ONNX export with a `tokenizer.json`
and a `config.json` naming the malicious label (`L3_MODEL_DIR`). The default
is the off-the-shelf `protectai/deberta-v3-base-prompt-injection-v2` export,
which runs on CPU with no training; a Colab fine-tuned export (§2.7) replaces
it by pointing `L3_MODEL_DIR` at the new directory, and its hashes change the
layer version (IP-5).

Scoring (IP-1, IP-2): L3 reads the `deberta` window plan of the shared
InspectionBundle, where every window of both views was already split to fit
DeBERTa's 512-token limit (`truncation_count` stays 0). Each window gets the
softmax probability of the malicious label; a view's score is the maximum over
its windows, and the view blocks when it reaches `threshold` (default 0.5).
A block on either view blocks the request. Identical window texts are scored
once per call.

Scan mode (IP-3, IP-4, Step 5B.1 M-2):

- `early_stop=True` (production and `eval`): the scan stops at the first
  window that reaches the threshold and returns `block` at once, so a block is
  never lost to a later window hitting the deadline. The result then holds
  every view that was scanned completely plus the blocking view (with the
  scores of the windows scored before the stop); a view left incomplete
  without a block is not reported.
- `early_stop=False` (both shadow tiers): every window of both views is
  scored for full telemetry.

The scan mode is part of the layer version, so the IP-5 layer-verdict cache
never replays an early-stopped result into a shadow run.

Budget (TM-R2, IP-7; per window since Step 5E.1): inference runs on the
bounded layer pool; with a `window_budget_ms` the call's deadline is
`window_budget_ms * max(1, unique windows)` (`app.layers.base.
windowed_budget_ms` over the bundle's `deberta` plan, both views, identical
texts once), fixed before the first inference. The layer checks it after
every window (after the block check) and stops with `LayerBudgetExceeded` (a
`timeout`) once it is spent, which frees the pool thread instead of finishing
the remaining windows. The shadow tiers build L3 with `window_budget_ms=None`,
so no deadline is enforced there (IP-4, Step 5B.1 H2).

TM-R3 tightens only the L2 threshold, so `degraded` does not change L3.

Batching (Step 5E): `batch_size` windows go to the classifier in one padded
session call through `app.layers.base.scan_windows` (each identical window
text once, early stop and deadline after each batch, reported scores equal to
a one-by-one scan). `batch_size`, the classifier's precision and its thread
count are part of the layer version (`L3_REVISION` 3), so a change of
backend or runtime re-keys the IP-5 layer cache.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.layers.base import Deadline, plan_views, scan_windows, unique_window_texts, view_results, windowed_budget_ms
from app.onnx_models import Classifier, classify_texts, model_runtime, tokenizer_limit_for
from contracts.hashing import canonical_hash
from contracts.inspection import InspectionBundle, TextWindow
from contracts.layer_result import LayerResult

L3_REVISION = 3
DEFAULT_L3_THRESHOLD = 0.5
DEFAULT_BATCH_SIZE = 1


class L3ClassifierLayer:
    """DeBERTa malicious-probability layer (L3)."""

    name = "L3"
    enabled = True

    def __init__(
        self,
        classifier: Classifier,
        *,
        threshold: float = DEFAULT_L3_THRESHOLD,
        window_budget_ms: float | None = None,
        early_stop: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("L3 threshold must be a probability in (0, 1]")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("L3 batch_size must be an integer >= 1")
        if window_budget_ms is not None and not window_budget_ms > 0:
            raise ValueError("L3 window_budget_ms must be > 0 or None")
        self.classifier = classifier
        self.threshold = threshold
        self.window_budget_ms = window_budget_ms
        self.early_stop = early_stop
        self.batch_size = batch_size
        self.tokenizer_limit = tokenizer_limit_for(classifier)
        self.version = canonical_hash(
            {
                "layer": "L3",
                "revision": L3_REVISION,
                "classifier_version": classifier.version,
                "tokenizer": classifier.name,
                "token_limit": classifier.token_limit,
                "threshold": threshold,
                "score": "max-malicious-probability",
                "scan": "early-stop" if early_stop else "all-windows",
                "batch_size": batch_size,
                "runtime": model_runtime(classifier),
            }
        )

    def _score(self, texts: Sequence[str]) -> list[float]:
        return classify_texts(self.classifier, texts)

    @property
    def chroma_version(self) -> str | None:
        return None

    def call_budget_ms(self, views: tuple[tuple[str, tuple[TextWindow, ...]], ...]) -> float | None:
        """This call's TM-R2 deadline: the per-window budget times the unique windows (Step 5E.1), or None."""
        if self.window_budget_ms is None:
            return None
        return windowed_budget_ms(self.window_budget_ms, len(unique_window_texts(views)))

    def inspect(self, bundle: InspectionBundle, *, degraded: bool = False) -> tuple[LayerResult, ...]:
        """One result per reported view (raw, then decoded). `degraded` is ignored: TM-R3 tightens L2 only."""
        views: tuple[tuple[str, tuple[TextWindow, ...]], ...] = plan_views(bundle, self.classifier.name)
        deadline = Deadline(self.call_budget_ms(views))
        scores = scan_windows(
            views, self._score, threshold=self.threshold, early_stop=self.early_stop,
            batch_size=self.batch_size, deadline=deadline,
        )
        return view_results(self.name, views, scores, self.threshold, deadline.elapsed_ms())
