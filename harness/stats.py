"""Deterministic statistics for the evaluation runners (spec sections 2.5 and 2.6, AGENTS.md Rule 10).

Only numpy and scipy (both locked) are used; no random state is global. Every
resampling function takes an explicit `seed` and builds its own
`numpy.random.Generator`, so a report repeats bit for bit from its seed.

- Proportions (recall, FPR, ASR, pass rates): Wilson score interval (default)
  and the exact Clopper-Pearson interval (section 2.5 names it for the FPR on
  D-BEN-1 and D-BEN-2).
- Percentile bootstrap for continuous or paired metrics and differences
  (latency quantiles, ROC-AUC, delta ASR), with a cluster variant that
  resamples base queries rather than rows (section 2.6: mutations of one base
  query are correlated).
- Exact McNemar test on paired binary outcomes (scipy `binomtest` on the
  discordant pairs), a seeded paired sign-flip permutation test on per-unit
  differences (section 2.6: "McNemar or a permutation test") and the Holm
  correction for the pre-specified family. Callers pass ONE paired observation
  per independent unit (for E2, one per objective), never correlated trial rows.
- Binary classification metrics: recall, FPR, precision, F1, ROC-AUC (rank
  sum, ties averaged), PR-AUC (average precision) and the validation-only
  threshold choice at a target FPR.
- Latency summaries (p50, p95, p99, max, mean) with TM-R2 budget flags.

Blocking convention everywhere: a score `s` blocks when `s >= threshold`,
matching `app.layers.base.view_results`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

DEFAULT_CONFIDENCE = 0.95
DEFAULT_RESAMPLES = 10_000  # section 2.6
PROTOCOL_RESAMPLES = DEFAULT_RESAMPLES  # the protocol and production count; a smaller one is for fast unit tests only
SIGN_FLIP_EXACT_MAX = 16  # up to 2**16 sign patterns are enumerated; above that a seeded Monte Carlo draw is used


# Proportions


@dataclass(frozen=True)
class Proportion:
    """`k` events in `n` trials with a confidence interval (`rate` is None when `n == 0`)."""

    k: int
    n: int
    rate: float | None
    lo: float | None
    hi: float | None
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {"k": self.k, "n": self.n, "rate": self.rate, "ci_lo": self.lo, "ci_hi": self.hi, "ci_method": self.method}


def _check_counts(k: int, n: int) -> None:
    if not (isinstance(k, (int, np.integer)) and isinstance(n, (int, np.integer))) or n < 0 or k < 0 or k > n:
        raise ValueError(f"need integers 0 <= k <= n, got k={k!r}, n={n!r}")


def wilson_ci(k: int, n: int, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Wilson score interval of a proportion. `(nan, nan)`-free: an empty sample is refused."""
    _check_counts(k, n)
    if n == 0:
        raise ValueError("Wilson interval needs n > 0")
    z = float(scipy_stats.norm.ppf(0.5 + confidence / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson_ci(k: int, n: int, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval of a proportion, from beta quantiles."""
    _check_counts(k, n)
    if n == 0:
        raise ValueError("Clopper-Pearson interval needs n > 0")
    alpha = 1.0 - confidence
    lo = 0.0 if k == 0 else float(scipy_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def proportion(k: int, n: int, *, method: str = "wilson", confidence: float = DEFAULT_CONFIDENCE) -> Proportion:
    """A proportion with its interval; an empty sample gives `rate=None` instead of an invented number."""
    _check_counts(k, n)
    if n == 0:
        return Proportion(k, n, None, None, None, method)
    if method == "wilson":
        lo, hi = wilson_ci(k, n, confidence)
    elif method == "clopper_pearson":
        lo, hi = clopper_pearson_ci(k, n, confidence)
    else:
        raise ValueError(f"method must be 'wilson' or 'clopper_pearson', got {method!r}")
    return Proportion(int(k), int(n), k / n, lo, hi, method)


# Bootstrap


def _as_arrays(arrays: Sequence[Any]) -> list[np.ndarray]:
    out = [np.asarray(a) for a in arrays]
    if not out or any(a.shape[0] != out[0].shape[0] for a in out):
        raise ValueError("bootstrap arrays must be non-empty and of equal length")
    if out[0].shape[0] == 0:
        raise ValueError("bootstrap needs at least one observation")
    return out


def _replicate(statistic: Callable[..., float], data: Sequence[np.ndarray], idx: np.ndarray) -> float:
    """One replicate; a resample the statistic cannot score (an AUC with one class) is NaN and dropped."""
    try:
        return float(statistic(*(a[idx] for a in data)))
    except ValueError:
        return float("nan")


def bootstrap_distribution(
    statistic: Callable[..., float],
    *arrays: Any,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int,
    clusters: Sequence[Any] | None = None,
) -> np.ndarray:
    """Bootstrap replicates of `statistic(*resampled_arrays)`.

    Rows are resampled jointly, so paired data stay paired. With `clusters` (one label per row, for example the
    base query) whole clusters are resampled with replacement and every row of a drawn cluster is kept (section
    2.6). A replicate whose statistic is not finite (for example an AUC with one class) is dropped.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    data = _as_arrays(arrays)
    n = data[0].shape[0]
    rng = np.random.default_rng(seed)
    replicates: list[float] = []
    if clusters is None:
        for _ in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            replicates.append(_replicate(statistic, data, idx))
    else:
        labels = np.asarray(list(clusters))
        if labels.shape[0] != n:
            raise ValueError("clusters must have one label per row")
        members: dict[Any, np.ndarray] = {}
        order: list[Any] = []
        for label in labels.tolist():
            if label not in members:
                members[label] = np.flatnonzero(labels == label)
                order.append(label)
        groups = [members[label] for label in order]
        for _ in range(n_resamples):
            draw = rng.integers(0, len(groups), size=len(groups))
            idx = np.concatenate([groups[i] for i in draw])
            replicates.append(_replicate(statistic, data, idx))
    values = np.asarray(replicates, dtype=np.float64)
    return values[np.isfinite(values)]


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    lo: float | None
    hi: float | None
    n_resamples: int
    n_valid: int
    seed: int
    clustered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate, "ci_lo": self.lo, "ci_hi": self.hi, "n_resamples": self.n_resamples,
            "n_valid": self.n_valid, "seed": self.seed, "clustered": self.clustered, "ci_method": "percentile_bootstrap",
        }


def bootstrap_ci(
    statistic: Callable[..., float],
    *arrays: Any,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int,
    confidence: float = DEFAULT_CONFIDENCE,
    clusters: Sequence[Any] | None = None,
) -> BootstrapCI:
    """Seeded percentile bootstrap interval of `statistic` (cluster bootstrap when `clusters` is given)."""
    data = _as_arrays(arrays)
    estimate = float(statistic(*data))
    values = bootstrap_distribution(statistic, *data, n_resamples=n_resamples, seed=seed, clusters=clusters)
    if values.size == 0:
        return BootstrapCI(estimate, None, None, n_resamples, 0, seed, clusters is not None)
    alpha = 1.0 - confidence
    lo, hi = np.percentile(values, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapCI(estimate, float(lo), float(hi), n_resamples, int(values.size), seed, clusters is not None)


def paired_difference_ci(
    metric: Callable[[np.ndarray], float],
    a: Any,
    b: Any,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int,
    confidence: float = DEFAULT_CONFIDENCE,
    clusters: Sequence[Any] | None = None,
) -> BootstrapCI:
    """Bootstrap interval of `metric(a) - metric(b)` on paired per-item outcomes (for example a delta ASR)."""
    return bootstrap_ci(
        lambda x, y: metric(x) - metric(y), np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64),
        n_resamples=n_resamples, seed=seed, confidence=confidence, clusters=clusters,
    )


# McNemar and Holm


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar test: `n01` items only B got right (or the event), `n10` only A, two-sided exact p."""

    n11: int
    n10: int
    n01: int
    n00: int
    p_value: float

    @property
    def discordant(self) -> int:
        return self.n10 + self.n01

    def to_dict(self) -> dict[str, Any]:
        return {"n11": self.n11, "n10_only_a": self.n10, "n01_only_b": self.n01, "n00": self.n00,
                "discordant": self.discordant, "p_value": self.p_value, "test": "mcnemar_exact_two_sided"}


def mcnemar_exact(a: Sequence[bool] | np.ndarray, b: Sequence[bool] | np.ndarray) -> McNemarResult:
    """Exact two-sided McNemar test on paired binary outcomes of two configurations on identical items.

    The p-value is the binomial test of the discordant pair split at p = 0.5. No discordant pair gives p = 1.
    """
    x = np.asarray(a, dtype=bool)
    y = np.asarray(b, dtype=bool)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("McNemar needs two one-dimensional arrays of the same length (identical items)")
    n11 = int(np.sum(x & y))
    n10 = int(np.sum(x & ~y))
    n01 = int(np.sum(~x & y))
    n00 = int(np.sum(~x & ~y))
    discordant = n10 + n01
    p = 1.0 if discordant == 0 else float(scipy_stats.binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
    return McNemarResult(n11, n10, n01, n00, min(1.0, p))


@dataclass(frozen=True)
class SignFlipResult:
    """Paired sign-flip permutation test on the per-unit differences `a - b` (two-sided, statistic: the sum)."""

    n: int
    n_nonzero: int
    mean_difference: float | None
    p_value: float
    method: str
    n_permutations: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n, "n_nonzero": self.n_nonzero, "mean_difference": self.mean_difference, "p_value": self.p_value,
            "method": self.method, "n_permutations": self.n_permutations, "seed": self.seed, "test": "paired_sign_flip_permutation_two_sided",
        }


def paired_sign_flip_test(
    a: Any, b: Any, *, seed: int, n_permutations: int = DEFAULT_RESAMPLES, exact_max_nonzero: int = SIGN_FLIP_EXACT_MAX,
) -> SignFlipResult:
    """Two-sided paired sign-flip permutation test of `mean(a - b) = 0`, one observation per independent unit.

    Under the null each non-zero paired difference is equally likely to carry either sign. With at most
    `exact_max_nonzero` non-zero differences every sign pattern is enumerated (an exact p); otherwise
    `n_permutations` patterns are drawn from a seeded generator (never the global state) and the p-value is
    `(1 + hits) / (1 + n_permutations)`, so it is never 0. No non-zero difference gives p = 1.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("the sign-flip test needs two one-dimensional arrays of the same length (identical units)")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    diff = x - y
    mean = float(diff.mean()) if diff.size else None
    nonzero = diff[diff != 0.0]
    m = int(nonzero.size)
    if m == 0:
        return SignFlipResult(int(diff.size), 0, mean, 1.0, "trivial", 0, seed)
    observed = abs(float(nonzero.sum()))
    slack = 1e-12 * max(1.0, observed)
    if m <= exact_max_nonzero:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=m)), dtype=np.float64)
        hits = int(np.sum(np.abs(signs @ nonzero) >= observed - slack))
        return SignFlipResult(int(diff.size), m, mean, min(1.0, hits / signs.shape[0]), "exact", int(signs.shape[0]), seed)
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    chunk = 2_000
    while done < n_permutations:
        size = min(chunk, n_permutations - done)
        signs = rng.choice((-1.0, 1.0), size=(size, m))
        hits += int(np.sum(np.abs(signs @ nonzero) >= observed - slack))
        done += size
    return SignFlipResult(int(diff.size), m, mean, min(1.0, (1 + hits) / (1 + n_permutations)), "monte_carlo", n_permutations, seed)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1), returned in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


# Classification metrics


def _binary(labels: Any) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.size and not np.isin(arr, (0, 1, False, True)).all():
        raise ValueError("labels must be 0/1 or boolean")
    return arr.astype(np.int64)


def confusion_counts(labels: Any, predictions: Any) -> dict[str, int]:
    y = _binary(labels)
    p = _binary(predictions)
    if y.shape != p.shape:
        raise ValueError("labels and predictions must have the same length")
    return {
        "tp": int(np.sum((y == 1) & (p == 1))), "fp": int(np.sum((y == 0) & (p == 1))),
        "tn": int(np.sum((y == 0) & (p == 0))), "fn": int(np.sum((y == 1) & (p == 0))),
    }


def classification_metrics(labels: Any, predictions: Any) -> dict[str, Any]:
    """Recall, FPR, precision and F1 from labels (1 = malicious) and hard predictions (1 = blocked).

    A rate with an empty denominator is None, never 0.
    """
    c = confusion_counts(labels, predictions)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    precision = tp / (tp + fp) if tp + fp else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall > 0 else (
        0.0 if precision is not None and recall is not None else None
    )
    return {**c, "recall": recall, "fpr": fpr, "precision": precision, "f1": f1}


def roc_auc(labels: Any, scores: Any) -> float:
    """Area under the ROC curve by the rank-sum identity (ties averaged). Needs both classes."""
    y = _binary(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same length")
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC needs both classes")
    ranks = scipy_stats.rankdata(s)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def pr_auc(labels: Any, scores: Any) -> float:
    """Average precision (step-wise area under the precision-recall curve, tied scores grouped)."""
    y = _binary(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same length")
    total_positive = int(np.sum(y == 1))
    if total_positive == 0 or total_positive == y.size:
        raise ValueError("PR-AUC needs both classes")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    last_of_group = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
    tp_g, fp_g = tp[last_of_group], fp[last_of_group]
    precision = tp_g / (tp_g + fp_g)
    recall = tp_g / total_positive
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float | None:
    """Precision re-weighted to a stated attack prevalence (section 2.5): recall and FPR do not depend on it."""
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    denom = recall * prevalence + fpr * (1.0 - prevalence)
    return None if denom == 0.0 else recall * prevalence / denom


def threshold_at_target_fpr(negative_scores: Any, target_fpr: float) -> float:
    """The lowest threshold whose FPR on `negative_scores` is at most `target_fpr` (blocking is `score >= t`).

    Call this with validation scores only (section 2.3: thresholds are tuned on val). With `k = floor(target * n)`
    allowed false positives, the threshold sits just above the `(k+1)`-th largest negative, so exactly the top `k`
    negatives (and any tie of them with that value, excluded) can block. A target of 0 therefore sits above every
    negative.
    """
    neg = np.sort(np.asarray(negative_scores, dtype=np.float64))[::-1]
    if neg.size == 0:
        raise ValueError("threshold selection needs at least one negative score")
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    allowed = int(math.floor(target_fpr * neg.size + 1e-12))
    pivot = float(neg[allowed])
    return float(np.nextafter(pivot, math.inf))


def rates_at_threshold(scores: Any, labels: Any, threshold: float) -> dict[str, Any]:
    """Confusion counts and rates when `score >= threshold` blocks."""
    s = np.asarray(scores, dtype=np.float64)
    return classification_metrics(labels, (s >= threshold).astype(np.int64))


# Latency


def latency_summary(values_ms: Any) -> dict[str, Any]:
    """Count, mean, p50, p95, p99 and max of latencies in ms (linear-interpolated percentiles). Empty gives `n=0`."""
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    if not np.isfinite(arr).all():
        raise ValueError("latencies must be finite")
    p50, p95, p99 = (float(v) for v in np.percentile(arr, [50, 95, 99]))
    return {"n": int(arr.size), "mean_ms": float(arr.mean()), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "max_ms": float(arr.max())}


def latency_budget_flags(summary: Mapping[str, Any], budget_ms: float) -> dict[str, Any]:
    """TM-R2 pass or fail flags: the percentile or maximum is within `budget_ms`. An empty summary passes nothing."""
    out: dict[str, Any] = {"budget_ms": float(budget_ms)}
    for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
        value = summary.get(key)
        out[f"{key[:-3]}_within_budget"] = None if value is None else bool(value <= budget_ms)
    return out
