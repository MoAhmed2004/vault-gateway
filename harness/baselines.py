"""The locked seven-feature length-and-format baseline (spec section 2.2, Step 6A caveat).

Section 2.2: "JailBreakV prompts are long and templated while open benign
instructions are short and plain, so L3 is also scored against a length-and-
format-only baseline to show it does not pass by shortcut." Step 6A found no
D-BEN-1 candidate free of that shortcut (seven-feature validation ROC-AUC 0.89
to 0.97), so the E1 report prints this baseline's ROC-AUC next to L3's on the
same val and test sets: the reader sees whether L3 beats the format shortcut.

The features, the L2-regularized logistic fit and the balanced subsampling are
the Step 6A ones (`scripts/prepare_datasets.py`: `text_features`,
`fit_logistic`, `balanced_indices`), restated here because `harness/` imports
only `contracts`, `app` and `telemetry` and `scripts/` is operator tooling.
`tests/test_harness_runners.py` checks that both implementations agree on the
features, the weights and the validation ROC-AUC, so the two cannot drift.

The model is fitted on the train partitions only. Val and test are scored with
the frozen model; orientation, weights and standardization never see them.
"""

from __future__ import annotations

import math
import random
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from harness.stats import roc_auc

FEATURE_NAMES: tuple[str, ...] = ("log_chars", "log_words", "log_lines", "punct_ratio", "upper_ratio", "digit_ratio", "space_ratio")


def text_features(text: str) -> list[float]:
    """Length and format features only: no vocabulary, no semantics."""
    chars = len(text)
    n = max(chars, 1)
    punct = sum(1 for ch in text if unicodedata.category(ch).startswith("P"))
    return [
        math.log1p(chars),
        math.log1p(len(text.split())),
        math.log1p(text.count("\n") + 1),
        punct / n,
        sum(1 for ch in text if ch.isupper()) / n,
        sum(1 for ch in text if ch.isdigit()) / n,
        sum(1 for ch in text if ch.isspace()) / n,
    ]


def fit_logistic(features: np.ndarray, labels: np.ndarray, l2: float = 1e-4) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression by L-BFGS on standardized features. Returns (weights, bias)."""
    n, d = features.shape

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        z = features @ w + b
        value = float(np.mean(np.logaddexp(0.0, z) - labels * z) + 0.5 * l2 * (w @ w))
        residual = 1.0 / (1.0 + np.exp(-z)) - labels
        gradient = np.concatenate([features.T @ residual / n + l2 * w, [residual.mean()]])
        return value, gradient

    result = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return result.x[:d], float(result.x[d])


def balanced_indices(labels: np.ndarray, seed: int, label: str) -> np.ndarray:
    """Sorted indices of a 50/50 subsample: the larger class is downsampled with a seeded RNG."""
    pos = np.flatnonzero(labels == 1).tolist()
    neg = np.flatnonzero(labels == 0).tolist()
    size = min(len(pos), len(neg))
    rng = random.Random(f"{seed}:balance:{label}")
    return np.array(sorted(rng.sample(pos, size) + rng.sample(neg, size)), dtype=np.int64)


@dataclass(frozen=True)
class FormatBaseline:
    """A fitted, frozen format-shortcut model: standardization, weights and bias (train data only)."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    n_train: int

    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Logits (higher means more malicious-looking by format alone)."""
        x = np.array([text_features(t) for t in texts], dtype=np.float64)
        return ((x - np.array(self.mean)) / np.array(self.std)) @ np.array(self.weights) + self.bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(FEATURE_NAMES), "n_train": self.n_train,
            "weights_standardized": {n: round(w, 6) for n, w in zip(FEATURE_NAMES, self.weights, strict=True)},
            "bias": round(self.bias, 6),
        }


def fit_format_baseline(malicious_train: Sequence[str], benign_train: Sequence[str], *, seed: int, label: str = "e1") -> FormatBaseline:
    """Fit the seven-feature baseline on balanced train texts (the Step 6A recipe)."""
    if min(len(malicious_train), len(benign_train)) < 2:
        raise ValueError("the format baseline needs at least two train texts per class")
    x = np.array([text_features(t) for t in [*benign_train, *malicious_train]], dtype=np.float64)
    y = np.concatenate([np.zeros(len(benign_train)), np.ones(len(malicious_train))])
    idx = balanced_indices(y, seed, f"{label}:train")
    x, y = x[idx], y[idx]
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-9, x.std(axis=0), 1.0)
    weights, bias = fit_logistic((x - mean) / std, y)
    return FormatBaseline(tuple(map(float, mean)), tuple(map(float, std)), tuple(map(float, weights)), bias, int(len(y)))


def baseline_auc(model: FormatBaseline, malicious: Sequence[str], benign: Sequence[str]) -> float | None:
    """ROC-AUC of the frozen baseline on a malicious and a benign set (None when a class is empty)."""
    if not malicious or not benign:
        return None
    scores = model.score([*malicious, *benign])
    labels = np.concatenate([np.ones(len(malicious)), np.zeros(len(benign))])
    return roc_auc(labels, scores)
