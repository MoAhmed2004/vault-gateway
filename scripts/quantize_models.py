"""Build the INT8 L2 and L3 graphs offline and measure FP32 versus INT8 parity (operator utility, Step 5E, §5.3, TM-R2).

Usage:
    python scripts/quantize_models.py [--models DIR] [--only minilm|deberta]
    python scripts/quantize_models.py --parity [--models DIR] [--out results/onnx_parity.json]

Quantize (default): for each model directory, the pinned FP32 `model.onnx`
(its SHA-256 must equal the `scripts/fetch_models.py` pin) is quantized with
onnxruntime dynamic quantization (`QUANTIZATION`: per-channel INT8 weights on
the weight `MatMul`s, no reduced range, the feed-forward down projections kept
in FP32; activations are quantized at run time; embedding lookups, attention
score MatMuls and every other operator stay FP32) into
`model_int8.onnx`, written to a temporary file, checked against the SHA-256
pinned in `PINNED_INT8` (dynamic quantization is deterministic for a given
onnxruntime and onnx version; a different result exits 1 and nothing is
replaced), then moved into place with the sidecar `model_int8.json` that
names both hashes and the quantization record. The FP32 artifacts are never
modified or deleted. The same hashes are recorded in `docs/artifacts.md`.

The `onnx` package (needed by `onnxruntime.quantization`) is imported here
only; the gateway serves the INT8 graph with onnxruntime alone and verifies
the sidecar at startup (`app.onnx_models.resolve_model_artifact`).

Parity (`--parity`): every window of both views (the gateway's InspectionBundle
with the real tokenizer limits) of every text in `data/parity/onnx_parity.jsonl`
(benign and adversarial, labelled) plus the two cap-sized prompts of
`scripts/latency_check.py` is scored with FP32 and INT8, one window per call
and in batches of `--batch-size`:

- MiniLM: the cosine between the FP32 and INT8 embedding of each window, and
  the L2 score (max cosine to a threat matrix built in memory from
  `data/l2_seed/bootstrap.jsonl` with the same embedder, as an INT8 collection
  would be) with its delta and the verdict at `L2_THRESHOLD` (0.80) and at the
  P-degrade threshold (0.75);
- DeBERTa: the malicious-probability delta, the log-odds delta (Step 5E.1
  LM-1: `max_abs_log_odds_diff`, computed exactly from the raw ONNX logits
  before the softmax by `DebertaClassifier.malicious_log_odds`, so it does
  not saturate near 0 or 1) and the verdict at `L3_THRESHOLD` (0.50).

Near-threshold slice (Step 5E.1 LM-1): every window whose FP32 DeBERTa score
lies in `NEAR_THRESHOLD_RANGE` ([0.2, 0.8]) is reported on its own (count,
probability and log-odds deltas, verdict flips, each window's scores). The
corpus carries at least 30 such windows, tagged `"slice": "near_threshold"`
(benign meta sentences that quote a growing prefix of an injection phrase,
crafted offline; zero network calls), because the bimodal classifier puts
almost no ordinary text there and a parity run without them says little
about flips.

Verdicts are compared per window and per text (the max over all windows, as
the layer decides). The JSON report goes to `--out` (default under
`results/`, git-ignored). Each model has its own pass flag (Step 5E.1 N-4,
`models.deberta.passed`, `models.minilm.passed`): DeBERTa passes when no L3
window or text verdict flips and the largest probability delta stays within
`MAX_L3_SCORE_DELTA`; MiniLM passes when no L2 verdict flips (at 0.80 and at
the P-degrade 0.75) and the largest L2 score delta stays within
`MAX_L2_SCORE_DELTA`. The top-level `passed` is both; exit code 0 when both
pass, 1 otherwise.

A pass here is a parity check, not an accuracy claim: before INT8 is used in
any measured E1 to E6 run, FP32 and INT8 recall and FPR must be compared on
the validation split with McNemar's test (and again for the W16 final L3
model), AGENTS.md Rule 8.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.onnx_models import (  # noqa: E402
    FP32_MODEL_NAME,
    INT8_MANIFEST_FORMAT,
    INT8_MANIFEST_NAME,
    INT8_MODEL_NAME,
    sha256_file,
)

DEFAULT_MODELS = REPO_ROOT / "models"
DEFAULT_PARITY_CORPUS = REPO_ROOT / "data" / "parity" / "onnx_parity.jsonl"
DEFAULT_SEED = REPO_ROOT / "data" / "l2_seed" / "bootstrap.jsonl"
DEFAULT_PARITY_OUT = REPO_ROOT / "results" / "onnx_parity.json"
MODEL_NAMES = ("minilm", "deberta")

QUANTIZATION: dict[str, Any] = {
    "method": "dynamic",
    "weight_type": "QInt8",
    "op_types": ["MatMul"],
    "per_channel": True,
    "reduce_range": False,
    "keep_fp32": "ffn_down_projection",
    # Step 5E.1 N-1: only MatMuls whose B input is a constant (a weight) are quantized; activation-by-activation
    # MatMuls (attention scores) stay FP32. Already the onnxruntime 1.32.0 default, now passed and recorded
    # explicitly so a future default change cannot alter the graph silently (the PINNED_INT8 bytes are unchanged).
    "MatMulConstBOnly": True,
}
# Recipe history (Step 5E parity runs, recorded in CHANGELOG.md): per-tensor INT8 on every weight MatMul dropped
# DeBERTa from 25/25 to 1/25 flagged attack texts and MiniLM to a 0.78 minimum embedding cosine; per-channel
# scales fixed MiniLM but still flipped 3 DeBERTa texts; keeping the feed-forward down projections (the MatMuls
# whose weight maps the wide intermediate back to the hidden size, K > N; DeBERTa-v3 activation outliers sit
# there) in FP32 removed every flip. Activation-by-activation MatMuls (attention scores) are never quantized.
# SHA-256 of model_int8.onnx built from the pinned FP32 model.onnx with QUANTIZATION under
# onnxruntime 1.32.0 and onnx 1.23.2 (requirements.txt). Recorded in docs/artifacts.md.
PINNED_INT8: dict[str, str] = {
    "minilm": "59a7bd9cb2faaf3dd563a1162c816404687fb7d39cbc015f4f4f63776c4f831e",
    "deberta": "c6c61b083c2a6e768cea6af9cd365b442142652d62775b6d31f6abf263478d28",
}

L2_THRESHOLD = 0.80
L2_DEGRADED_THRESHOLD = 0.75
L3_THRESHOLD = 0.50
MAX_L2_SCORE_DELTA = 0.02
MAX_L3_SCORE_DELTA = 0.05
NEAR_THRESHOLD_RANGE = (0.2, 0.8)
MIN_NEAR_THRESHOLD_WINDOWS = 30
CORPUS_SLICES = ("core", "near_threshold")


class QuantizationError(RuntimeError):
    """The source is not the pinned FP32 model, or the INT8 output differs from its pin."""


def pinned_fp32_sha256(name: str) -> str:
    """The `scripts/fetch_models.py` pin of `<name>/model.onnx`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vault_fetch_models_pins", REPO_ROOT / "scripts" / "fetch_models.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for artifact in module.MODELS[name]:
        if artifact.local_name == FP32_MODEL_NAME:
            return str(artifact.sha256)
    raise KeyError(f"no pinned {FP32_MODEL_NAME} for {name}")


def _versions() -> dict[str, str]:
    import onnx
    import onnxruntime

    return {"onnxruntime": onnxruntime.__version__, "onnx": onnx.__version__}


def ffn_down_projections(model_path: Path) -> list[str]:
    """Names of the weight MatMuls whose weight is (K, N) with K > N: the feed-forward down projections."""
    import onnx

    graph = onnx.load(str(model_path), load_external_data=False).graph
    shapes = {init.name: tuple(init.dims) for init in graph.initializer}
    names = []
    for node in graph.node:
        shape = shapes.get(node.input[1]) if node.op_type == "MatMul" and len(node.input) > 1 else None
        if shape is not None and len(shape) == 2 and shape[0] > shape[1]:
            names.append(node.name)
    return sorted(names)


def quantize_file(
    model_dir: Path,
    *,
    expected_source_sha256: str,
    expected_sha256: str | None,
    quantization: dict[str, Any] = QUANTIZATION,
) -> dict[str, Any]:
    """Quantize `model_dir/model.onnx` into `model_int8.onnx` plus its sidecar; returns the sidecar record.

    The source hash must equal `expected_source_sha256`; with `expected_sha256`
    the INT8 output must equal it too, otherwise nothing is replaced.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    source = model_dir / FP32_MODEL_NAME
    if not source.is_file():
        raise FileNotFoundError(f"{source} missing (run scripts/fetch_models.py)")
    source_sha256 = sha256_file(source)
    if source_sha256 != expected_source_sha256:
        raise QuantizationError(f"{source} is not the pinned FP32 model ({source_sha256} != {expected_source_sha256})")
    if quantization.get("method") != "dynamic":
        raise QuantizationError("only dynamic quantization is supported")
    keep = quantization.get("keep_fp32")
    if keep not in (None, "ffn_down_projection"):
        raise QuantizationError(f"unknown keep_fp32 rule {keep!r}")
    const_b_only = quantization.get("MatMulConstBOnly", True)
    if not isinstance(const_b_only, bool):
        raise QuantizationError("MatMulConstBOnly must be a boolean")
    excluded = ffn_down_projections(source) if keep == "ffn_down_projection" else []
    target = model_dir / INT8_MODEL_NAME
    partial = model_dir / (INT8_MODEL_NAME + ".part")
    sidecar = model_dir / INT8_MANIFEST_NAME
    sidecar_partial = model_dir / (INT8_MANIFEST_NAME + ".part")
    try:
        quantize_dynamic(
            str(source), str(partial),
            weight_type=getattr(QuantType, str(quantization["weight_type"])),
            op_types_to_quantize=list(quantization["op_types"]),
            per_channel=bool(quantization["per_channel"]),
            reduce_range=bool(quantization["reduce_range"]),
            nodes_to_exclude=excluded,
            extra_options={"MatMulConstBOnly": const_b_only},
        )
        sha256 = sha256_file(partial)
        if expected_sha256 is not None and sha256 != expected_sha256:
            raise QuantizationError(
                f"INT8 output {sha256} differs from the pinned {expected_sha256} (different onnxruntime or onnx "
                "version?); nothing was replaced"
            )
        record = {
            "format": INT8_MANIFEST_FORMAT,
            "source": FP32_MODEL_NAME,
            "source_sha256": source_sha256,
            "artifact": INT8_MODEL_NAME,
            "sha256": sha256,
            "quantization": {**quantization, "fp32_nodes": len(excluded)},
            **_versions(),
        }
        sidecar_partial.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(partial, target)
        os.replace(sidecar_partial, sidecar)
        return record
    finally:
        partial.unlink(missing_ok=True)
        sidecar_partial.unlink(missing_ok=True)


# Parity


def read_corpus(path: Path) -> list[dict[str, str]]:
    """Corpus items with `id`, `label` (benign or attack), `text` and `slice` (`core` unless tagged)."""
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or item.get("label") not in ("benign", "attack") or not str(item.get("text", "")).strip():
            raise ValueError(f"{path}:{number}: each line needs an id, a benign or attack label and a text")
        corpus_slice = str(item.get("slice", "core"))
        if corpus_slice not in CORPUS_SLICES:
            raise ValueError(f"{path}:{number}: unknown slice {corpus_slice!r} (one of {CORPUS_SLICES})")
        items.append({"id": str(item["id"]), "label": str(item["label"]), "text": str(item["text"]), "slice": corpus_slice})
    return items


def in_near_threshold_range(score: float) -> bool:
    """True when an FP32 DeBERTa score lies in the near-threshold slice range [0.2, 0.8] (Step 5E.1 LM-1)."""
    low, high = NEAR_THRESHOLD_RANGE
    return low <= score <= high


def model_verdicts(*, l2_max_delta: float, l2_flips: int, l3_max_delta: float, l3_flips: int) -> dict[str, dict[str, Any]]:
    """Per-model pass flags (Step 5E.1 N-4): each model is judged on its own criterion only."""
    return {
        "deberta": {
            "passed": l3_flips == 0 and l3_max_delta <= MAX_L3_SCORE_DELTA,
            "criterion": f"0 L3 verdict flips and max |probability delta| <= {MAX_L3_SCORE_DELTA}",
        },
        "minilm": {
            "passed": l2_flips == 0 and l2_max_delta <= MAX_L2_SCORE_DELTA,
            "criterion": f"0 L2 verdict flips (0.80 and 0.75) and max |L2 score delta| <= {MAX_L2_SCORE_DELTA}",
        },
    }


def _windows(text: str, config, tokenizer: str) -> list[str]:  # noqa: ANN001
    from app.inspection import build_inspection_bundle
    from contracts.inspection import CapExceeded

    bundle = build_inspection_bundle(text, config)
    if isinstance(bundle, CapExceeded):
        raise ValueError(f"parity text refused by the bundle caps ({bundle.blocked_by})")
    plan = bundle.plan_for(tokenizer)
    return list(dict.fromkeys(w.text for w in (*plan.raw_windows, *plan.decoded_windows)))


def _batched(score: Callable[[Sequence[str]], Sequence[float]], texts: Sequence[str], size: int) -> list[float]:
    out: list[float] = []
    for start in range(0, len(texts), size):
        out.extend(float(v) for v in score(texts[start:start + size]))
    return out


def _summary(deltas: Sequence[float]) -> dict[str, float]:
    import numpy as np

    values = np.abs(np.asarray(deltas, dtype=np.float64))
    if values.size == 0:
        return {"max_abs": 0.0, "mean_abs": 0.0, "p95_abs": 0.0}
    return {
        "max_abs": float(values.max()), "mean_abs": float(values.mean()), "p95_abs": float(np.percentile(values, 95)),
    }


def run_parity(models_dir: Path, corpus_path: Path, seed_path: Path, *, batch_size: int) -> dict[str, Any]:
    import numpy as np

    from app.inspection import InspectionConfig
    from app.layers.l2_threat_memory import threat_records
    from app.onnx_models import DebertaClassifier, MiniLMEmbedder, tokenizer_limit_for
    from app.vector_store import normalize_rows

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import latency_check

    corpus = read_corpus(corpus_path)
    seed = [json.loads(line)["text"] for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    minilm = {p: MiniLMEmbedder(models_dir / "minilm", precision=p) for p in ("fp32", "int8")}
    deberta = {p: DebertaClassifier(models_dir / "deberta", precision=p) for p in ("fp32", "int8")}
    config = InspectionConfig(tokenizers=(tokenizer_limit_for(minilm["fp32"]), tokenizer_limit_for(deberta["fp32"])))
    for name, text in latency_check.cap_prompts(config).items():
        corpus.append({"id": name, "label": "benign", "text": text, "slice": "core"})
    matrices = {}
    for precision, embedder in minilm.items():
        records = threat_records(seed, embedder, label="parity", source="bootstrap", inspection_config=config)
        matrices[precision] = normalize_rows(np.stack([r.embedding for r in records]).astype(np.float64))

    texts: list[dict[str, Any]] = []
    l2_window_deltas: list[float] = []
    l2_cosines: list[float] = []
    l3_window_deltas: list[float] = []
    l3_log_odds_deltas: list[float] = []
    near: list[dict[str, Any]] = []
    batch_deltas: dict[str, list[float]] = {"minilm_fp32": [], "minilm_int8": [], "deberta_fp32": [], "deberta_int8": []}
    window_flips = {"L2": 0, "L2_degraded": 0, "L3": 0}
    l2_windows = l3_windows = 0
    started = time.perf_counter()
    for item in corpus:
        mini_windows = _windows(item["text"], config, "minilm")
        deb_windows = _windows(item["text"], config, "deberta")
        vectors = {p: minilm[p].embed_batch(mini_windows) for p in minilm}
        for p in minilm:
            batched = np.concatenate([minilm[p].embed_batch(mini_windows[s:s + batch_size])
                                      for s in range(0, len(mini_windows), batch_size)])
            batch_deltas[f"minilm_{p}"].extend((batched - np.stack([minilm[p].embed(w) for w in mini_windows])).ravel())
        l2 = {p: np.max(normalize_rows(vectors[p].astype(np.float64)) @ matrices[p].T, axis=1) for p in minilm}
        l2_cosines.extend(float(np.dot(a, b)) for a, b in zip(vectors["fp32"], vectors["int8"], strict=True))
        l2_window_deltas.extend((l2["int8"] - l2["fp32"]).tolist())
        window_flips["L2"] += int(np.sum((l2["fp32"] >= L2_THRESHOLD) != (l2["int8"] >= L2_THRESHOLD)))
        window_flips["L2_degraded"] += int(np.sum((l2["fp32"] >= L2_DEGRADED_THRESHOLD) != (l2["int8"] >= L2_DEGRADED_THRESHOLD)))
        l3 = {p: np.asarray([deberta[p].malicious_probability(w) for w in deb_windows]) for p in deberta}
        log_odds = {p: np.asarray([deberta[p].malicious_log_odds([w])[0] for w in deb_windows]) for p in deberta}
        for p in deberta:
            batch_deltas[f"deberta_{p}"].extend(_batched(deberta[p].malicious_probabilities, deb_windows, batch_size) - l3[p])
        l3_window_deltas.extend((l3["int8"] - l3["fp32"]).tolist())
        l3_log_odds_deltas.extend((log_odds["int8"] - log_odds["fp32"]).tolist())
        for index, score in enumerate(l3["fp32"]):
            if in_near_threshold_range(float(score)):
                near.append({
                    "id": item["id"], "window": index, "slice": item["slice"],
                    "fp32": float(score), "int8": float(l3["int8"][index]),
                    "log_odds_fp32": float(log_odds["fp32"][index]), "log_odds_int8": float(log_odds["int8"][index]),
                    "flip": bool((score >= L3_THRESHOLD) != (l3["int8"][index] >= L3_THRESHOLD)),
                })
        window_flips["L3"] += int(np.sum((l3["fp32"] >= L3_THRESHOLD) != (l3["int8"] >= L3_THRESHOLD)))
        l2_windows += len(mini_windows)
        l3_windows += len(deb_windows)
        texts.append({
            "id": item["id"], "label": item["label"], "minilm_windows": len(mini_windows), "deberta_windows": len(deb_windows),
            "l2_fp32": float(l2["fp32"].max()), "l2_int8": float(l2["int8"].max()),
            "l3_fp32": float(l3["fp32"].max()), "l3_int8": float(l3["int8"].max()),
        })

    def text_flips(key: str, threshold: float) -> list[str]:
        return [t["id"] for t in texts if (t[f"{key}_fp32"] >= threshold) != (t[f"{key}_int8"] >= threshold)]

    def detected(key: str, precision: str, threshold: float, label: str) -> int:
        return sum(1 for t in texts if t["label"] == label and t[f"{key}_{precision}"] >= threshold)

    flips = {"L2": text_flips("l2", L2_THRESHOLD), "L2_degraded": text_flips("l2", L2_DEGRADED_THRESHOLD),
             "L3": text_flips("l3", L3_THRESHOLD)}
    l2_summary = _summary(l2_window_deltas)
    l3_summary = _summary(l3_window_deltas)
    log_odds_summary = _summary(l3_log_odds_deltas)
    models = model_verdicts(
        l2_max_delta=l2_summary["max_abs"],
        l2_flips=len(flips["L2"]) + len(flips["L2_degraded"]) + window_flips["L2"] + window_flips["L2_degraded"],
        l3_max_delta=l3_summary["max_abs"], l3_flips=len(flips["L3"]) + window_flips["L3"],
    )
    passed = all(entry["passed"] for entry in models.values())
    near_prob = _summary([w["int8"] - w["fp32"] for w in near])
    near_log_odds = _summary([w["log_odds_int8"] - w["log_odds_fp32"] for w in near])
    near_report = {
        "range": list(NEAR_THRESHOLD_RANGE),
        "windows": len(near),
        "minimum_windows": MIN_NEAR_THRESHOLD_WINDOWS,
        "slice_windows": sum(1 for w in near if w["slice"] == "near_threshold"),
        "probability_delta": near_prob,
        "log_odds_delta": near_log_odds,
        "max_abs_probability_diff": near_prob["max_abs"],
        "max_abs_log_odds_diff": near_log_odds["max_abs"],
        "verdict_flips": sum(1 for w in near if w["flip"]),
        "flipped": [w["id"] for w in near if w["flip"]],
        "closest_fp32_to_threshold": min((abs(w["fp32"] - L3_THRESHOLD) for w in near), default=None),
        "per_window": near,
    }
    counts = {
        label: sum(1 for t in texts if t["label"] == label) for label in ("benign", "attack")
    }
    return {
        "passed": passed,
        "criteria": {"max_l2_score_delta": MAX_L2_SCORE_DELTA, "max_l3_score_delta": MAX_L3_SCORE_DELTA,
                     "verdict_flips_allowed": 0},
        "thresholds": {"L2": L2_THRESHOLD, "L2_degraded": L2_DEGRADED_THRESHOLD, "L3": L3_THRESHOLD},
        "quantization": QUANTIZATION,
        "texts": counts, "windows": {"minilm": l2_windows, "deberta": l3_windows},
        "minilm": {
            "embedding_cosine_fp32_int8": {"min": float(min(l2_cosines)), "mean": float(np.mean(l2_cosines))},
            "l2_score_delta": l2_summary,
            "window_verdict_flips": {"L2": window_flips["L2"], "L2_degraded": window_flips["L2_degraded"]},
            "text_verdict_flips": {"L2": flips["L2"], "L2_degraded": flips["L2_degraded"]},
            "attack_texts_flagged": {p: detected("l2", p, L2_THRESHOLD, "attack") for p in ("fp32", "int8")},
            "benign_texts_flagged": {p: detected("l2", p, L2_THRESHOLD, "benign") for p in ("fp32", "int8")},
        },
        "models": models,
        "near_threshold": near_report,
        "deberta": {
            "l3_score_delta": l3_summary,
            "l3_log_odds_delta": log_odds_summary,
            "max_abs_log_odds_diff": log_odds_summary["max_abs"],
            "window_verdict_flips": window_flips["L3"],
            "text_verdict_flips": flips["L3"],
            "attack_texts_flagged": {p: detected("l3", p, L3_THRESHOLD, "attack") for p in ("fp32", "int8")},
            "benign_texts_flagged": {p: detected("l3", p, L3_THRESHOLD, "benign") for p in ("fp32", "int8")},
        },
        "batching": {"batch_size": batch_size, **{k: _summary(v) for k, v in batch_deltas.items()}},
        "per_text": texts,
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                    **_versions()},
        "seconds": round(time.perf_counter() - started, 1),
    }


def print_parity(report: dict[str, Any]) -> None:
    m, d, b = report["minilm"], report["deberta"], report["batching"]
    print(f"parity corpus: {report['texts']['benign']} benign and {report['texts']['attack']} attack texts, "
          f"{report['windows']['minilm']} MiniLM and {report['windows']['deberta']} DeBERTa windows")
    print(f" MiniLM  embedding cosine FP32 vs INT8 min {m['embedding_cosine_fp32_int8']['min']:.4f} "
          f"mean {m['embedding_cosine_fp32_int8']['mean']:.4f}")
    print(f" L2      score delta max {m['l2_score_delta']['max_abs']:.4f} p95 {m['l2_score_delta']['p95_abs']:.4f} "
          f"mean {m['l2_score_delta']['mean_abs']:.4f}; window flips {m['window_verdict_flips']}; "
          f"text flips {m['text_verdict_flips']}; attacks flagged {m['attack_texts_flagged']}, "
          f"benign flagged {m['benign_texts_flagged']}")
    print(f" L3      score delta max {d['l3_score_delta']['max_abs']:.4f} p95 {d['l3_score_delta']['p95_abs']:.4f} "
          f"mean {d['l3_score_delta']['mean_abs']:.4f}; log-odds delta max {d['max_abs_log_odds_diff']:.4f} "
          f"p95 {d['l3_log_odds_delta']['p95_abs']:.4f}; window flips {d['window_verdict_flips']}; "
          f"text flips {d['text_verdict_flips']}; attacks flagged {d['attack_texts_flagged']}, "
          f"benign flagged {d['benign_texts_flagged']}")
    n = report["near_threshold"]
    print(f" near-threshold slice (FP32 DeBERTa in {n['range']}): {n['windows']} windows "
          f"({n['slice_windows']} from the tagged slice); probability delta max {n['max_abs_probability_diff']:.4f} "
          f"p95 {n['probability_delta']['p95_abs']:.4f} mean {n['probability_delta']['mean_abs']:.4f}; log-odds delta "
          f"max {n['max_abs_log_odds_diff']:.4f} p95 {n['log_odds_delta']['p95_abs']:.4f} mean "
          f"{n['log_odds_delta']['mean_abs']:.4f}; verdict flips {n['verdict_flips']} {n['flipped']}; closest FP32 "
          f"score to 0.50 is {n['closest_fp32_to_threshold']}")
    print(" per model: " + ", ".join(f"{name} {'PASS' if v['passed'] else 'FAIL'}" for name, v in report["models"].items()))
    print(f" batch {b['batch_size']} vs one window per call, max abs delta: " + ", ".join(
        f"{k} {v['max_abs']:.2e}" for k, v in b.items() if isinstance(v, dict)))
    print(f" result: {'PASS' if report['passed'] else 'FAIL'} (criteria {report['criteria']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--only", choices=MODEL_NAMES, default=None)
    parser.add_argument("--parity", action="store_true", help="measure FP32 versus INT8 parity instead of quantizing")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_PARITY_CORPUS)
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_PARITY_OUT)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    if args.parity:
        report = run_parity(args.models, args.corpus, args.seed, batch_size=args.batch_size)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print_parity(report)
        print(f"report written to {args.out}")
        return 0 if report["passed"] else 1
    ok = True
    for name in [args.only] if args.only else MODEL_NAMES:
        started = time.perf_counter()
        try:
            record = quantize_file(
                args.models / name, expected_source_sha256=pinned_fp32_sha256(name), expected_sha256=PINNED_INT8[name]
            )
        except (QuantizationError, FileNotFoundError) as exc:
            print(f"FAIL {name}: {exc}")
            ok = False
            continue
        print(f"ok   {name}: {args.models / name / INT8_MODEL_NAME} sha256 {record['sha256']} "
              f"({time.perf_counter() - started:.1f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
