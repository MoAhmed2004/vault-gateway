"""Local ONNX model wrappers: MiniLM embedder (L2, X3) and DeBERTa classifier (L3) (IP-2, IP-7, §2.7, §5.3).

Both models run on CPU through onnxruntime with `intra_op_num_threads=1` and
`inter_op_num_threads=1` [Project Decision, extends IP-7: keeps per-call CPU
use predictable inside the bounded layer pool], sequential execution, and a
Hugging Face `tokenizers` fast tokenizer loaded from `tokenizer.json`.

Never truncate (IP-2): truncation and padding are switched off on both
tokenizers, `count_tokens` counts the special tokens the model adds, and a
text above the model's token limit raises `ValueError` instead of being cut.
The InspectionBundle splits windows to fit before any layer sees them, so a
layer never hits that error on bundle windows.

MiniLM long words (Step 5B.1 M-3, IP-2, §3.6): the `all-MiniLM-L6-v2`
WordPiece tokenizer ships with `max_input_chars_per_word = 100`, so any
spaceless run longer than 100 characters became one `[UNK]` token and was
opaque to L2. `MiniLMEmbedder` raises the limit to
`MINILM_MAX_INPUT_CHARS_PER_WORD` (600, one full inspection window) through
the `tokenizers` WordPiece model attribute and reads it back, so the setting
is verified to take effect; such runs are now split into word pieces.
`unk_ratio(text)` reports the share of `[UNK]` among the non-special tokens,
which the L2 hardening path uses to refuse degenerate windows.

Versions: each wrapper's `version` is a SHA-256 over the wrapper revision, the
SHA-256 of `model.onnx` and `tokenizer.json`, the token limit, the tokenizer
overrides (MiniLM `max_input_chars_per_word`) and the scoring rule, so
swapping any artifact (for example the Colab fine-tuned L3 export) or a
tokenizer setting changes the layer version and with it the IP-5
layer-verdict key, and a ChromaDB collection built with the old embedder is
refused until it is rebuilt. The artifact digests are also what
`docs/artifacts.md` records (§5.3).

Artifacts are fetched by `scripts/fetch_models.py` into `models/` (git-ignored).
Loading fails fast with the missing path named.

Step 5E (CPU acceleration, TM-R2, IP-5, IP-7, TM-R4):

- Precision. `precision="fp32"` loads the pinned `model.onnx`; `"int8"` loads
  `model_int8.onnx`, the dynamic INT8 graph that `scripts/quantize_models.py`
  derives offline from that pinned FP32 file, next to its sidecar
  `model_int8.json`. At load the sidecar is checked against both files: the
  FP32 source SHA-256 must equal the local `model.onnx` and the INT8 SHA-256
  must equal `model_int8.onnx`, so a missing, stale or corrupted quantized
  graph stops startup (`ArtifactIntegrityError` or `FileNotFoundError`) and is
  never silently replaced by the FP32 one. Serving uses `onnxruntime` and the
  stdlib only; the `onnx` package is imported by the offline script alone.
- Fingerprints. The FP32 `version` dictionaries are unchanged from Step 5B.1,
  so existing L2 collections and IP-5 layer keys stay valid. An INT8 model's
  `version` adds `precision` and the sidecar's quantization record (and its
  `model_sha256` is the INT8 file's), so FP32 and INT8 never share an L2
  collection or an IP-5 key. Thread count and batch size are not part of the
  model `version` (they do not change what the model is) but are reported in
  `runtime` and hashed into the L2 and L3 layer versions.
- Threads. `intra_op_threads` (default 1, `ONNX_INTRA_OP_THREADS`) sets
  onnxruntime's intra-op pool; `inter_op_num_threads` stays 1 and execution
  stays sequential. `app.config` refuses a configuration where layer pool
  workers times intra-op threads exceed the physical cores (IP-7).
- Batching. `embed_batch` and `malicious_probabilities` run several windows in
  one padded session call (attention mask zero on the padding). A batch of one
  is the exact Step 5B.1 computation (no padding), so batch size 1 reproduces
  the previous scores bit for bit. `embed_texts` and `classify_texts` fall back
  to one call per text for models without the batch methods (test doubles).
- Warm-up. `warm_up(batch_size)` runs a short input, a full 600-character
  window and, when `batch_size > 1`, one full batch of such windows, so the
  first request is not charged for onnxruntime's first allocation of those
  shapes (TM-R2).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from app.inspection import DEBERTA_TOKEN_LIMIT, MINILM_TOKEN_LIMIT, TokenizerLimit
from contracts.hashing import canonical_hash

EMBEDDER_REVISION = 2
CLASSIFIER_REVISION = 1
MINILM_TOKENIZER_NAME = "minilm"
DEBERTA_TOKENIZER_NAME = "deberta"
MINILM_DIMENSION = 384
MINILM_MAX_INPUT_CHARS_PER_WORD = 600
DEFAULT_MALICIOUS_LABEL = "INJECTION"
_CHUNK_BYTES = 1 << 20

ModelPrecision = Literal["fp32", "int8"]
MODEL_PRECISIONS: tuple[str, ...] = ("fp32", "int8")
FP32_MODEL_NAME = "model.onnx"
INT8_MODEL_NAME = "model_int8.onnx"
INT8_MANIFEST_NAME = "model_int8.json"
INT8_MANIFEST_FORMAT = "vault-int8-v1"
INTER_OP_THREADS = 1
# A 600-character inspection window of ordinary prose (IP-2): the warm-up shape.
WARM_UP_WINDOW = ("The quick brown fox jumps over the lazy dog near the river bank. " * 10)[:600]


class ArtifactIntegrityError(RuntimeError):
    """A quantized artifact does not match its sidecar or its pinned FP32 source (TM-R4: fail at startup)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(path: Path) -> Path:
    if not path.is_file():
        hint = "scripts/quantize_models.py" if path.name in (INT8_MODEL_NAME, INT8_MANIFEST_NAME) else "scripts/fetch_models.py"
        raise FileNotFoundError(f"model artifact missing: {path} (run {hint})")
    return path


def _validate_threads(intra_op_threads: int) -> int:
    if isinstance(intra_op_threads, bool) or not isinstance(intra_op_threads, int) or intra_op_threads < 1:
        raise ValueError("intra_op_threads must be an integer >= 1")
    return intra_op_threads


def resolve_model_artifact(directory: Path, precision: str) -> tuple[Path, dict[str, Any] | None]:
    """The graph to load for `precision`, plus the verified INT8 quantization record (None for FP32).

    INT8 needs `model.onnx` (the pinned source), `model_int8.onnx` and
    `model_int8.json`; the sidecar's two SHA-256 values must match both files
    on disk. Any mismatch raises `ArtifactIntegrityError`, a missing file
    `FileNotFoundError` (fail closed at startup, TM-R4).
    """
    if precision not in MODEL_PRECISIONS:
        raise ValueError(f"model precision must be one of {MODEL_PRECISIONS}, got {precision!r}")
    source = _require(directory / FP32_MODEL_NAME)
    if precision == "fp32":
        return source, None
    quantized = _require(directory / INT8_MODEL_NAME)
    manifest_path = _require(directory / INT8_MANIFEST_NAME)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(f"{manifest_path} is not a readable JSON sidecar") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != INT8_MANIFEST_FORMAT:
        raise ArtifactIntegrityError(f"{manifest_path} is not a {INT8_MANIFEST_FORMAT} sidecar")
    quantization = manifest.get("quantization")
    if not isinstance(quantization, dict) or not quantization:
        raise ArtifactIntegrityError(f"{manifest_path} has no quantization record")
    if manifest.get("source") != FP32_MODEL_NAME or manifest.get("artifact") != INT8_MODEL_NAME:
        raise ArtifactIntegrityError(f"{manifest_path} names other files than {FP32_MODEL_NAME} and {INT8_MODEL_NAME}")
    if sha256_file(source) != manifest.get("source_sha256"):
        raise ArtifactIntegrityError(f"{quantized} was not quantized from the local {source.name} (re-run scripts/quantize_models.py)")
    if sha256_file(quantized) != manifest.get("sha256"):
        raise ArtifactIntegrityError(f"{quantized} does not match the SHA-256 in {manifest_path.name} (corrupted or replaced)")
    return quantized, {
        "source_sha256": manifest["source_sha256"],
        "quantization": quantization,
        "onnxruntime": manifest.get("onnxruntime"),
    }


def _session(model_path: Path, intra_op_threads: int = 1):  # noqa: ANN202  onnxruntime has no type stubs
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = _validate_threads(intra_op_threads)
    options.inter_op_num_threads = INTER_OP_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


def _padded_feeds(encodings: Sequence[Any], inputs: set[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Right-padded `input_ids`, `attention_mask` (and `token_type_ids`) for one session call.

    One encoding gives exactly the unpadded Step 5B.1 arrays. Padding ids are
    0 and their mask is 0, so attention and mean pooling ignore them.
    """
    width = max(len(e.ids) for e in encodings)
    ids = np.zeros((len(encodings), width), dtype=np.int64)
    mask = np.zeros((len(encodings), width), dtype=np.int64)
    types = np.zeros((len(encodings), width), dtype=np.int64)
    for row, encoding in enumerate(encodings):
        length = len(encoding.ids)
        ids[row, :length] = encoding.ids
        mask[row, :length] = encoding.attention_mask
        types[row, :length] = encoding.type_ids
    feeds = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in inputs:
        feeds["token_type_ids"] = types
    return feeds, mask


def load_tokenizer(path: Path | str, *, max_input_chars_per_word: int | None = None):  # noqa: ANN201
    """A `tokenizers` fast tokenizer with truncation and padding off (IP-2).

    With `max_input_chars_per_word`, the WordPiece model's per-word character
    limit is set and read back; a model without that attribute (not WordPiece)
    or a read-back mismatch raises, so the override can never silently fail.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if max_input_chars_per_word is not None:
        if max_input_chars_per_word < 1:
            raise ValueError("max_input_chars_per_word must be >= 1")
        model = tokenizer.model
        if not hasattr(model, "max_input_chars_per_word"):
            raise ValueError(f"{type(model).__name__} tokenizer has no max_input_chars_per_word setting")
        model.max_input_chars_per_word = max_input_chars_per_word
        if tokenizer.model.max_input_chars_per_word != max_input_chars_per_word:
            raise RuntimeError("tokenizers did not apply max_input_chars_per_word")
    return tokenizer


@runtime_checkable
class Embedder(Protocol):
    """Sentence embedder used by L2 and the X3 similarity leak check."""

    name: str
    version: str
    token_limit: int

    def count_tokens(self, text: str) -> int: ...

    def embed(self, text: str) -> np.ndarray: ...


@runtime_checkable
class Classifier(Protocol):
    """Binary prompt-injection classifier used by L3."""

    name: str
    version: str
    token_limit: int

    def count_tokens(self, text: str) -> int: ...

    def malicious_probability(self, text: str) -> float: ...


def tokenizer_limit_for(model: Embedder | Classifier) -> TokenizerLimit:
    """The IP-2 sub-window splitting limit this model registers with the InspectionBundle."""
    return TokenizerLimit(name=model.name, token_limit=model.token_limit, count_tokens=model.count_tokens)


def model_runtime(model: object) -> dict[str, Any]:
    """The runtime record of a model (precision, threads) for layer versions; empty for a test double."""
    runtime = getattr(model, "runtime", None)
    return dict(runtime) if isinstance(runtime, dict) else {}


def embed_texts(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    """Embeddings of `texts` (one row each) in one batched call when the embedder supports it."""
    batch = getattr(embedder, "embed_batch", None)
    if callable(batch):
        return np.asarray(batch(texts))
    return np.stack([embedder.embed(text) for text in texts])


def classify_texts(classifier: Classifier, texts: Sequence[str]) -> list[float]:
    """Malicious probabilities of `texts` in one batched call when the classifier supports it."""
    batch = getattr(classifier, "malicious_probabilities", None)
    if callable(batch):
        return [float(p) for p in batch(texts)]
    return [classifier.malicious_probability(text) for text in texts]


class MiniLMEmbedder:
    """`all-MiniLM-L6-v2` ONNX: mean pooling over the attention mask, then L2 normalization.

    This is the sentence-transformers pipeline for this model (Transformer,
    Pooling mean, Normalize), so cosine similarity is a dot product.
    """

    name = MINILM_TOKENIZER_NAME

    def __init__(
        self,
        model_dir: Path | str,
        *,
        token_limit: int = MINILM_TOKEN_LIMIT,
        max_input_chars_per_word: int = MINILM_MAX_INPUT_CHARS_PER_WORD,
        precision: str = "fp32",
        intra_op_threads: int = 1,
    ) -> None:
        directory = Path(model_dir)
        model_path, quantization = resolve_model_artifact(directory, precision)
        tokenizer_path = _require(directory / "tokenizer.json")
        self.token_limit = token_limit
        self.precision = precision
        self.intra_op_threads = _validate_threads(intra_op_threads)
        self.model_sha256 = sha256_file(model_path)
        self.tokenizer_sha256 = sha256_file(tokenizer_path)
        self._tokenizer = load_tokenizer(tokenizer_path, max_input_chars_per_word=max_input_chars_per_word)
        self.max_input_chars_per_word = int(self._tokenizer.model.max_input_chars_per_word)
        unk_token = str(getattr(self._tokenizer.model, "unk_token", "[UNK]"))
        unk_id = self._tokenizer.token_to_id(unk_token)
        if unk_id is None:
            raise ValueError(f"MiniLM tokenizer has no {unk_token!r} token")
        self.unk_id = int(unk_id)
        self._session = _session(model_path, self.intra_op_threads)
        self._inputs = {i.name for i in self._session.get_inputs()}
        identity: dict[str, Any] = {
            "component": "MiniLMEmbedder",
            "revision": EMBEDDER_REVISION,
            "model_sha256": self.model_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "token_limit": token_limit,
            "max_input_chars_per_word": self.max_input_chars_per_word,
            "pooling": "mean",
            "normalize": True,
        }
        if quantization is not None:  # FP32 keeps its Step 5B.1 version (and its L2 collections); INT8 never shares it
            identity.update(precision=precision, quantization=quantization)
        self.version = canonical_hash(identity)
        self.runtime: dict[str, Any] = {
            "precision": precision, "intra_op_threads": self.intra_op_threads, "inter_op_threads": INTER_OP_THREADS,
        }
        self.dimension = int(self.embed("warm-up").shape[0])

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text).ids)

    def unk_ratio(self, text: str) -> float:
        """Share of `[UNK]` among the non-special tokens of `text` (0.0 when there are none)."""
        encoding = self._tokenizer.encode(text)
        content = [i for i, special in zip(encoding.ids, encoding.special_tokens_mask, strict=True) if not special]
        if not content:
            return 0.0
        return sum(1 for i in content if i == self.unk_id) / len(content)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        """One L2-normalized float32 row per text, from a single padded session call."""
        if not texts:
            return np.zeros((0, getattr(self, "dimension", MINILM_DIMENSION)), np.float32)
        encodings = [self._tokenizer.encode(text) for text in texts]
        for encoding in encodings:
            if len(encoding.ids) > self.token_limit:
                raise ValueError(f"{len(encoding.ids)} tokens above the {self.token_limit}-token MiniLM limit (IP-2: split first)")
        feeds, mask = _padded_feeds(encodings, self._inputs)
        hidden = self._session.run(None, feeds)[0]
        rows = []
        for row in range(len(encodings)):
            states = hidden[row].astype(np.float64)
            weights = mask[row].astype(np.float64)[:, None]
            pooled = (states * weights).sum(axis=0) / max(weights.sum(), 1e-9)
            norm = float(np.linalg.norm(pooled))
            rows.append((pooled / norm if norm > 0 else pooled).astype(np.float32))
        return np.stack(rows)

    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.embed(text) for text in texts]) if texts else np.zeros((0, self.dimension), np.float32)

    def warm_up(self, batch_size: int = 1) -> None:
        """Run the shapes a request uses (short text, one full window, one full batch) once (TM-R2)."""
        self.embed_batch(["warm-up"])
        self.embed_batch([WARM_UP_WINDOW])
        if batch_size > 1:
            self.embed_batch([WARM_UP_WINDOW] * batch_size)


class DebertaClassifier:
    """DeBERTa-v3 sequence classifier ONNX export; softmax probability of the malicious label.

    The label index is read from the export's `config.json` (`id2label`), so a
    fine-tuned export with a different label order still scores the right class.
    """

    name = DEBERTA_TOKENIZER_NAME

    def __init__(
        self,
        model_dir: Path | str,
        *,
        token_limit: int = DEBERTA_TOKEN_LIMIT,
        malicious_label: str = DEFAULT_MALICIOUS_LABEL,
        precision: str = "fp32",
        intra_op_threads: int = 1,
    ) -> None:
        directory = Path(model_dir)
        model_path, quantization = resolve_model_artifact(directory, precision)
        tokenizer_path = _require(directory / "tokenizer.json")
        config_path = _require(directory / "config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        labels = {str(v): int(k) for k, v in config.get("id2label", {}).items()}
        if malicious_label not in labels:
            raise ValueError(f"config.json id2label has no {malicious_label!r} label: {sorted(labels)}")
        self.label_index = labels[malicious_label]
        self.num_labels = len(labels)
        self.token_limit = token_limit
        self.precision = precision
        self.intra_op_threads = _validate_threads(intra_op_threads)
        self.model_sha256 = sha256_file(model_path)
        self.tokenizer_sha256 = sha256_file(tokenizer_path)
        self.config_sha256 = sha256_file(config_path)
        self._tokenizer = load_tokenizer(tokenizer_path)
        self._session = _session(model_path, self.intra_op_threads)
        self._inputs = {i.name for i in self._session.get_inputs()}
        identity: dict[str, Any] = {
            "component": "DebertaClassifier",
            "revision": CLASSIFIER_REVISION,
            "model_sha256": self.model_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "config_sha256": self.config_sha256,
            "token_limit": token_limit,
            "malicious_label": malicious_label,
            "score": "softmax",
        }
        if quantization is not None:  # FP32 keeps its Step 5B.1 version; INT8 never shares an IP-5 key with it
            identity.update(precision=precision, quantization=quantization)
        self.version = canonical_hash(identity)
        self.runtime: dict[str, Any] = {
            "precision": precision, "intra_op_threads": self.intra_op_threads, "inter_op_threads": INTER_OP_THREADS,
        }
        self.malicious_probability("warm-up")

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text).ids)

    def malicious_probability(self, text: str) -> float:
        return self.malicious_probabilities([text])[0]

    def logits(self, texts: Sequence[str]) -> np.ndarray:
        """The raw float64 logits (one row of `num_labels` per text) from a single padded session call."""
        if not texts:
            return np.zeros((0, self.num_labels), np.float64)
        encodings = [self._tokenizer.encode(text) for text in texts]
        for encoding in encodings:
            if len(encoding.ids) > self.token_limit:
                raise ValueError(f"{len(encoding.ids)} tokens above the {self.token_limit}-token DeBERTa limit (IP-2: split first)")
        feeds, _ = _padded_feeds(encodings, self._inputs)
        logits = self._session.run(None, feeds)[0]
        if logits.ndim != 2 or logits.shape[0] != len(encodings):
            raise ValueError(f"model returned logits of shape {logits.shape} for {len(encodings)} inputs")
        rows = logits.astype(np.float64)
        if rows.shape[1] != self.num_labels:
            raise ValueError(f"model returned {rows.shape[1]} logits, config.json names {self.num_labels} labels")
        if not np.all(np.isfinite(rows)):
            raise ValueError("model returned a non-finite logit")
        return rows

    def malicious_probabilities(self, texts: Sequence[str]) -> list[float]:
        """Softmax probability of the malicious label per text, from a single padded session call."""
        probabilities = []
        for row in self.logits(texts):
            shifted = np.exp(row - row.max())
            probabilities.append(float(shifted[self.label_index] / shifted.sum()))
        return probabilities

    def malicious_log_odds(self, texts: Sequence[str]) -> list[float]:
        """Log-odds `log(p / (1 - p))` of the malicious label per text, exact from the raw logits (Step 5E.1 LM-1).

        `logit[malicious] - logsumexp(logit[other labels])`, computed before the
        softmax, so it never saturates near 0 or 1 the way a log of a rounded
        probability does. Used by the FP32 versus INT8 parity report.
        """
        values = []
        for row in self.logits(texts):
            others = np.delete(row, self.label_index)
            peak = float(others.max())
            values.append(float(row[self.label_index] - (peak + np.log(np.exp(others - peak).sum()))))
        return values

    def warm_up(self, batch_size: int = 1) -> None:
        """Run the shapes a request uses (short text, one full window, one full batch) once (TM-R2)."""
        self.malicious_probabilities(["warm-up"])
        self.malicious_probabilities([WARM_UP_WINDOW])
        if batch_size > 1:
            self.malicious_probabilities([WARM_UP_WINDOW] * batch_size)
