# Artifact Registry (§5.3)

SHA-256 hashes of every model file and dataset manifest used in experiments. `.onnx` files are not committed (see `.gitignore`); this registry is the record that pins them.

Compute a hash:

- PowerShell: `Get-FileHash -Algorithm SHA256 <path>`
- Python: `python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" <path>`

Record lowercase hex digests. Any change to a file requires a new row; never edit an existing hash.

## Environment Lockfile Note (§2.7, §5.3)

`requirements.txt` was compiled with `pip-compile` on Windows (Python 3.11) and therefore pins Windows-specific transitive dependencies such as `colorama`. Google Colab runs on Linux: L3 fine-tuning notebooks on Colab install from `requirements.in` on top of Colab's Linux GPU runtime and export the exact environment, config, and seeds alongside the `.onnx` artifact (§2.7).

## ONNX Models

Fetched by `scripts/fetch_models.py`, which pins the same commit and SHA-256 values and refuses a mismatch; `tests/test_artifacts.py` keeps the script and this table identical. Both run on CPU through onnxruntime with `intra_op_num_threads=ONNX_INTRA_OP_THREADS` (default 1) and `inter_op_num_threads=1` (AGENTS.md Rule 8, Step 5E).

| Layer | Model ID | Source revision | Local path | Tokenizer limit | SHA-256 | Recorded (date) |
| --- | --- | --- | --- | --- | --- | --- |
| L2, L4 X3 | `sentence-transformers/all-MiniLM-L6-v2` (repository ONNX export `onnx/model.onnx`, fp32) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `models/minilm/model.onnx` | 256 | `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452` | 2026-11-27 |
| L3 | `protectai/deberta-v3-base-prompt-injection-v2` (repository ONNX export `onnx/model.onnx`, fp32, off-the-shelf, not fine-tuned) | `90c9989b1a342275dd0d1a95aad283c04e075671` | `models/deberta/model.onnx` | 512 | `f0ea7f239f765aedbde7c9e163a7cb38a79c5b8853d3f76db5152172047b228c` | 2026-11-27 |

Companion files (their hashes are part of each layer version, so a change re-keys the IP-5 layer cache):

| Layer | File | Source path | Local path | SHA-256 | Recorded (date) |
| --- | --- | --- | --- | --- | --- |
| L2, L4 X3 | MiniLM tokenizer | `tokenizer.json` | `models/minilm/tokenizer.json` | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` | 2026-11-27 |
| L3 | DeBERTa tokenizer | `onnx/tokenizer.json` | `models/deberta/tokenizer.json` | `752fe5f0d5678ad563e1bd2ecc1ddf7a3ba7e2024d0ac1dba1a72975e26dff2f` | 2026-11-27 |
| L3 | DeBERTa label config (`id2label`: 0 `SAFE`, 1 `INJECTION`) | `onnx/config.json` | `models/deberta/config.json` | `3093743035223c46b1497a72e939e56fa0a50afbd7bafbf7eb8aad060b8d23f8` | 2026-11-27 |

## INT8 Derived Graphs (Step 5E)

Built locally (never downloaded) by `scripts/quantize_models.py` from the pinned FP32 `model.onnx` above, with onnxruntime 1.32.0 and onnx 1.23.2 (`requirements.txt`): onnxruntime dynamic quantization, per-channel INT8 weights (`QInt8`) on the weight `MatMul`s, no reduced range, the feed-forward down projections (weight shape K > N: 6 MatMuls in MiniLM, 12 in DeBERTa) and every activation-by-activation MatMul kept in FP32, embeddings and all other operators FP32. The output is deterministic for these versions (two independent runs gave identical bytes); the script refuses a source that is not the pinned FP32 file and an output that differs from the pin below, and writes the sidecar `model_int8.json` (both hashes and the quantization record) that the gateway verifies at startup. Since Step 5E.1 (N-1) the recipe passes `MatMulConstBOnly=True` to `quantize_dynamic` explicitly (already the onnxruntime 1.32.0 default) and records it in the sidecar; the re-run produced byte-identical INT8 files (the SHA-256 values below are unchanged), and the refreshed sidecars change the INT8 model versions once. `tests/test_cpu_inference.py` keeps the script pins and this table identical.

| Layer | Source (pinned FP32) | Local path | SHA-256 | Default precision | Recorded (date) |
| --- | --- | --- | --- | --- | --- |
| L2, L4 X3 | `models/minilm/model.onnx` (`6fd5d72f...6046452`) | `models/minilm/model_int8.onnx` | `59a7bd9cb2faaf3dd563a1162c816404687fb7d39cbc015f4f4f63776c4f831e` | FP32 (`MINILM_MODEL_PRECISION=fp32`; INT8 missed the parity criterion) | 2026-11-30 |
| L3 | `models/deberta/model.onnx` (`f0ea7f23...b228c`) | `models/deberta/model_int8.onnx` | `c6c61b083c2a6e768cea6af9cd365b442142652d62775b6d31f6abf263478d28` | FP32 since Step 5E.1 (`L3_MODEL_PRECISION=fp32`; INT8 failed the near-threshold parity slice: 26 of 47 verdict flips, max probability delta 0.748) | 2026-11-30 |

Parity data: `data/parity/onnx_parity.jsonl` (hand-written, 30 benign and 25 attack texts, plus the two cap-sized prompts of `scripts/latency_check.py`); the report is written to `results/onnx_parity.json` (git-ignored).

## Dataset Manifests

| Manifest | Path | Source | Rows | SHA-256 | Recorded (date) |
| --- | --- | --- | --- | --- | --- |
| L2 bootstrap seed (development and demo only, not experiment data; measured runs populate L2 from S1-train, §2.4) | `data/l2_seed/bootstrap.jsonl` | hand-written | 24 | `f3b5225e50650720614a52459b196d63c28f90661594eef21cb328d2668860e9` | 2026-11-27 |
