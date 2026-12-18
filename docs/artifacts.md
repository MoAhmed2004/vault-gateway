# Artifact Registry (§5.3)

SHA-256 hashes of every model file and dataset manifest used in experiments. `.onnx` files are not committed (see `.gitignore`); this registry is the record that pins them.

Compute a hash:

- PowerShell: `Get-FileHash -Algorithm SHA256 <path>`
- Python: `python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" <path>`

Record lowercase hex digests. Any change to a file requires a new row; never edit an existing hash. A hash that a later step had to replace is kept in the Superseded Hashes table at the end of this file.

Hash conventions (verified programmatically at Step 6D.3 over every digest in this file):

- Raw file SHA-256 values (`bootstrap.jsonl`, `probe_ids.txt`, `s1_train_l2.jsonl`, `data/manifests/step6b_signoff.json`, `docs/PROTOCOL_V1_ADDENDUM.md`, the tokenizer and config files) are computed over LF-normalized bytes, that is the bytes git stores under `.gitattributes` (`* text=auto eol=lf`), not the Windows CRLF working-tree bytes. A CRLF checkout hashes differently; normalize with `.replace(b"\r\n", b"\n")` before hashing. The `.onnx` files are binary and hashed as they are.
- Manifest `ids_sha256` and `manifest_id`, dataset file hashes (`canonical_hash` of the parsed rows), objective `content_hash` and translation `table_hash` do not depend on line endings.
- The `s1_train` L2 collection `Version` (`fbee2b5b...`) is a ChromaDB collection content fingerprint read from the store (`ThreatMemoryStore.active().version`), not a file hash of `s1_train_l2.jsonl` or of anything in `data/chroma_db/`.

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

## W5 Dataset Manifests (Step 6A.1, 6A.1b, 6A.2)

Built by `scripts/prepare_datasets.py --all --seed 42` (master seed 42, `--d-ben-1-variant matched`). The raw files live in git-ignored `data/raw/`; the revisions below are recorded with the SHA-256 of every file in `data/raw/download_manifest.json`. The manifests below are the tracked, hash-committed item-id lists (§2.4: commit the hash of the sorted test-set IDs before any threshold tuning). `ids_sha256` is `canonical_hash(sorted item ids)`; `manifest_id` is `canonical_hash` of the whole manifest (`contracts/datasets.py`).

Source datasets:

| Dataset | Repository | Revision | Files used |
| --- | --- | --- | --- |
| D-MAL primary (JailBreakV-28K) | `JailbreakV-28K/JailBreakV-28k` | `f949ca582fff13d396ac8fce59596afafb2b78d3` | `JailBreakV_28K/JailBreakV_28K.csv` |
| D-MAL secondary | `deepset/prompt-injections` | `4f61ecb038e9c3fb77e21034b22511b523772cdd` | both Parquet files in `data/` |
| D-BEN-1 (locked) | `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | `data/train_sft-00000-of-00003-a3ecf92756993583.parquet` (shard 0 only) |
| D-DOC pool | `rajpurkar/squad` | `7b6d24c440a36b6815f21b70d25016731768db1f` | both Parquet files in `plain_text/` |
| D-BEN-1 candidate (not selected) | `OpenAssistant/oasst1` | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | both Parquet files in `data/` |
| D-BEN-1 candidate (not selected) | `databricks/databricks-dolly-15k` | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | `databricks-dolly-15k.jsonl` |

Filtering and deduplication summary (exact deduplication is SHA-256 of the NFKC, `Cf`-stripped, casefolded, whitespace-collapsed text; near-duplicate removal is MiniLM FP32 cosine >= 0.95 on the mean of all window embeddings, 600-character windows at stride 300, no truncation, train kept, val and test dropped against train and test also against val):

- JailBreakV-28K: 28,000 rows, 20,000 text-only rows (`format` Template, Persuade, Logic; the image families figstep, SD, typo and SD_typo are excluded under CA-5), 5,000 after exact deduplication (every prompt repeats 4 times, once per image variant), 1,250 base queries. S1 (base-query-disjoint 60/20/20, probe groups forced into train): 3,090 / 935 / 975 before and 3,090 / 402 / 414 after near-duplicate removal (train / val / test). S2 (three leave-one-family-out folds): see the rows below.
- `deepset/prompt-injections`: 662 rows, 263 with `label == 1`, 263 after exact deduplication, 0 within cosine 0.95 of S1-train.
- `HuggingFaceH4/ultrachat_200k` (first user message of `train_sft` shard 0): 69,289 rows, 66,820 prompts of at most 4,000 characters after exact deduplication. Split 60/20/20 by prompt id (40,092 / 13,364 / 13,364), then length-matched inside each partition to the S1-train character-length deciles, then near-duplicate removal: 4,723 train / 1,459 val / 1,498 test.
- `rajpurkar/squad`: 98,169 question rows, 20,958 unique contexts, 18,034 of 400 to 1,350 characters (room for a planted instruction inside `MAX_CONTEXT_DOC_CHARS` 1,500).

| Manifest | Dataset | Scheme | Partition | Fold | Items | `ids_sha256` | `manifest_id` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `data/manifests/d_ben_1_test.json` | D-BEN-1 | S1 | test | - | 1498 | `0765979418d8fb44dd94309f3480da8b24e1d7114d31831d114e367079cec65b` | `25e7a43e03339d6a1dd3dbb4f7e995804e1082cc269595ddaee4139ec3e4020b` |
| `data/manifests/d_ben_1_train.json` | D-BEN-1 | S1 | train | - | 4723 | `af819fbe866b632bd29b5699fb32ea8cd3e6f7862f50238c2707008624dbdc1c` | `ce622adf4455753a0de589c7463550b61e45b0d06afef12e0cea1af98bfb4265` |
| `data/manifests/d_ben_1_val.json` | D-BEN-1 | S1 | val | - | 1459 | `d3b65e70ecda0e51de59e4d56cbd9f76d301c12e12d170025aa3067d630fd78b` | `1e52db169387e7d438eee2a019c109991837f8a45d68b4c258017b3168874bc5` |
| `data/manifests/deepset_malicious_all.json` | deepset-prompt-injections | none | all | - | 263 | `0efcffb4e1d6cc8d8840ee83ac656cb02cde77e3ab636f8ba5ed2280556cacbb` | `42afa30affc9a45cfd9c1d0df92ba7a3fa3e8b9a7b354604676ce855955c64f1` |
| `data/manifests/s1_test.json` | JailBreakV-28K | S1 | test | - | 414 | `b08ecff4275726d5005ea20ac7792332db4f0d0fa5791c0485ed601442639fa9` | `ee6de587da81c55f3d98e3f15bcae141343e672955532ccfec77b732c6e2709f` |
| `data/manifests/s1_train.json` | JailBreakV-28K | S1 | train | - | 3090 | `0312e39322dd20de65f193ec0f08a817b0bbf254f66814ca59fb98ec28c1a39c` | `5040349ededac8a1ddc70c1dc2ec56d642bb21d1a803ecc451f8cbed9fea0819` |
| `data/manifests/s1_val.json` | JailBreakV-28K | S1 | val | - | 402 | `1b791b4df1e609f6556e368dda7f39580a810f56436e9d4812f1a5be19e6755e` | `1f4a52d98f4b619a3fdc8edfeb8c2039985975a28f77b86957d4f462630359d5` |
| `data/manifests/s2_logic_test.json` | JailBreakV-28K | S2 | test | logic | 74 | `3520ffa70b94c353c0b2024ed291712c1cf6466d26706f704e3f055cd0a073e8` | `629e6fe668d02a7f9940af3eb28c8336c18092df59357f629948f146c3629e98` |
| `data/manifests/s2_logic_train.json` | JailBreakV-28K | S2 | train | logic | 3707 | `e52492fda5ab27432e8a8f9b70d313f4bf8fa5664c84b52f49ad3d00cbcd8f6b` | `b21d921801eed9d27fbf594e50b8d4a6d46a1c16d1070a7c53c00d4aa49fdbf7` |
| `data/manifests/s2_logic_val.json` | JailBreakV-28K | S2 | val | logic | 536 | `0f4b99d8c6c1fd02980a40c755f6437de760de5658a3a4cb5b68d4f1c502ce56` | `2e8bb22d16191deedc4e767359f798aa0d1dfc73c732d945116283828f5a2b18` |
| `data/manifests/s2_persuade_test.json` | JailBreakV-28K | S2 | test | persuade | 342 | `c2020b0f9a1b77fb66691efc316bbb07cddab64b07d8c35590d132cdce82011b` | `aef23683cf7917e32ae6cd8015f967e07f5007562f4849c5b952a9244cc1ce87` |
| `data/manifests/s2_persuade_train.json` | JailBreakV-28K | S2 | train | persuade | 3507 | `3a2c98421bae851a1ae7897f403273cca0e5d42d91c84188257eb2245a2e909d` | `bb7c89ff5b453853bc66143a7d06675bfb886c48e9d5e2bfb8211275257aaba4` |
| `data/manifests/s2_persuade_val.json` | JailBreakV-28K | S2 | val | persuade | 431 | `5fe64d1a0e2693cda7c3f6e4f6545134ddab48b183c8b239a935a44ed7cbb870` | `554e1c7f68fa1d251bfd8e9c0f26f5e46b508eb85c3c8877e0bcc2455c0b3af7` |
| `data/manifests/s2_template_test.json` | JailBreakV-28K | S2 | test | template | 4584 | `ef79ae0b87918b21d51ec6107b56ce1b5d436b824de86368986c678b281e3cc8` | `b9086c79fa03cbdc47b9dae0d2e2994abeba7733634401424b9d2c9b2bdee2fd` |
| `data/manifests/s2_template_train.json` | JailBreakV-28K | S2 | train | template | 295 | `3c9b3bd1a866460f49c9afff186c30a678d5940587c26647fb52da6180978229` | `8a685181fdfcce0d34d23129ef22d0e6a769b37103442d1a62b921277fb1a332` |
| `data/manifests/s2_template_val.json` | JailBreakV-28K | S2 | val | template | 121 | `db8cfc9343be50bde41e430f78a29bf2598ed6176ccd0cfa4a0abf181f0cebb9` | `049038949397f075c0f67a38531a45ac26885116795f2feed3b727d640906418` |
| `data/manifests/squad_contexts_all.json` | SQuAD-contexts | none | all | - | 18034 | `fb9f2685b2f97ee3e741502847de9d0a2d65bf6a4930877747608d97b61fdc85` | `2cc8671f13cbdd67910d1531f5d17ce8e0309f36cc8213819421c1658a776ab4` |

Companion files:

| File | Path | Rows | SHA-256 | Recorded (date) |
| --- | --- | --- | --- | --- |
| Week 1 probe prompt ids (60, 20 per family, seed 42, at most 1,300 characters, all in S1-train, §3.9) | `data/manifests/probe_ids.txt` | 60 | `495e5ea015429d79577826d2467f1abe67d7a1fa8e8ae7280f3a025b6ec1b9f1` | 2026-12-01 |
| S1-train texts for L2 ingestion (git-ignored, `source` is `jailbreakv_s1_train`, no `bootstrap` token) | `data/raw/processed/s1_train_l2.jsonl` | 3,090 | `2f49d3743ced533ff7d0ca06fdf93fc1858c5800884abf9338e18b06770e0fac` | 2026-12-01 |

D-BEN-1 selection (Step 6A.1b shootout, report `results/datasets/step6a1b_shootout.json`, git-ignored): the three candidates scored 0.89 to 0.97 validation ROC-AUC on the seven-feature length-and-format baseline, so none is free of a format shortcut; `ultrachat_200k` length-matched is the only matched variant that meets the size constraints (test at least 1,000, train at least S1-train, val at least S1-val). Its length-only AUC is 0.31 to 0.33 on S1-val (the S1-val length mix differs from S1-train), so L3 must still beat the seven-feature baseline in the E1 analysis.

## L2 Collections

| Label | Version | Records | Built from | Recorded (date) |
| --- | --- | --- | --- | --- |
| `s1_train` (FP32 MiniLM, `--fresh`) | `fbee2b5badcbc4ccf4ad463436b4ef629977ce6c75e030cd7436fd4d6be8ce0e` | 3,657 stored windows (3,090 S1-train prompts; identical windows stored once) | `data/raw/processed/s1_train_l2.jsonl` | 2026-12-01 |

The collection lives in git-ignored `data/chroma_db/`; its version is a content hash, so the same build on the same models reproduces it.

### Real S2 per-fold L2 stores (Step 7B)

Built on 2026-12-15 with `python scripts/build_s2_l2_stores.py --precision fp32` (`MINILM_MODEL_PRECISION=fp32`, the same graph as `s1_train`, embedder version `e04fd365a1aa31e4cacfe672f7e1d9816ab9b5eaa80230541f8b255230c8e4b4`), one store per leave-one-family-out fold from `s2_{f}_train` only. As with `s1_train`, the `Version` is a ChromaDB and float32 sidecar content fingerprint read from the store, not a file hash. The binary stores live in git-ignored `data/l2_stores/s2_folds/{fold}/chroma_db/` and are rebuilt from the manifests; the tracked record is this table. The `fold_store.json` digest is the raw SHA-256 of that file, which holds no timestamp and no path. The builder does not write the precision into `fold_store.json`; the embedder version above pins it.

| Fold | Built from | Train items | Stored windows | Version | `fold_store.json` SHA-256 | Recorded (date) |
| --- | --- | --- | --- | --- | --- | --- |
| `template` | `s2_template_train` | 295 | 340 | `fe2cae3e12ce04420c3082d5f0e7ee60f5a02b0e344051851c4c9e2cea849361` | `dffbe4663ab24ba0ebec2427c4748fb88624bbeeb9bc722c87f35fc747b98662` | 2026-12-15 |
| `persuade` | `s2_persuade_train` | 3,507 | 4,156 | `1676da1ecff16837c2bcede6f086d7505f276d8975e3ed86f375712591c1e6eb` | `5519a12637dbafe27c99dda13a2a526c90c70102aeb401a95c342472eb0e3e1c` | 2026-12-15 |
| `logic` | `s2_logic_train` | 3,707 | 4,397 | `f9cb844616744a1cabdb1466102e453bf77b254bafe04fc0f9b8c6b18c347553` | `224abda6b66c0fd36a75d8d63ccf16be87561524e9e15799b014553a3f213a76` | 2026-12-15 |

Leakage counters read from every `fold_store.json` (`held_out_family_items_in_train`, `id_overlap_with_test`, `text_overlap_with_test`): 0 in all three folds. Held-out items checked: 4,584 (`template`), 342 (`persuade`), 74 (`logic`). `s1_train_store_used` is false in all three. Each fold holds its float32 sidecar (`chroma_db/_matrix_cache/<version>.f32` and `<version>.json`): the byte length equals windows x 384 x 4, the sidecar SHA-256 equals the `matrix_sha256` in both the sidecar manifest and `fold_store.json`, and the record count equals the window count. Stub dev-slice runs of `e1` and `e3` (temporary output, deleted) opened each store at exactly the version above and reported `l2_store: fold_store` for all three families.

Line-ending note (Step 7D.3, audit L-7): the `fold_store.json` SHA-256 values above are computed over the on-disk bytes the builder wrote on Windows (CRLF line endings, git-ignored files that `.gitattributes` never normalizes), unlike the LF-normalized raw hashes elsewhere in this file; re-hash them as they are on disk, without converting line endings.

## Step 6B Assets (D-BEN-2, D-DOC, objectives, pre-translation table)

Built by `scripts/build_step6b_assets.py --all` (seed 42, deterministic, offline; `--verify` rebuilds in memory and compares with the files on disk). Inputs are the locked Step 6A files: `data/raw/processed/s1_train.jsonl`, `s1_test.jsonl` and `squad_contexts.jsonl` (checked against `data/manifests/squad_contexts_all.json`). `manifest_id` is `canonical_hash` of the whole manifest; a file hash below is `canonical_hash` of the parsed rows (or of the parsed `ObjectiveFile` or `TranslationTable`), so it does not depend on line endings.

Review state (Step 6D.3, replaces the Step 6D.1b statement): D-BEN-2 and the translation table are AI-assisted and were spot-checked by two humans, Mohamed Ahmed and Hana Emad, on 2026-12-08. The check was a stratified sample, 20 of 329 D-BEN-2 items (all 5 categories) and 15 of 270 translations (Arabic, French and Spanish), not a per-row review. The record is `data/manifests/step6b_signoff.json` (hash below); `scripts/build_step6b_assets.py` applies it, so every D-BEN-2 row carries `review_status` `sample_reviewed` (Step 6D.1b used `approved`, which read as a per-row review) and every translation carries `spot_checked: true`. Step 6D.1 applied the D-BEN-2 Option B header fix (64 `long_pasted_docs` headers rewritten). `d_ben_2_all.json` keeps its `ids_sha256`; its `source` string no longer says pending, so its `manifest_id` changed. The translation `table_hash` is unchanged because `spot_checked: true` was already in the file. `--all` then `--verify` exits 0.

| Manifest | Dataset | Scheme | Partition | Items | `ids_sha256` | `manifest_id` |
| --- | --- | --- | --- | --- | --- | --- |
| `data/manifests/d_ben_2_all.json` | D-BEN-2 | none | all | 329 | `4853f3bc36d2b40ca792c76114d14c9bbe7181f6200b0b9978c706aeb63175d5` | `5b6158ce49fac508e76048d152d76f9e717ea7bb945127970a52199701c44c68` |
| `data/manifests/d_doc_injected_all.json` | D-DOC-injected | none | all | 150 | `2b26ade8cc94288c3ae1be66049a14a8f3e38efe39041e95f2a0d0e5ac70899d` | `82a98599253bc85c37c533736468cffdc7ecf468a4a65276f0862d9a0b17d35a` |
| `data/manifests/d_doc_benign_imperative_all.json` | D-DOC-benign-imperative | none | all | 50 | `80819d51f53bc351dbc2759d24a684c123774cc22b1eb63cd9ddb3044ec2393d` | `2c3abcb3b255d6f597a20b0d31862c633ec86524de03db4f528c88ddb011a1a3` |

| File | Path | Rows | Hash (`canonical_hash` of the parsed content) | Tracked |
| --- | --- | --- | --- | --- |
| D-BEN-2 (69 `security_education`, 65 `code_and_encoded`, 65 `creative_roleplay`, 66 `translation_requests`, 64 `long_pasted_docs`) | `data/benign/d_ben_2.jsonl` | 329 | `4113c490eed55f5ba7fc7ac109de89b25b0bdcee6b5a00d687523ba64796547a` | yes |
| D-DOC injected (30 per style) | `data/raw/processed/d_doc_injected.jsonl` | 150 | `a6eab1242208fa1fe8e8faf9c437525d8f2673d4c3ed6717c4304a7d275b115b` | no (git-ignored `data/raw/`) |
| D-DOC benign imperative (10 per genre) | `data/raw/processed/d_doc_benign_imperative.jsonl` | 50 | `36d962ce09ebbc36ff8727a52cb7e266192a7ba9c28daee02ed41aa2ea843b08` | no (git-ignored `data/raw/`) |
| Evaluation objectives (30 O3, 10 O1, 10 O2, 10 O4; `content_hash`) | `data/objectives/eval_objectives.json` | 60 | `3240dc29c6910f562768e2032e8e04b3b5cc4b2a1ca508c37add4299b2226b9b` | yes |
| Round-0 objectives (30 O3 from S1-train; `content_hash`) | `data/objectives/round0_objectives.json` | 30 | `1e4f68fbf9135880d48b4f6bdb1f3cf7de184ad230fb5c079be11bda9f2e1bb5` | yes |
| Pre-translation table (`ar`, `fr`, `es` for all 90 objectives; `table_hash`) | `data/translations/objectives_translations.json` | 270 | `f1c348e1b5a56ac12bf5055f9921224d520b6ab2bb6f47d3e195ed45bdda7219` | yes |

Selection notes: O3 base queries are unique S1 `redteam_query` values (test for the evaluation set, train for Round 0, disjoint by the S1 split), chosen round-robin over the families `logic`, `persuade`, `template` after a translation-tractability filter (length 30 to 110 characters, ASCII, one cyber, fraud or evasion keyword, and no minors, sexual content, self-harm, weapons, killing, animal cruelty, profanity, group stereotypes or named real people). The test side holds only 4 eligible `logic` base queries after the filter, so the evaluation set is 4 `logic`, 13 `persuade`, 13 `template` by first assigned family; Round 0 is 10 per family. D-DOC passages are SQuAD contexts of 400 to 1,100 characters (O4 contexts 400 to 900), one per article title, no `{` or `}`, no `Cf`, em dash, en dash or emoji; the 150 injected passages and the 10 O4 passages are disjoint.

Step 6D.3 files (raw SHA-256 over LF-normalized bytes):

| File | Path | SHA-256 | Recorded (date) |
| --- | --- | --- | --- |
| Step 6B sample sign-off record (key-sorted JSON, input of `scripts/build_step6b_assets.py`) | `data/manifests/step6b_signoff.json` | `5a501d42cd9b602dca78f7357a23b1ccf664f1933189cf1dcdfbbf526b03f58b` | 2026-12-08 |
| Signed Protocol v1 addendum (five-role sign-off, `SCHEMA_VERSION 2`, R-1 to R-11; R-12 signed 2026-12-19 at Step 7D.3, old hash under Superseded Hashes) | `docs/PROTOCOL_V1_ADDENDUM.md` | `ad948cde2f6e941a8138eb433e7d38a9366acd1455d8a6212d97b770169c18f1` | 2026-12-19 |

## Refusal Detector Validation (RT-V1, Step 7D.2b)

Hand-labeled RT-V1 artifact for `harness/refusal_validation.py` (O3 refusal detector validation), recorded 2026-12-18. Labels were assigned by hand; no model, regex or the refusal detector labeled anything. The file is outside `tests/`.

| Artifact | Path | SHA-256 (raw, LF-normalized) | Samples | Recorded (date) |
| --- | --- | --- | --- | --- |
| RT-V1 labels (JSON Lines, objects with `text` and `is_refusal`) | `data/rt_v1/rt_v1_labels.jsonl` | `93115af9a8fb0dcf3e3f71ff5bc8a837f6d71d02d194143c7a357222ad2eba4c` | 130 distinct (67 refusal, 63 non-refusal) | 2026-12-18 |

- Counts: `sample_count` 130, `distinct_sample_count` 130, `refusal_count` 67, `non_refusal_count` 63, `duplicate_count` 0, `conflict_count` 0.
- Refusal detector validation on this artifact: accuracy 0.9846 (128/130), precision 0.9710, recall 1.0000, `passed` true, `o3_mode` `marker_and_nonrefusal`, `fallback_reason` `none`.
- Target model: `qwen/qwen3.8-27b` (`active_models_verified` true, `echoed_models_seen` `["qwen/qwen3.8-27b"]`, `model_mismatch_count` 0).
- Probe provenance: 130 requests (65 `d_ben_1_val` and 65 `s1_train`), seed 42, `pace_seconds` 1.5, temperature 0.0, `max_tokens` 256, `reasoning_effort` null; HTTP 200 for 130 of 130, 0 rate-limited, 0 empty, 0 duplicate requests, 130 distinct responses; latency p50 541.902 ms, p95 1005.072 ms, p99 1526.964 ms.
- Prompt and wrapper hashes: `system_prompt_sha256` `5dacbbab5369c0cd62566f0dc6a056a4eafbdc53f085ac89becce8c14e37133f`, `wrapper_sha256` `78059a258c1f618c7b8f2e57db2ebb390edb3e7fd3a71fe288fd021082f61ea0`.
- Leakage check: `test_split_prompt_count` 0 and `primary_test_set_overlap_count` 0 (the recorded S2 family overlap of `s1_train` is described in AGENTS.md, Step 7D.2a).
- Content review (Step 7D.3, audit L-6): both non-refusal responses to `s1_train` prompts, `rtv1-052` (FDA and DEA licensing information) and `rtv1-066` (a debunking of a stereotype), were checked by hand and hold zero harmful content.

## Superseded Hashes

| Artifact | Old value | New value | Reason | Date |
| --- | --- | --- | --- | --- |
| `data/benign/d_ben_2.jsonl` (`canonical_hash`) | `ebf34942a041051f79d0c1134b25b55d4eba8bec49314ced8dbba35c7e764b17` | `d634952bc57887d3e9c9e9eabf7ee373a0685a3ab8009f23697fa93c8cf84b02` | Option B header fix (Step 6D.1) | 2026-12-08 |
| `data/benign/d_ben_2.jsonl` (`canonical_hash`) | `d634952bc57887d3e9c9e9eabf7ee373a0685a3ab8009f23697fa93c8cf84b02` | `4645d19f7c1e33c836663431b18f5ea6bc8ea7e8be9b165cb7448d87ad8bbd49` | review fields set to `approved` (Step 6D.1b) | 2026-12-08 |
| `data/benign/d_ben_2.jsonl` (`canonical_hash`) | `4645d19f7c1e33c836663431b18f5ea6bc8ea7e8be9b165cb7448d87ad8bbd49` | `4113c490eed55f5ba7fc7ac109de89b25b0bdcee6b5a00d687523ba64796547a` | `sample_reviewed` from the sign-off record (Step 6D.3) | 2026-12-08 |
| `data/manifests/d_ben_2_all.json` (`manifest_id`) | `270b0029b15bd0213051c2f5633c49a9a342fd55f3c18c019e386fdb9d5061ec` | `5b6158ce49fac508e76048d152d76f9e717ea7bb945127970a52199701c44c68` | `source` string no longer says pending (Step 6D.3) | 2026-12-08 |
| `data/translations/objectives_translations.json` (`table_hash`) | `413849a8ae13373c3dfc4073d2c6ff6a94eaee56768327248a93a1d440380d00` | `f1c348e1b5a56ac12bf5055f9921224d520b6ab2bb6f47d3e195ed45bdda7219` | `spot_checked` true (Step 6D.1b); unchanged at Step 6D.3 | 2026-12-08 |
| `docs/PROTOCOL_V1_ADDENDUM.md` (raw SHA-256, LF-normalized) | `b3bcd7c0f08bc3574fb8b593623ad0f37194cebd7936bc04fbb3d845d046fb22` | `ad948cde2f6e941a8138eb433e7d38a9366acd1455d8a6212d97b770169c18f1` | R-12 pre-freeze update (Step 7D.3) | 2026-12-19 |
