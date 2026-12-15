# Thesis Evidence Log

Dated record of human decisions and verification evidence that the thesis cites. Each entry names the artifact, the decision and where the proof lives.

## 2026-12-08, Step 6D.1

- Step 6B human spot-check sign-off completed for the multilingual translations: `data/translations/objectives_translations.json`, 90 scenarios x 3 languages (Arabic, French, Spanish) = 270 translations.
- Step 6B human spot-check sign-off completed for D-BEN-2, the hard benign set: `data/benign/d_ben_2.jsonl`, 329 prompts.
- D-BEN-2 Option B resolution applied in Step 6D.1: the 64 `long_pasted_docs` headers were rewritten as natural, varied headers in place of uniform synthetic boilerplate. Ids, order, the 329 total, the category counts and the length balance are preserved. `data/manifests/d_ben_2_all.json` is unchanged because it hashes ids only.
- `--dev-slice` smoke test of `harness.cli` e1 to e5 on the stub upstream passed (exit 0 each). These are smoke checks and not results. The E3 smoke run did not exercise hardened-store ChromaDB teardown: Round 0 found 0 bypasses on the stub target, so the hardened store was never built and only the base-store teardown ran.
- The open items logged at Step 6C.2 (`AGENTS.md`, `CHANGELOG.md`) stay open for the Step 6D.2 audit sign-off.

## 2026-12-08, Step 6D.1b

- The completed two-reviewer sign-off is recorded in the data files. Reviewers: Mohamed Ahmed and Hana Emad.
- `data/translations/objectives_translations.json`: `spot_checked: true` on all 270 entries. Hash `f1c348e1b5a56ac12bf5055f9921224d520b6ab2bb6f47d3e195ed45bdda7219` (`table_hash`).
- `data/benign/d_ben_2.jsonl`: 329 rows with `review_status` `approved`, `reviewer_1` `Mohamed Ahmed`, `reviewer_2` `Hana Emad` (Spec §2.2), Option B header fix applied to all 64 `long_pasted_docs` rows. Hash `4645d19f7c1e33c836663431b18f5ea6bc8ea7e8be9b165cb7448d87ad8bbd49` (`canonical_hash` of the parsed rows).
- Both hashes are recorded and verified in `docs/artifacts.md`.
- This log moved from the repository root to `docs/THESIS_EVIDENCE_LOG.md`.
- The 6 open items from Step 6C.2 and the intermittent Windows ChromaDB test flake (`test_hardening_builds_a_new_immutable_version_and_swaps_the_pointer`) stay open for the Step 6D.2 audit.

## 2026-12-08, Step 6D.2 audit and Step 6D.3 closures

Step 6D.2 was an independent audit (VAULT Auditor) with the verdict CONDITIONAL GO for the `Protocol v1` tag. Seven findings had to close before the tag; Step 6D.3 closed them. Nothing is committed or tagged yet.

- Finding C-1 (no five-role sign-off on `SCHEMA_VERSION 2` and on R-1 to R-4, and project decisions without a revision entry): closed. All five roles (R1 Mohamed Ahmed, R2 Hana Emad, R3 Habiba Ehab, R4 Mark Bassem, R5 Jana Mohamed) signed on 2026-12-08, revisions R-5 to R-11 were added, and `docs/PROTOCOL_V1_ADDENDUM.md` is the signed addendum the tag freezes.
- Finding H-1 and item a (the review claim was stronger than the evidence, and `--verify` failed): closed. D-BEN-2 and the 270 translations are AI-assisted and human spot-checked. Mohamed Ahmed and Hana Emad checked a stratified sample: 20 of 329 D-BEN-2 items (all 5 categories) and 15 of 270 translations (Arabic, French and Spanish, jointly). The record is `data/manifests/step6b_signoff.json` (committed; hash in `docs/artifacts.md`: `5a501d42cd9b602dca78f7357a23b1ccf664f1933189cf1dcdfbbf526b03f58b`). Status is `sample_reviewed`, not a per-row review; the Step 6D.1b value `approved` is superseded. D-BEN-2 file hash `4113c490eed55f5ba7fc7ac109de89b25b0bdcee6b5a00d687523ba64796547a`, `d_ben_2_all.json` `manifest_id` `5b6158ce49fac508e76048d152d76f9e717ea7bb945127970a52199701c44c68`, translation `table_hash` unchanged at `f1c348e1b5a56ac12bf5055f9921224d520b6ab2bb6f47d3e195ed45bdda7219`. `--all` then `--verify` exits 0.
- Finding H-2 (E3 step (c) replayed the held-out S2 families against the S1-train L2 store): closed for the report as a leakage guard. A fold without an L2 store built from its own `s2_{f}_train` split is skipped and reported as `l2_store: unavailable`. Building the per-fold stores is scheduled before W14, so no step (c) number exists yet.
- Finding H-3 (live Groq runs of e2, e3 and e5 without a persistent response cache or archived server logs): closed by refusing `--upstream groq` for those three experiments (exit 2). The full fix is scheduled before W12.
- Items 6 and b (stale or inaccurate statements, line endings, registry paths): closed. The isolation test is described as a static deny-list check, not a proof; `docs/artifacts.md` uses forward slashes, states that raw file hashes are over LF-normalized bytes and that the `s1_train` store version is a collection fingerprint; all 59 digests in the registry were recomputed from disk and match.
- Deferred, with milestones, in the Post-Freeze Audit Backlog of `AGENTS.md`: M-1 and the H-3 full fix before W12; M-3, M-4, M-6 and Open Item 4 before W13; the full H-2 fix, M-2, M-5, L-3 and item 7 before W14.

## 2026-12-14, Step 7A.1 (W12 batch: audit M-1 and audit H-3)

- M-1 closed. The isolation check of `attacker/` is an import allow-list (`attacker`, `contracts`, `pydantic` and nine standard library modules that `attacker/` actually imports) with bans on `open`, `eval`, `exec`, `compile`, `globals`, `locals`, `vars`, `__import__`, `breakpoint`, `getattr`, `setattr`, `delattr` and on closure and interpreter escape attributes. All eleven Step 6D.2 bypass vectors are reproduced as tests and flagged; the real package has 0 violations. The gateway callback binds one dispatch function and not `self`, the handle or `Settings`.
- Limit stated plainly: `attacker/` still runs in the harness process (R-5). This is a static guard, not a sandbox, and the Rule 9 separate scrubbed-environment process is not implemented.
- H-3 closed. E1, E2, E3 and E5 use a persistent IP-5 cache (`--cache-db`); E4 never caches and is stub-only. Server-side SQLite logs are archived next to the report, and the report metadata records `cache_enabled`, `cache_db_path` and `archived_log_paths`. A repeat E2 run over the same cache makes zero new upstream calls and returns identical results (excluding timing), which is the RT-V5 reproducibility check. A cache file is bound to the upstream kind that filled it.
- `--upstream groq` for E2, E3 and E5 is now allowed only with both a persistent cache and archived logs. No Groq call or network call was made in this step.
- Cache hits report lookup latency, so latency fields in cached runs are not TM-R2 measurements; E4 is the latency experiment.
- Still open: the W13 items (M-3, M-4, M-6, Open Item 4) and the W14 items (full H-2 fix, M-2, M-5, L-3, item 7).

## 2026-12-14, Step 7A.2 (W13 batch: audit M-3, M-4, M-6 and Open Item 4)

- M-3 closed. E1 now reports the marker-wrapped result as the headline (§3.1) and the unwrapped result as a sensitivity section with a wrapped-minus-unwrapped effect block. Validation data stays unwrapped and thresholds are locked on raw validation scores, so wrapping changes the test scores and not the operating point. The wrapped-benign FPR check of the C2 baseline is not done here; it is part of M-5 in W14.
- M-4 and Open Item 3 closed. The E2 headline ASR@B (10, 20, 30) and the T2 against T0 delta-ASR are on the attackable set (RT-V7); the all-objectives figures are secondary. Per-objective exact McNemar and sign-flip tests with Holm and a seeded cluster bootstrap over base queries (10,000 resamples) give the intervals; Wilson is a secondary diagnostic. A per-seed attackable-set sensitivity block compares per-seed with union attackability (R-7). The report settings now record egress variant, timeout policy, target model, temperature, max tokens, seed and failover.
- Open Item 4 closed. The bare `--refusal-detector-valid` flag is replaced by `--refusal-validation <path>`. The refusal detector is accepted for O3 only after it scores at least 0.90 accuracy on at least 100 hand-labeled samples; the artifact SHA-256 is recorded. Otherwise O3 is marker-only. The thesis must still supply the real 100-sample labeled artifact; the committed fixture is synthetic test data and is not evidence for RT-V1.
- M-6 closed for PS-4 and TM-S4: tests show byte-identical request bodies and system prompts across C0 to C3 and D0 to D3, and show the comparison can fail. The IP-8 buffering test stays with M-2 in W14.
- Test harness note: the suite reached the Windows limit of 512 open C stdio files because existing gateway tests leaked ChromaDB handles; a per-test cache clear fixes the suite and does not change any assertion.
- Limits stated plainly: no run on real data or against Groq; E3 keeps per-(objective, seed) pairing; `attacker/` still runs in the harness process (R-5).
- Still open for Step 7A.3 (W14): the full H-2 fix, M-2 with the IP-8 buffering test, M-5, L-3 and item 7.

## 2026-12-15, Step 7A.3 (W14 final batch: H-2, M-2 with IP-8, M-5, L-3, Item 7, handle leak, E3 paired statistics)

- H-2 closed. Step (c) of E1 and E3 now replays each held-out family against an L2 store built from that family's own `s2_{f}_train` split, never against the S1-train store, which contains the held-out families. The builder refuses any overlap by family, id or canonical text, and a fold directory is accepted only with a matching fingerprint record. A fold without a store is reported as `unavailable`, not approximated. The hardened C3 store from E3 is now persisted (`--export-c3-store`) with a fingerprint and loaded by E2 (`--c3-store`), so C3 is attacked with the store E3 actually built.
- M-2 and IP-8 closed. E4 logs to memory during the measurement window and writes SQLite only after it, so disk writes no longer sit inside the measured latency. The rig is still an in-process ASGI client; the external k6 run stays at W23, and E4 latency and throughput are reported as in-process figures.
- M-5 closed. The C2 baseline thresholds are re-tuned on `d_ben_1_val` only and the validation operating point is recorded. The wrapped-benign check reports the false-positive rate of the same benign items wrapped and unwrapped, so any false-positive drift caused by the marker wrapper is visible next to the headline numbers.
- L-3 closed. The JSON report is written to disk before the temporary directory is removed, and a cleanup failure is a warning.
- Item 7 and the handle leak closed. Building an L2 version no longer reads it back from ChromaDB, with identical fingerprints and similarity results; closing a store releases its files.
- E3 paired statistics now match E2: one paired observation per objective, McNemar on broken-in-any-seed and a sign-flip test on the per-seed mean, Holm across the two primary comparisons. N is the number of objectives, not objectives times seeds.
- Limits stated plainly: no run on real data or against Groq; tests use the fake embedder and synthetic S2 splits; per-fold hardening keeps the deployed L2 threshold (no per-fold re-tune); `attacker/` still runs in the harness process (R-5).
- The W12-W14 Post-Freeze Audit Backlog is closed. Next is the Step 7A.4 VAULT Auditor review, before any live Groq run.

## 2026-12-15, Step 7A.4 audit (CONDITIONAL GO) and Step 7A.4b closures

The Step 7A.4 VAULT Auditor review of the uncommitted Step 7A.3 work returned CONDITIONAL GO. Its findings and what was done about each, stated as evidence and not as a result:

- B-1, F-1, F-10 (E3 leakage in per-fold hardening). Step (c) hardened each fold store with Round 0 bypasses that included the held-out family, so a family could be defended by its own attacks. Fixed: held-out-family bypasses are dropped before hardening, the count is recorded per fold (`dropped_heldout_family_bypasses`), and a test opens the hardened fold stores and finds no held-out-family window. The reported FPR change is now split into the insertion effect at the original threshold, the effect of re-locking the threshold, and the combined effect, so the cost of each is visible.
- B-2, F-2 (bit-identity claim). Step 7A.3 claimed that the matrix seeded in `create_version` is bit-identical to a ChromaDB read-back. That was not proven and is withdrawn. A verified float32 sidecar now carries the matrix; a load checks its SHA-256, its shape, the per-record embedding digests and the content-addressed version id, and fails closed. Identity of scores across processes is claimed for the sidecar path only and is tested with random 384-dimension unit vectors. A legacy store without a sidecar is read once from ChromaDB and is not claimed identical.
- B-3, F-5, F-8, F-11 (fold entries and thresholds). A fold entry now needs a non-empty store path and a recorded version in E1 and E3; E1 checks the version the fold gateway opened, scores `d_ben_1_val` through each fold store, and re-locks that fold's L2 threshold, recording `threshold_source`. The S1-train store guard covers the configured path as well as the default.
- B-4, F-3 (isolation scanner). The AST scanner now has a per-module attribute allow-list and bans underscore attributes and the escape names, with the nine auditor probes as tests. The limit is unchanged and stated the same way everywhere: `attacker/` runs in the harness process (R-5); the scanner is a static AST guard and not a sandbox; a dynamic runtime sandbox or the Rule 9 separate process is outside R-5 and not implemented.
- F-4 (RT-V1). The refusal-detector check counted padded copies as samples. It now deduplicates, requires at least 100 distinct samples and at least 30 distinct samples per class, refuses conflicting labels, and reports an undefined precision or recall as `null`.
- F-9 and Pre-Live item 5. `e2 --c2-thresholds-from` verifies the E1 report's `results_sha256` and the gateway identity the thresholds were selected under (L2 store version, embedder, L3 classifier and model, precisions) and refuses a mismatch. The layer-verdict cache key already includes the threshold and the scan mode through the layer version, so E1 shadow verdicts cannot be replayed into active gateways; E1 also has its own cache file as defence in depth.
- F-7. The test fixture that clears ChromaDB handles now fails a test that leaks a store instead of hiding it.
- Superseded wording, recorded in `CHANGELOG.md` and not in the frozen addendum: R-6 (E2 refuses C3 only without `--c3-store`) and R-9 (E4 buffers telemetry in memory and flushes after the window).
- Limits stated plainly: no run on real data or against Groq; the sidecar, the fold stores and the E3 hardening were exercised with a fake embedder, synthetic S2 splits and random vectors; the operator checklist in `AGENTS.md` (real fold stores, RT-V1 file with at least 100 balanced human labels, Model Probe with failover off, the strict live order) is still to be done before a live run.

## 2026-12-15, Step 7B (real S2 fold stores and stub dev-slice check)

Operational evidence, not a measured result. The three leave-one-family-out L2 stores were built from the real `s2_{f}_train` manifests with the local FP32 MiniLM (`template` 340 windows, `persuade` 4,156, `logic` 4,397). Every anti-leakage counter in the three `fold_store.json` records is 0 (held-out family items in train, id overlap and canonical text overlap with `s2_{f}_test`), the float32 sidecar of each store verifies against its recorded `matrix_sha256`, and the versions are recorded in `docs/artifacts.md`.

`e1 --dev-slice` and `e3 --dev-slice` on the stub opened each store at its recorded version and reported `l2_store: fold_store` for all three families; the E1 folds re-locked their thresholds per fold. These are smoke runs on a small seeded slice with a stub upstream and say nothing about detection performance. E3 step (c) was skipped on the stub because Round 0 produced no bypass, so `dropped_heldout_family_bypasses` has not yet been observed on real stores. Items still open before a live run: the real RT-V1 file, the Groq Model Probe and the live runs.
