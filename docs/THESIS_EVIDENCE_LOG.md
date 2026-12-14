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
