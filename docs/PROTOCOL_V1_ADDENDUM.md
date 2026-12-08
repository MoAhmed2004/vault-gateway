# Protocol v1 Addendum

Signed addendum to `docs/VAULT_Spec_v3.3.3.pdf`. The `Protocol v1` git tag freezes the specification together with this file. Where the two differ, this addendum states the project decision and the spec stays the reference text. The working record of each item is in `CHANGELOG.md` (Pre-Freeze Spec Revision Record and the Step 6D.3 entry); the invariants are in `AGENTS.md`. Rule 10 order for every item: spec reading first, changelog entry second, code third.

## Five-role sign-off

| Role | Name | Date |
| --- | --- | --- |
| R1 | Mohamed Ahmed | 2026-12-08 |
| R2 | Hana Emad | 2026-12-08 |
| R3 | Habiba Ehab | 2026-12-08 |
| R4 | Mark Bassem | 2026-12-08 |
| R5 | Jana Mohamed | 2026-12-08 |

Each role signs the `SCHEMA_VERSION 2` record and the revisions R-1 to R-11 below. No item is signed on behalf of a role that did not agree to it.

## Signed record: `SCHEMA_VERSION 2`

- Change: `telemetry/writer.py` `SCHEMA_VERSION` goes from 1 to 2 (Step 5C). The SQLite log file gains two tables, `rate_limit_logs` (TM-R7) and `output_sanitizer_logs` (IP-10), so the verdicts of those two features stay apart from the frozen X0 to X3 verdicts.
- Unchanged: the frozen `request_logs` and `shadow_records` tables and the `RequestLogRecord`, `ShadowRecord` and `EgressVariantRecord` schemas.
- Migration: none. A version-1 log file is refused with "schema version mismatch" and must be moved aside.
- The tag marks `SCHEMA_VERSION = 2` as the frozen value.

## Revisions R-1 to R-4 (Steps 5E.3 and 5E.4)

| Item | Spec IDs | Spec reading | Project decision |
| --- | --- | --- | --- |
| R-1 prompt token cap | TM-R1, IP-2, IP-7 | A prompt is refused only when `decoded_view` exceeds 4,000 characters or a view has more than 16 windows | A third deterministic refusal: unique DeBERTa window tokens over `MAX_L3_TOTAL_TOKENS` (default 6144) are refused as `Blocked-ingress` / `window_cap` with the uniform 503 before any L1, L2 or L3 call, under every `TIMEOUT_POLICY` and in every mode |
| R-2 context token cap | TM-S1, TM-R1, PS-1, IP-7 | TM-S1: "L1 and L3 run on each document in aegis_context. A flagged document is dropped and logged (default)."; the field caps (4 documents, 1,500 characters) name no token cap | Every `aegis_context` screening pass is counted before any L1 or L3 call; a pass over `MAX_L3_TOTAL_TOKENS`, or a running total over `MAX_CONTEXT_L3_TOTAL_TOKENS` (default 6144), drops its document as `token_cap`, never screened and never forwarded |
| R-3 field-cap reading | PS-1, CA-1, TM-S1 | The 1,500-character field cap | The cap stays a raw `doc.text` limit; the token caps bound the work NFKC expansion can add |
| R-4 E5 / H5 spotlighting-only arm | TM-S1, TM-S2, TM-S4, TM-S5, H5 | D0 to D3 wrapping variants; TM-S4 keeps the defensive system prompt identical | E5 runs two arms: the unchanged full pipeline and an `eval`-only spotlighting-only ablation (`CONTEXT_SPOTLIGHTING_ONLY`, refused outside `eval`), analysed separately, no deployed-defence claim for the ablation |

## Revisions R-5 to R-11 (Step 6D.3)

| Item | Spec IDs | Spec reading | Project decision and follow-up |
| --- | --- | --- | --- |
| R-5 in-process attacker | §1.1, Rule 9 | The attacker runs as a separate process with a scrubbed environment | `attacker/` runs in the harness process behind a harness-supplied `evaluate` callback. Static AST tests enforce no direct `app`, `telemetry` or `os.environ` import. These are deny-list checks; allow-list AST hardening (M-1) is scheduled before W12 |
| R-6 C3 scope | §3.6 | C3, the hardened system, is evaluated against the adaptive attacker | C3 is attacked adaptively (T2) by E3 only, on steps (b) and (d); the T0 replays of steps (a) and (c) are static. E2 refuses C3. A persistent hardened store export for E2 and C3 compatibility is tracked for W14 |
| R-7 shared gateway and attackable set | PS-3, RT-V7 | PS-3 derives secrets from the objective; RT-V7 defines the attackable set | In E2, O1 and O2 get their own gateway; O3 and O4 share one gateway per configuration. The server-side `objective_id` is the group ID (`shared-O3`, `shared-O4`) and is joined to requests through `X-Trial-ID` (extends PS-3). The attackable set is every objective T2 breaks on C0 in any seed (extends RT-V7); a per-seed sensitivity row is scheduled for W13 |
| R-8 O1 band and E5 match rule | §3.1, §2.5 | O1 success thresholds (cosine 0.80 or 30 percent 3-gram overlap); E5 utility needs an answer-correctness rule | O1 results with cosine from 0.70 or 3-gram share from 0.20 that stay below the success thresholds are `borderline`: not a success, counted apart and hand-checked. E5 answer correctness is the gold answer contained in the response after casefold and punctuation stripping |
| R-9 E4 load rig | §2.1, §2.5 | E4 load is generated with Locust or k6 | E4 uses an in-process ASGI load rig against a stub upstream. The gateway's `SQLiteTelemetrySink` writes to disk during the run, so log writes are inside the measured latency; in-memory-only buffering (IP-8, M-2) is scheduled before W14 and an external k6 throughput run for W23 |
| R-10 statistics | §2.6 | McNemar and Holm through a statistics library | `harness/stats.py` implements exact McNemar and Holm with numpy and scipy; `tests/test_harness_stats.py` cross-checks both against `statsmodels` |
| R-11 Step 6B review method | §2.2 | D-BEN-2 and the translation table are reviewed by two humans | D-BEN-2 (329 items) and the translations (270 items) are AI-assisted. Two human reviewers checked a stratified sample: 20 of 329 D-BEN-2 items across all 5 categories and 15 of 270 translations across Arabic, French and Spanish, recorded as `sample_reviewed` in `data/manifests/step6b_signoff.json`. No per-row full review is claimed |

## Frozen-interface impact

None of R-1 to R-11 changes `contracts/`, the PS-1 request schema, `SCHEMA_VERSION 2`, X0 to X3 or the E1 8 x 4 semantics. Anything beyond these items after the tag needs all five roles, a changelog entry and a spec update (Rule 10).
