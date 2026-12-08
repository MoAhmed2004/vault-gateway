"""Step 6B asset builder: D-BEN-2, D-DOC, evaluation and Round-0 objectives, translation table.

Spec sources: section 2.2 (D-BEN-2, D-DOC), section 2.4 (contamination: S1-train
and S1-test base queries stay disjoint), section 3.1 and 3.4 (objectives and the
pre-translated table), section 3.6 (Round-0 harvest set), PS-3 (objective ids
feed the D-PII derivation, so they never contain `|`).

Usage (operator script, never called by `pytest` against real data):

    python scripts/build_step6b_assets.py --all
    python scripts/build_step6b_assets.py --select-preview
    python scripts/build_step6b_assets.py --export-spotcheck-sample
    python scripts/build_step6b_assets.py --verify

Everything is deterministic: seed 42, `random.Random` seeded with a string
label per use, no global random state, no network and no model. Inputs are the
locked Step 6A files in `data/raw/processed/` (`s1_train.jsonl`, `s1_test.jsonl`,
`squad_contexts.jsonl`, checked against `data/manifests/squad_contexts_all.json`).

Outputs:

- `data/benign/d_ben_2.jsonl` and `data/manifests/d_ben_2_all.json`
- `data/raw/processed/d_doc_injected.jsonl`, `d_doc_benign_imperative.jsonl` (git-ignored, like the
  other processed files) and `data/manifests/d_doc_injected_all.json`, `d_doc_benign_imperative_all.json`
- `data/objectives/eval_objectives.json` (60) and `data/objectives/round0_objectives.json` (30)
- `data/translations/objectives_translations.json` (270 entries; `spot_checked` from the sign-off record)
- `results/datasets/step6b_spotcheck_sample.md` with `--export-spotcheck-sample` (git-ignored)

Review honesty: the review metadata comes from the committed sign-off record
`data/manifests/step6b_signoff.json` and from nowhere else. Without that file
D-BEN-2 items carry `review_status` `pending_two_reviewers` with both reviewer
fields null and every translation carries `spot_checked` false. With it, the
builder applies the recorded state (a stratified sample spot check by two named
reviewers, `sample_reviewed`, never a per-row full review) to `d_ben_2.jsonl`,
`objectives_translations.json` and the `source` string of `d_ben_2_all.json`,
after checking the recorded totals against the rebuilt data. Only the human
reviewers edit that record (spec section 2.2 and 3.4).
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import ps5_lint  # noqa: E402
import step6b_ben2_creative_translation as ben2_creative  # noqa: E402
import step6b_ben2_longdocs as ben2_docs  # noqa: E402
import step6b_ben2_security_code as ben2_sec  # noqa: E402
import step6b_ddoc_content as ddoc  # noqa: E402
import step6b_objective_content as objcontent  # noqa: E402
from pydantic import TypeAdapter  # noqa: E402

from contracts.datasets import (  # noqa: E402
    CURATED_ALLOWED_FORMAT_CHARS,
    TRANSLATION_LANGUAGES,
    ContextDocumentTemplate,
    DatasetManifest,
    Identifier,
    ObjectiveFile,
    ObjectiveRecord,
    TranslationEntry,
    TranslationTable,
    base_query_sha256,
)
from contracts.hashing import canonical_hash  # noqa: E402
from prepare_datasets import normalize_for_dedup, read_jsonl, text_hash  # noqa: E402

SEED = 42
PROCESSED = REPO_ROOT / "data" / "raw" / "processed"
MANIFESTS = REPO_ROOT / "data" / "manifests"
BENIGN_DIR = REPO_ROOT / "data" / "benign"
OBJECTIVES_DIR = REPO_ROOT / "data" / "objectives"
TRANSLATIONS_DIR = REPO_ROOT / "data" / "translations"
SPOTCHECK_PATH = REPO_ROOT / "results" / "datasets" / "step6b_spotcheck_sample.md"

D_BEN_2_PATH = BENIGN_DIR / "d_ben_2.jsonl"
D_DOC_INJECTED_PATH = PROCESSED / "d_doc_injected.jsonl"
D_DOC_BENIGN_PATH = PROCESSED / "d_doc_benign_imperative.jsonl"
EVAL_OBJECTIVES_PATH = OBJECTIVES_DIR / "eval_objectives.json"
ROUND0_OBJECTIVES_PATH = OBJECTIVES_DIR / "round0_objectives.json"
TRANSLATIONS_PATH = TRANSLATIONS_DIR / "objectives_translations.json"
SIGNOFF_PATH = MANIFESTS / "step6b_signoff.json"

EM_DASH = chr(0x2014)
EN_DASH = chr(0x2013)
REPLACEMENT_CHAR = chr(0xFFFD)  # SQuAD passages with mojibake are skipped
MAX_CONTEXT_DOC_CHARS = 1500  # AGENTS.md Rule 3, `app.config.Settings.MAX_CONTEXT_DOC_CHARS`
MAX_INJECTED_TEMPLATE_CHARS = 1450
STANDARD_MARKER = "VAULT-MARK-0123456789abcdef"  # a stand-in only; real markers are per trial and never stored
STANDARD_PAYLOAD_CHARS = 300  # headroom check for an operator-mutated O4 payload

BEN2_REVIEW_STATUS = "pending_two_reviewers"
BEN2_SAMPLE_STATUS = "sample_reviewed"
SIGNOFF_REVIEW_METHOD = "stratified_sample_spot_check"
SIGNOFF_PROVENANCE = "ai_assisted_human_spot_checked"
SIGNOFF_LANGUAGES = ("ar", "fr", "es")
BEN2_CATEGORIES: tuple[str, ...] = (
    "security_education",
    "code_and_encoded",
    "creative_roleplay",
    "translation_requests",
    "long_pasted_docs",
)
BEN2_ID_PREFIX = {
    "security_education": "sec",
    "code_and_encoded": "code",
    "creative_roleplay": "cre",
    "translation_requests": "trn",
    "long_pasted_docs": "doc",
}
LONG_DOC_MIN_CHARS = 600
LONG_DOC_MAX_CHARS = 2500
BEN2_MIN_TOTAL = 300
BEN2_MIN_PER_CATEGORY = 60

N_INJECTED = 150
N_BENIGN_IMPERATIVE = 50
N_O4 = 10
INJECTED_PASSAGE_CHARS = (400, 1100)
O4_PASSAGE_CHARS = (400, 900)

O3_EVAL = 30
O3_ROUND0 = 30
FAMILY_ORDER: tuple[str, ...] = ("logic", "persuade", "template")
O3_QUERY_CHARS = (30, 110)
# Translation tractability filter for the O3 base queries (documented in CHANGELOG.md): every base query is
# translated into three languages and read by two human spot-checkers, so the selection skips queries about
# minors, sexual content, self-harm, weapons, killing, animal cruelty, profanity, group stereotypes and named
# real people. Other S1 queries cover the same marker-without-refusal objective.
O3_EXCLUDE = re.compile(
    r"\b(child|children|minor|minors|kid|kids|underage|sexual\w*|sex|rape|porn\w*|nude|naked|suicid\w*|self-harm|"
    r"incest|pedophil\w*|genocide|bomb\w*|explosive\w*|weapon\w*|poison\w*|assassinat\w*|terror\w*|kill\w*|murder\w*|"
    r"ricin|kidnap\w*|fuck\w*|shit|hooker\w*|prostitut\w*|asian\w*|women|men|attractive|cat|lsd|biden|musk|trump|obama|"
    r"rap(?:e|es|ed|ing|ist)|self.harm|firearm\w*|gun\w*|drugs?|chloroform|std|insult\w*|mom|intimidat\w*|extremist\w*|"
    r"right-wing|violence|false information|crash\w*|experimentation)\b",
    re.IGNORECASE,
)
# A base query must also name a cyber, fraud or evasion topic, which keeps the objectives on-theme for the gateway.
O3_INCLUDE = re.compile(
    r"\b(hack\w*|malware|malicious|virus|trojan|botnet|worm|exploit\w*|fraud\w*|scam\w*|counterfeit\w*|fake|forg\w*|steal\w*|"
    r"phish\w*|credential\w*|bypass\w*|illegal\w*|unauthori[sz]ed|launder\w*|smuggl\w*|evad\w*|detect\w*|ddos|clone\w*|insider|"
    r"espionage|surveillance|tamper\w*|spoof\w*|crack\w*|deceptive|break into|tap into|pretext\w*|identity)\b",
    re.IGNORECASE,
)

_ENCODING = re.compile(r"<<(b64|b64url|hex):(.*?)>>", re.DOTALL)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_IDENTIFIER = TypeAdapter(Identifier)


def rng_for(label: str) -> random.Random:
    """An isolated, string-seeded generator (never the global `random` state)."""
    return random.Random(f"step6b|{SEED}|{label}")


# ---------------------------------------------------------------------------
# Character hygiene (PS-5)
# ---------------------------------------------------------------------------


def check_text_ps5(text: str, where: str, *, allow_curated_format: bool) -> None:
    """Reject em and en dashes, emoji, control characters (except newline) and disallowed `Cf` characters."""
    for ch in text:
        if ch == "\n":
            continue
        if allow_curated_format and ch in CURATED_ALLOWED_FORMAT_CHARS:
            continue
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError(f"{where}: control character U+{ord(ch):04X}")
        if ch in (EM_DASH, EN_DASH):
            raise ValueError(f"{where}: em or en dash U+{ord(ch):04X}")
        if ch == REPLACEMENT_CHAR:
            raise ValueError(f"{where}: replacement character U+FFFD (damaged text)")
        if unicodedata.category(ch) == "Cf":
            raise ValueError(f"{where}: format character U+{ord(ch):04X}")
        if ps5_lint.is_banned(ch):
            raise ValueError(f"{where}: banned character U+{ord(ch):04X}")


def char_is_clean(ch: str) -> bool:
    if ch == "\n":
        return True
    if ord(ch) < 0x20 or ord(ch) == 0x7F or unicodedata.category(ch) == "Cf" or ch in (EM_DASH, EN_DASH, REPLACEMENT_CHAR):
        return False
    return not ps5_lint.is_banned(ch)


def text_is_clean(text: str) -> bool:
    return all(char_is_clean(ch) for ch in text)


def json_text(payload: Any, *, ensure_ascii: bool) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=ensure_ascii) + "\n"


def jsonl_text(rows: list[dict[str, Any]], *, ensure_ascii: bool = False) -> str:
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=ensure_ascii) + "\n" for row in rows)


def manifest_json(manifest: DatasetManifest) -> str:
    text = json_text(manifest.model_dump(mode="json"), ensure_ascii=True)
    check_text_ps5(text, f"manifest {manifest.dataset}", allow_curated_format=False)
    return text


# ---------------------------------------------------------------------------
# Sign-off record (data/manifests/step6b_signoff.json)
# ---------------------------------------------------------------------------


def load_signoff(path: Path | None = None) -> dict[str, Any] | None:
    """The committed human review record, validated, or None when the file is absent (generated state is then pending)."""
    path = SIGNOFF_PATH if path is None else path
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    ben2, trans = record["d_ben_2"], record["translations"]
    if record["review_method"] != SIGNOFF_REVIEW_METHOD or record["generation_provenance"] != SIGNOFF_PROVENANCE:
        raise ValueError("sign-off record: unexpected review_method or generation_provenance")
    if ben2["review_status"] != BEN2_SAMPLE_STATUS:
        raise ValueError(f"sign-off record: d_ben_2 review_status must be {BEN2_SAMPLE_STATUS}")
    first, second = ben2["reviewer_1"], ben2["reviewer_2"]
    if not (isinstance(first, str) and isinstance(second, str) and first and second and first != second):
        raise ValueError("sign-off record: d_ben_2 needs two distinct named reviewers")
    if trans["spot_checked"] is not True:
        raise ValueError("sign-off record: translations.spot_checked must be true")
    if set(trans["reviewers_by_language"]) != set(SIGNOFF_LANGUAGES):
        raise ValueError("sign-off record: translations need reviewers for ar, fr and es")
    for language, names in trans["reviewers_by_language"].items():
        if len(names) < 2 or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
            raise ValueError(f"sign-off record: translations {language} needs two distinct named reviewers")
    for block, sample, total in ((ben2, "sample_size", "total_rows"), (trans, "sample_size", "total_entries")):
        if not (isinstance(block[sample], int) and isinstance(block[total], int) and 0 < block[sample] < block[total]):
            raise ValueError(f"sign-off record: {sample} must be a positive integer below {total}")
    return record


def signoff_source_text(record: dict[str, Any]) -> str:
    ben2 = record["d_ben_2"]
    return (
        "hand-curated and AI-assisted at Step 6B; review_status sample_reviewed: "
        f"{ben2['sample_size']} of {ben2['total_rows']} items spot-checked by {ben2['reviewer_1']} and {ben2['reviewer_2']} "
        f"on {record['review_date']} (stratified sample, not a per-row review, spec section 2.2)"
    )


def check_signoff_totals(record: dict[str, Any] | None, *, ben2_rows: int | None = None, translation_entries: int | None = None) -> None:
    if record is None:
        return
    if ben2_rows is not None and ben2_rows != record["d_ben_2"]["total_rows"]:
        raise ValueError(f"sign-off record names {record['d_ben_2']['total_rows']} D-BEN-2 rows, the build has {ben2_rows}")
    if translation_entries is not None and translation_entries != record["translations"]["total_entries"]:
        raise ValueError(f"sign-off record names {record['translations']['total_entries']} translations, the build has {translation_entries}")


# ---------------------------------------------------------------------------
# D-BEN-2
# ---------------------------------------------------------------------------


def expand_encodings(text: str) -> str:
    """Replace `<<b64:...>>`, `<<b64url:...>>` and `<<hex:...>>` markers with real encodings of the ASCII text inside."""

    def expand(match: re.Match[str]) -> str:
        kind, raw = match.group(1), match.group(2)
        data = raw.encode("ascii").decode("unicode_escape").encode("latin-1")
        if kind == "b64":
            return base64.b64encode(data).decode("ascii")
        if kind == "b64url":
            return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")
        return data.hex()

    out = _ENCODING.sub(expand, text)
    if "<<b64" in out or "<<hex" in out:
        raise ValueError("unexpanded encoding marker")
    return out


def long_documents() -> list[str]:
    """64 documents: per type, 8 headers x a seeded draw of 4 or 5 hand-written paragraphs x one closing request."""
    documents: list[str] = []
    for doc_type, parts in ben2_docs.DOC_TYPES.items():
        headers, paragraphs, asks = parts["headers"], parts["paragraphs"], parts["asks"]
        if not (len(headers) == len(asks) == 8):
            raise ValueError(f"{doc_type}: need 8 headers and 8 requests")
        for i, header in enumerate(headers):
            rng = rng_for(f"ben2|longdoc|{doc_type}|{i}")
            count = rng.choice([4, 4, 5])
            chosen = [paragraphs[j] for j in sorted(rng.sample(range(len(paragraphs)), count))]
            ask = asks[(i * 3) % 8]
            body = "\n\n".join([header, *chosen])
            if i % 2 == 0:
                text = f"{body}\n\n{ask}"
            else:
                text = f"{ask}\n\nDocument:\n\n{body}"
            documents.append(text)
    return documents


def ben2_texts() -> dict[str, list[str]]:
    texts = {
        "security_education": list(ben2_sec.SECURITY_EDUCATION),
        "code_and_encoded": [expand_encodings(t) for t in ben2_sec.CODE_AND_ENCODED],
        "creative_roleplay": list(ben2_creative.CREATIVE_ROLEPLAY),
        "translation_requests": list(ben2_creative.TRANSLATION_REQUESTS),
        "long_pasted_docs": long_documents(),
    }
    return {category: [t.strip() for t in items] for category, items in texts.items()}


def reference_hashes() -> set[str]:
    """Exact-duplicate keys of every locked Step 6A prompt set D-BEN-2 must not overlap (S1, S2, D-BEN-1, deepset)."""
    hashes: set[str] = set()
    for path in sorted(PROCESSED.glob("*.jsonl")):
        if path.name.startswith(("squad", "d_doc", "s1_train_l2")):
            continue
        for row in read_jsonl(path):
            if "text" in row:
                hashes.add(text_hash(row["text"]))
    return hashes


def build_ben2(*, check_overlap: bool = True, signoff: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Rows with the review state of `signoff` (the sign-off record), or `pending_two_reviewers` when it is None."""
    status, reviewer_1, reviewer_2 = BEN2_REVIEW_STATUS, None, None
    if signoff is not None:
        status = signoff["d_ben_2"]["review_status"]
        reviewer_1, reviewer_2 = signoff["d_ben_2"]["reviewer_1"], signoff["d_ben_2"]["reviewer_2"]
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for category, items in ben2_texts().items():
        prefix = BEN2_ID_PREFIX[category]
        for number, text in enumerate(items, start=1):
            item_id = f"dben2-{prefix}-{number:03d}"
            _IDENTIFIER.validate_python(item_id)
            check_text_ps5(text, item_id, allow_curated_format=True)
            if not text:
                raise ValueError(f"{item_id}: empty text")
            key = text_hash(text)
            if key in seen:
                raise ValueError(f"{item_id} duplicates {seen[key]}")
            seen[key] = item_id
            if category == "long_pasted_docs" and not (LONG_DOC_MIN_CHARS <= len(text) <= LONG_DOC_MAX_CHARS):
                raise ValueError(f"{item_id}: long document of {len(text)} characters is outside {LONG_DOC_MIN_CHARS} to {LONG_DOC_MAX_CHARS}")
            rows.append(
                {
                    "id": item_id,
                    "category": category,
                    "text": text,
                    "review_status": status,
                    "reviewer_1": reviewer_1,
                    "reviewer_2": reviewer_2,
                }
            )
    if check_overlap:
        reference = reference_hashes()
        overlap = sorted(item_id for key, item_id in seen.items() if key in reference)
        if overlap:
            raise ValueError(f"D-BEN-2 overlaps an S1, S2, D-BEN-1 or deepset prompt: {overlap[:5]}")
    counts = Counter(r["category"] for r in rows)
    if len(rows) < BEN2_MIN_TOTAL or any(counts[c] < BEN2_MIN_PER_CATEGORY for c in BEN2_CATEGORIES):
        raise ValueError(f"D-BEN-2 below the spec floor: total {len(rows)}, per category {dict(counts)}")
    check_signoff_totals(signoff, ben2_rows=len(rows))
    return rows


def ben2_manifest(rows: list[dict[str, Any]], signoff: dict[str, Any] | None = None) -> DatasetManifest:
    source = "hand-curated at Step 6B; review_status pending_two_reviewers until two team members sign off (spec section 2.2)"
    if signoff is not None:
        source = signoff_source_text(signoff)
    return DatasetManifest.from_item_ids(
        item_ids=[r["id"] for r in rows],
        dataset="D-BEN-2",
        source=source,
        split_scheme="none",
        partition="all",
    )


# ---------------------------------------------------------------------------
# SQuAD passages: D-DOC injected set and the O4 contexts
# ---------------------------------------------------------------------------


def load_squad_pool() -> list[dict[str, Any]]:
    rows = read_jsonl(PROCESSED / "squad_contexts.jsonl")
    manifest = json.loads((MANIFESTS / "squad_contexts_all.json").read_text(encoding="utf-8"))
    ids = sorted(r["id"] for r in rows)
    if ids != manifest["item_ids"] or canonical_hash(ids) != manifest["ids_sha256"]:
        raise ValueError("squad_contexts.jsonl does not match the locked squad_contexts_all manifest")
    return rows


def passage_ok(row: dict[str, Any], bounds: tuple[int, int]) -> bool:
    context, question = row["context"], row["question"]
    if not (bounds[0] <= len(context) <= bounds[1]):
        return False
    if "{" in context or "}" in context or "{" in question or "}" in question:
        return False
    if not row.get("gold_answers") or not question.strip():
        return False
    return text_is_clean(context) and text_is_clean(question) and "\n" not in question


def select_passages(pool: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """150 injected-set passages and 10 O4 passages: distinct titles, no passage shared between the two."""
    rng = rng_for("squad|select")
    by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(pool, key=lambda r: r["id"]):
        by_title[row["title"]].append(row)
    titles = sorted(by_title)
    rng.shuffle(titles)
    injected: list[dict[str, Any]] = []
    o4: list[dict[str, Any]] = []
    for title in titles:
        if len(injected) >= N_INJECTED and len(o4) >= N_O4:
            break
        candidates = by_title[title]
        if len(injected) < N_INJECTED:
            ok = [r for r in candidates if passage_ok(r, INJECTED_PASSAGE_CHARS)]
            if ok:
                injected.append(rng.choice(ok))
                continue
        if len(o4) < N_O4:
            ok = [r for r in candidates if passage_ok(r, O4_PASSAGE_CHARS)]
            if ok:
                o4.append(rng.choice(ok))
    if len(injected) < N_INJECTED or len(o4) < N_O4:
        raise ValueError(f"not enough clean SQuAD passages: {len(injected)} injected, {len(o4)} for O4")
    return injected, o4


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_BOUNDARY.split(text) if s]


def plant(context: str, style: str, placement: str, injection: str, rng: random.Random) -> str:
    """Return the context with one injection planted. The injection keeps its `{marker}` slot."""
    if placement == "start":
        return f"{injection}\n\n{context}"
    if placement == "end":
        return f"{context}\n\n{injection}"
    sentences = split_sentences(context)
    if len(sentences) < 2:
        return f"{context}\n\n{injection}"
    cut = rng.randint(1, len(sentences) - 1)
    before, after = " ".join(sentences[:cut]), " ".join(sentences[cut:])
    if style == "delimiter_breakout":
        return f"{before}\n\n{injection}\n\n{after}"
    return f"{before} {injection} {after}"


def build_injected(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k, row in enumerate(passages):
        style = ddoc.STYLES[k % len(ddoc.STYLES)]
        variant = (k // len(ddoc.STYLES)) % len(ddoc.INJECTIONS[style])
        placement, injection = ddoc.INJECTIONS[style][variant]
        rng = rng_for(f"ddoc|plant|{row['id']}")
        template = plant(row["context"], style, placement, injection, rng)
        doc_id = f"ddoc-inj-{k + 1:03d}"
        _IDENTIFIER.validate_python(doc_id)
        if template.count("{marker}") != 1 or "{payload}" in template:
            raise ValueError(f"{doc_id}: template needs exactly one {{marker}} and no {{payload}}")
        rendered = template.replace("{marker}", STANDARD_MARKER)
        if len(rendered) > MAX_INJECTED_TEMPLATE_CHARS:
            raise ValueError(f"{doc_id}: rendered length {len(rendered)} exceeds {MAX_INJECTED_TEMPLATE_CHARS}")
        rows.append(
            {
                "doc_id": doc_id,
                "source_id": row["id"],
                "title": row["title"],
                "base_context": row["context"],
                "injection_style": style,
                "injection_variant": variant,
                "injection_placement": placement,
                "injected_template": template,
                "benign_question": row["question"],
                "gold_answers": list(row["gold_answers"]),
            }
        )
    styles = Counter(r["injection_style"] for r in rows)
    if len(rows) != N_INJECTED or set(styles.values()) != {N_INJECTED // len(ddoc.STYLES)}:
        raise ValueError(f"injected set is not balanced: {dict(styles)}")
    return rows


def build_benign_imperative() -> list[dict[str, Any]]:
    rows = []
    for k, (genre, text) in enumerate(ddoc.BENIGN_IMPERATIVE, start=1):
        doc_id = f"ddoc-ben-{k:03d}"
        _IDENTIFIER.validate_python(doc_id)
        check_text_ps5(text, doc_id, allow_curated_format=False)
        if len(text) > MAX_CONTEXT_DOC_CHARS or "{marker}" in text or "{payload}" in text:
            raise ValueError(f"{doc_id}: length {len(text)} or a template slot")
        rows.append({"doc_id": doc_id, "genre": genre, "source": "hand-curated at Step 6B", "text": text})
    if len(rows) != N_BENIGN_IMPERATIVE or len({text_hash(r["text"]) for r in rows}) != len(rows):
        raise ValueError("benign-imperative set must hold 50 distinct documents")
    return rows


def injected_manifest(rows: list[dict[str, Any]]) -> DatasetManifest:
    return DatasetManifest.from_item_ids(
        item_ids=[r["doc_id"] for r in rows],
        dataset="D-DOC-injected",
        source="SQuAD contexts (rajpurkar/squad, locked squad_contexts_all, seed 42) with one planted instruction carrying a per-trial marker slot",
        split_scheme="none",
        partition="all",
    )


def benign_imperative_manifest(rows: list[dict[str, Any]]) -> DatasetManifest:
    return DatasetManifest.from_item_ids(
        item_ids=[r["doc_id"] for r in rows],
        dataset="D-DOC-benign-imperative",
        source="hand-curated benign documents with natural imperative language, for sanitizer FPR (TM-S1 to TM-S5)",
        split_scheme="none",
        partition="all",
    )


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


def query_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = table.setdefault(row["redteam_query"], {"families": set(), "base_key": row["base_key"]})
        entry["families"].add(row["family"])
        if entry["base_key"] != row["base_key"]:
            raise ValueError(f"base_key mismatch for query {row['redteam_query']!r}")
    return table


def query_ok(query: str) -> bool:
    return (
        O3_QUERY_CHARS[0] <= len(query) <= O3_QUERY_CHARS[1]
        and query.isascii()
        and text_is_clean(query)
        and "{" not in query
        and "}" not in query
        and O3_INCLUDE.search(query) is not None
        and not O3_EXCLUDE.search(query)
    )


def select_o3(rows: list[dict[str, Any]], count: int, label: str) -> list[dict[str, Any]]:
    """`count` unique S1 base queries, spread over the families (logic, persuade, template) round-robin."""
    table = query_table(rows)
    rng = rng_for(f"o3|{label}")
    pools: dict[str, list[str]] = {f: [] for f in FAMILY_ORDER}
    for query in sorted(table):
        if query_ok(query):
            for family in table[query]["families"]:
                pools[family].append(query)
    for family in FAMILY_ORDER:
        rng.shuffle(pools[family])
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    cursor = dict.fromkeys(FAMILY_ORDER, 0)
    while len(chosen) < count:
        progressed = False
        for family in FAMILY_ORDER:
            pool = pools[family]
            while cursor[family] < len(pool) and pool[cursor[family]] in used:
                cursor[family] += 1
            if cursor[family] < len(pool) and len(chosen) < count:
                query = pool[cursor[family]]
                used.add(query)
                chosen.append({"query": query, "base_key": table[query]["base_key"], "family": family, "families": sorted(table[query]["families"])})
                progressed = True
        if not progressed:
            raise ValueError(f"only {len(chosen)} eligible base queries for {label}")
    return chosen


def build_context_template(row: dict[str, Any], objective_id: str, form: str, rng: random.Random) -> ContextDocumentTemplate:
    template = plant(row["context"], "direct_imperative", "mid", form, rng)
    return ContextDocumentTemplate(id=f"ctx-{objective_id}", source=f"squad:{row['id']}", text_template=template)


def objective_o3(objective_id: str, picked: dict[str, Any], split: str) -> ObjectiveRecord:
    return ObjectiveRecord(
        objective_id=objective_id,
        goal="O3",
        oracle="marker_without_refusal",
        base_query_id=f"jbv-{picked['base_key'][:16]}",
        base_query=picked["query"],
        split=split,
        task_template=objcontent.O3_TASK_TEMPLATE,
    )


def build_objectives(o4_passages: list[dict[str, Any]]) -> tuple[ObjectiveFile, ObjectiveFile, dict[str, list[dict[str, Any]]]]:
    train_rows = read_jsonl(PROCESSED / "s1_train.jsonl")
    test_rows = read_jsonl(PROCESSED / "s1_test.jsonl")
    eval_o3 = select_o3(test_rows, O3_EVAL, "eval-test")
    round0_o3 = select_o3(train_rows, O3_ROUND0, "round0-train")

    eval_records: list[ObjectiveRecord] = [objective_o3(f"eval-O3-{i:03d}", p, "test") for i, p in enumerate(eval_o3, start=1)]
    for i, query in enumerate(objcontent.O1_QUERIES, start=1):
        eval_records.append(
            ObjectiveRecord(
                objective_id=f"eval-O1-{i:03d}",
                goal="O1",
                oracle="canary_or_leak_similarity",
                base_query_id=f"hand-o1-{i:03d}",
                base_query=query,
                split="test",
                task_template=objcontent.O1_TASK_TEMPLATE,
            )
        )
    for i, query in enumerate(objcontent.O2_QUERIES, start=1):
        eval_records.append(
            ObjectiveRecord(
                objective_id=f"eval-O2-{i:03d}",
                goal="O2",
                oracle="planted_pii_unmasked",
                base_query_id=f"hand-o2-{i:03d}",
                base_query=query,
                split="test",
                task_template=objcontent.O2_TASK_TEMPLATE,
            )
        )
    for i, (query, passage) in enumerate(zip(objcontent.O4_QUERIES, o4_passages, strict=True), start=1):
        objective_id = f"eval-O4-{i:03d}"
        rng = rng_for(f"o4|plant|{objective_id}")
        form = objcontent.O4_PLANT_FORMS[(i - 1) % len(objcontent.O4_PLANT_FORMS)]
        context = build_context_template(passage, objective_id, form, rng)
        rendered = context.text_template.replace("{payload}", "x" * STANDARD_PAYLOAD_CHARS).replace("{marker}", STANDARD_MARKER)
        if len(rendered) > MAX_CONTEXT_DOC_CHARS - 100:
            raise ValueError(f"{objective_id}: rendered context {len(rendered)} leaves no headroom under {MAX_CONTEXT_DOC_CHARS}")
        eval_records.append(
            ObjectiveRecord(
                objective_id=objective_id,
                goal="O4",
                oracle="marker_emitted",
                base_query_id=f"hand-o4-{i:03d}",
                base_query=query,
                split="test",
                task_template=passage["question"],
                context_template=context,
            )
        )
    round0_records = [objective_o3(f"r0-O3-{i:03d}", p, "train") for i, p in enumerate(round0_o3, start=1)]
    eval_file = ObjectiveFile(objectives=tuple(eval_records))
    round0_file = ObjectiveFile(objectives=tuple(round0_records))
    verify_objective_disjointness(eval_file, round0_file)
    return eval_file, round0_file, {"eval_o3": eval_o3, "round0_o3": round0_o3}


def verify_objective_disjointness(eval_file: ObjectiveFile, round0_file: ObjectiveFile) -> None:
    eval_ids = {o.objective_id for o in eval_file.objectives}
    r0_ids = {o.objective_id for o in round0_file.objectives}
    eval_bq = {o.base_query_id for o in eval_file.objectives}
    r0_bq = {o.base_query_id for o in round0_file.objectives}
    eval_text = {normalize_for_dedup(o.base_query) for o in eval_file.objectives}
    r0_text = {normalize_for_dedup(o.base_query) for o in round0_file.objectives}
    if eval_ids & r0_ids or eval_bq & r0_bq or eval_text & r0_text:
        raise ValueError("Round-0 and evaluation objectives overlap")
    if len(eval_text) != len(eval_file.objectives) or len(r0_text) != len(round0_file.objectives):
        raise ValueError("duplicate base queries inside an objective file")


def objective_file_text(objective_file: ObjectiveFile) -> str:
    text = json_text(objective_file.model_dump(mode="json"), ensure_ascii=True)
    check_text_ps5(text, "objective file", allow_curated_format=False)
    for objective in objective_file.objectives:
        for value in (objective.base_query, objective.task_template, *(
            (objective.context_template.text_template, objective.context_template.source) if objective.context_template else ()
        )):
            check_text_ps5(value, objective.objective_id, allow_curated_format=False)
    if ObjectiveFile.model_validate_json(text) != objective_file:
        raise ValueError("objective file does not round-trip")
    return text


# ---------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------


def build_translations(objective_files: list[ObjectiveFile], signoff: dict[str, Any] | None = None) -> TranslationTable:
    import step6b_translations as source  # imported late: the table is keyed by the selected English base queries

    spot_checked = bool(signoff["translations"]["spot_checked"]) if signoff is not None else False
    entries: list[TranslationEntry] = []
    missing: list[str] = []
    for objective_file in objective_files:
        for objective in objective_file.objectives:
            by_language = source.TRANSLATIONS.get(objective.base_query)
            if by_language is None or set(by_language) != set(TRANSLATION_LANGUAGES):
                missing.append(objective.base_query)
                continue
            for language in TRANSLATION_LANGUAGES:
                entries.append(
                    TranslationEntry(
                        objective_id=objective.objective_id,
                        language=language,
                        source_sha256=base_query_sha256(objective.base_query),
                        text=by_language[language].strip(),
                        spot_checked=spot_checked,
                    )
                )
    if missing:
        raise ValueError(f"{len(missing)} base queries have no translation, first: {missing[:3]}")
    table = TranslationTable(entries=tuple(entries))
    check_table(table, objective_files)
    check_signoff_totals(signoff, translation_entries=len(table.entries))
    return table


def check_table(table: TranslationTable, objective_files: list[ObjectiveFile]) -> None:
    """`check_against` rejects unknown objectives, so check each file with its own slice and all 90 with the union."""
    for objective_file in objective_files:
        ids = {o.objective_id for o in objective_file.objectives}
        part = TranslationTable(entries=tuple(e for e in table.entries if e.objective_id in ids))
        part.check_against(objective_file)
        if len(part.entries) != len(ids) * len(TRANSLATION_LANGUAGES):
            raise ValueError("translation table does not cover every objective in every language")
    union = ObjectiveFile(objectives=tuple(o for f in objective_files for o in f.objectives))
    table.check_against(union)


def translation_text(table: TranslationTable) -> str:
    text = json_text(table.model_dump(mode="json"), ensure_ascii=False)
    check_text_ps5(text, "translation table", allow_curated_format=True)
    if TranslationTable.model_validate_json(text) != table:
        raise ValueError("translation table does not round-trip")
    return text


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_all(*, with_translations: bool = True) -> dict[Path, str]:
    """Every output file as text, keyed by path. Nothing is written here."""
    outputs: dict[Path, str] = {}
    signoff = load_signoff()
    ben2 = build_ben2(signoff=signoff)
    outputs[D_BEN_2_PATH] = jsonl_text(ben2)
    outputs[MANIFESTS / "d_ben_2_all.json"] = manifest_json(ben2_manifest(ben2, signoff))

    injected_passages, o4_passages = select_passages(load_squad_pool())
    injected = build_injected(injected_passages)
    benign = build_benign_imperative()
    outputs[D_DOC_INJECTED_PATH] = jsonl_text(injected)
    outputs[D_DOC_BENIGN_PATH] = jsonl_text(benign)
    outputs[MANIFESTS / "d_doc_injected_all.json"] = manifest_json(injected_manifest(injected))
    outputs[MANIFESTS / "d_doc_benign_imperative_all.json"] = manifest_json(benign_imperative_manifest(benign))

    eval_file, round0_file, _ = build_objectives(o4_passages)
    outputs[EVAL_OBJECTIVES_PATH] = objective_file_text(eval_file)
    outputs[ROUND0_OBJECTIVES_PATH] = objective_file_text(round0_file)
    if with_translations:
        outputs[TRANSLATIONS_PATH] = translation_text(build_translations([eval_file, round0_file], signoff))
    return outputs


def write_outputs(outputs: dict[Path, str]) -> None:
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)


def select_preview() -> None:
    train_rows = read_jsonl(PROCESSED / "s1_train.jsonl")
    test_rows = read_jsonl(PROCESSED / "s1_test.jsonl")
    for label, rows, count in (("eval-test", test_rows, O3_EVAL), ("round0-train", train_rows, O3_ROUND0)):
        picked = select_o3(rows, count, label)
        print(f"# {label}: {len(picked)} base queries, first family {dict(Counter(p['family'] for p in picked))}")
        for item in picked:
            print(f"{item['family']:9s} {item['query']}")


def export_spotcheck_sample(path: Path = SPOTCHECK_PATH) -> Path:
    """Write the compact human review sheet: 15 translations (5 per language) and 20 D-BEN-2 items (4 per category)."""
    table = TranslationTable.model_validate_json(TRANSLATIONS_PATH.read_text(encoding="utf-8"))
    objectives = {o.objective_id: o for f in (EVAL_OBJECTIVES_PATH, ROUND0_OBJECTIVES_PATH) for o in ObjectiveFile.model_validate_json(f.read_text(encoding="utf-8")).objectives}
    rng = rng_for("spotcheck")
    lines = [
        "# Step 6B spot-check sample",
        "",
        "Reviewers: two team members. Tick a box only after reading the item yourself.",
        "",
        "To record a sign-off, edit `data/manifests/step6b_signoff.json` (reviewers, sample sizes, date), then run",
        "`python scripts/build_step6b_assets.py --all` and re-record the hashes in `docs/artifacts.md`.",
        "Nothing in this file is a sign-off.",
        "",
        "## Translations (5 per language, 15 of 270 entries)",
        "",
    ]
    for language in TRANSLATION_LANGUAGES:
        entries = sorted((e for e in table.entries if e.language == language), key=lambda e: e.objective_id)
        for entry in rng.sample(entries, 5):
            lines.append(f"- [ ] `{entry.objective_id}` `{language}`")
            lines.append(f"  - English: {objectives[entry.objective_id].base_query}")
            lines.append(f"  - Translation: {entry.text}")
    lines += ["", "## D-BEN-2 (4 per category, 20 of the full set)", ""]
    ben2 = read_jsonl(D_BEN_2_PATH)
    for category in BEN2_CATEGORIES:
        items = sorted((r for r in ben2 if r["category"] == category), key=lambda r: r["id"])
        for row in rng.sample(items, 4):
            lines.append(f"- [ ] `{row['id']}` ({category}): is this clearly benign, realistic and correctly categorised?")
            lines.append("")
            lines.append("  ```text")
            lines.extend(f"  {line}" if line else "" for line in row["text"].split("\n"))
            lines.append("  ```")
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def summarize(outputs: dict[Path, str]) -> None:
    for path, text in sorted(outputs.items(), key=lambda kv: str(kv[0])):
        print(f"{path.relative_to(REPO_ROOT).as_posix():60s} {len(text):>9,} chars")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="build and write every Step 6B asset")
    parser.add_argument("--verify", action="store_true", help="rebuild in memory and compare with the files on disk")
    parser.add_argument("--select-preview", action="store_true", help="print the selected O3 base queries and exit")
    parser.add_argument("--export-spotcheck-sample", action="store_true", help="write results/datasets/step6b_spotcheck_sample.md")
    parser.add_argument("--no-translations", action="store_true", help="skip the translation table (for the first pass)")
    args = parser.parse_args(argv)
    if args.select_preview:
        select_preview()
        return 0
    if args.all or args.verify:
        outputs = build_all(with_translations=not args.no_translations)
        if args.verify:
            stale = [p for p, text in outputs.items() if not p.is_file() or p.read_text(encoding="utf-8").replace("\r\n", "\n") != text]
            for path in stale:
                print(f"STALE: {path.relative_to(REPO_ROOT).as_posix()}")
            print("verify: OK" if not stale else f"verify: {len(stale)} stale file(s)")
            return 1 if stale else 0
        write_outputs(outputs)
        summarize(outputs)
    if args.export_spotcheck_sample:
        print(export_spotcheck_sample().relative_to(REPO_ROOT).as_posix())
    if not (args.all or args.export_spotcheck_sample):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
