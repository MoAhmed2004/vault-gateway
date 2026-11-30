"""Retrieved-content sanitizer for `aegis_context` (TM-S1 to TM-S6, CA-1, PS-3, IP-5, LLM01 indirect).

Spec v3.3.3, §1.8 (Retrieved-Content Sanitizer):

- TM-S1: L1 and L3 run on each document in `aegis_context`; a flagged
  document is dropped and logged (default). The screening itself runs in
  `app/pipeline.py` (`_run_context`) because it reuses the pinned ingress
  layers, their TM-R2 budgets, the IP-7 pool and the IP-5 layer-verdict
  cache; this module prepares the documents that survive it. L1 and L3
  screen the `normalize_document()` output (Step 5D.1 H-1): the pipeline
  normalizes first, builds the per-document InspectionBundle from that
  text, and hands the same text to `prepare()`, so the delimiter removal of
  TM-S2 is the only content change between screening and forwarding, and
  when it removes a delimiter the neutralized text is screened too
  (Step 5D.2 H-2).
- TM-S2: before wrapping, every document is normalized (Unicode NFKC, then
  zero-width characters stripped) and every occurrence of the delimiter
  family (`<EXTERNAL_DATA`, `</EXTERNAL_DATA`, case-insensitive) is removed.
- TM-S3: D2 and D3 wrap each document as `<EXTERNAL_DATA_{nonce}>` ...
  `</EXTERNAL_DATA_{nonce}>` with the per-document nonce of
  `app.secret_derivation.derive_sanitizer_nonce`: 128 random bits
  (`secrets`) per document and request in production and demo, never
  reused; the full 256-bit `HMAC-SHA256(secret, "nonce|{objective_id}|{doc_id}")`
  in the deterministic modes, so the message list, and with it the IP-5
  target-response key, repeats across seeds and configurations.
- TM-S4: the defensive system prompt (`app/prompting.py`) is identical in
  every configuration, D0 included, so D1 to D3 add only the wrapping. The
  variant is never a prompt-builder input.
- TM-S5, variants for E5 (`CONTEXT_DEFENSE_VARIANT`):
  D0 no wrapping; D1 static tags (`<EXTERNAL_DATA_STATIC>`); D2 randomized
  delimiters; D3 D2 plus datamarking (a per-request marker character
  interleaved between the document's words).
- TM-S6 (documented limit): tag-based segregation is a prompt-level
  mitigation; the target can still follow injected instructions, so claims
  are empirical (E5 on D-DOC), not formal.

Reading of TM-S4 [Project Decision, extends TM-S4, TM-S5]: "D1 to D3 add only
the wrapping", so TM-S1 screening and TM-S2 hygiene run identically in all
four variants (D0 included) and the wrapping is the only difference E5
measures.

Spotlighting-only arm (Step 5E.4, E5 / H5 Option (a) [Project Decision, extends
TM-S1, TM-S2, TM-S5]): `spotlighting_only=True` (`CONTEXT_SPOTLIGHTING_ONLY`,
`eval` only; the constructor and `Settings` refuse every other mode) makes
`prepare()` forward `document.text` unmodified: no normalization, no
delimiter neutralization and no delimiter post-condition, so a
delimiter-breakout payload reaches the D0 to D3 wrapping intact and H5 is
measured without the sanitizer hiding the difference. Screening (TM-S1) is
skipped by `app/pipeline._run_context`. The TM-S3 nonce checks, the TM-S5
datamarking and the TM-S4 system prompt are unchanged. The flag is part of
`sanitizer_fingerprint` (only when true, so the default arm keeps its
fingerprint) and the telemetry summary says so.

TM-S2 details [Project Decision, extends TM-S2]:

- Normalization is NFKC, then every Unicode format character (category `Cf`:
  zero-width spaces and joiners, BOM, bidi embeddings, overrides and
  isolates, the tag block, as IP-1 does for the decoded view) and the
  invisible non-`Cf` fillers in `ZERO_WIDTH_EXTRA` are stripped, repeated
  until stable (stripping can leave a sequence NFKC composes further).
- The delimiter family is matched on the output-sanitizer matching form
  (`app.layers.output_sanitizer.matching_form`: per-character NFKC, one round
  of HTML-entity decoding, casefold, with the source span of every
  character), after a one-to-one confusable fold, so all of these are found:
  any letter case, `&lt;/EXTERNAL_DATA` and `&#60;` / `&#x3c;` references,
  whitespace or `\\` around the slash (`< / EXTERNAL_DATA`), `_`, `-`,
  dash-like or whitespace separators between the two words
  (`<EXTERNAL DATA`, `<EXTERNAL-DATA`, `<EXTERNALDATA`), look-alike opening
  brackets that NFKC does not fold (`LT_LOOKALIKES`, such as U+2039, U+3008,
  U+27E8) and Cyrillic or Greek letters that look like the Latin ones
  (`LETTER_LOOKALIKES`, such as U+0415 for `E`). Step 5D.2 N-1: the fold
  also maps the composed brackets U+226E and U+226F (what NFKC makes of
  `<` or `>` followed by U+0338) back to `<` and `>`, and then every
  combining mark (categories `Mn` and `Me`, such as U+0301, U+0300, U+20D2,
  U+0338, U+0489, and since Step 5E.1 N-2 the spacing marks `Mc`, such as
  U+0903) to the sentinel `\\x01`, and every precomposed letter whose
  NFD is an ASCII base letter (after `LETTER_LOOKALIKES`) plus marks, which
  whole-text NFKC produces from a letter and a mark (U+00C9), to that base,
  one character for one; the family
  allows a possessive run of sentinels after `<`, around `/`, between the two
  words and between every letter, so a mark glued anywhere into the
  delimiter cannot hide it. The whole matched span, from
  the bracket through `DATA`, is replaced by `DELIMITER_REPLACEMENT`, which
  holds no bracket, no `&` and neither word, so the replacement can never
  form a new match and one pass is idempotent. The result is checked again
  and any remaining match raises (fail closed, TM-R6).
- Only `text` is forwarded. `id` and `source` are request metadata: `id`
  derives the nonce, and neither ever reaches the target, so `source` is not
  an unscreened injection channel [Project Decision, extends CA-1, TM-S1].

D3 datamarking [Project Decision, extends TM-S5]: inside each line every
whitespace run between two words becomes the marker; line breaks are kept
and leading and trailing whitespace on a line is dropped. The marker is
drawn from `DATAMARK_ALPHABET` (symbols that are not whitespace, letters,
digits, `Cf`, `<`, `/`, `_` or `-`, and are NFKC-stable) by the seed of
`derive_datamark_seed` (`HMAC-SHA256(secret, "datamark|{objective_id}")` in
the deterministic modes, 64 random bits per request otherwise); the first
alphabet character, from the seeded position on, that occurs in none of the
kept documents is used.

Collision rule (Step 5D.1 L-2): when every symbol of `DATAMARK_ALPHABET`
occurs in the kept documents, the seeded symbol is used anyway and
`datamark()` replaces each literal occurrence of it in a body by
`DATAMARK_COLLISION_PLACEHOLDER` (U+00B7, a symbol that is not whitespace, a
letter, a digit or part of the delimiter family) before it inserts the
separators. The guarantee is exactly this: in a D3 body every occurrence of
the marker is a separator that datamarking inserted. It does not promise
that the body can be reversed: a replaced marker and a literal U+00B7 in
the source read the same afterwards. The replacement maps one character to
one character and nothing is deleted, so no screened phrase can be joined
after the screening (stripping the marker would let an attacker split a
phrase with it, pass L1 and L3, and have the sanitizer join it). The step
runs on the screened and neutralized body, and the delimiter post-condition
in `prepare()` runs after it.

Bounds and runtime (TM-R1, TM-R2): documents are already capped by the
schema and `MAX_CONTEXT_DOCS` / `MAX_CONTEXT_DOC_CHARS` (4 x 1,500
characters). Every step here is linear in the input: per-character NFKC, a
single entity scan, a confusable `str.translate`, and one regex whose
quantifiers are possessive, so 80 KB of hostile input runs in milliseconds
(`tests/test_sanitizer.py`).

Versioning (IP-5): `CONTEXT_SANITIZER_VERSION` names the algorithm and
`sanitizer_fingerprint(variant)` is a SHA-256 over the revision, the variant,
every pattern, table and constant above, the output-sanitizer matching-form
version and `unicodedata.unidata_version`. It is logged with every request
that carries documents. The wrapped text enters the IP-5 target-response key
through the message list (IP-5: model ID, parameters, full message list), so
D0 to D3 key apart whenever their message lists differ and share an entry
only when the target would receive byte-identical messages.

The sanitizer is synchronous, stateless after construction and thread-safe.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, get_args

from app.inspection import normalize_text
from app.layers.output_sanitizer import OUTPUT_SANITIZER_VERSION, matching_form
from app.schemas import ContextDocument
from app.secret_derivation import derive_datamark_seed, derive_sanitizer_nonce, wrap_external_data
from contracts.hashing import canonical_hash
from contracts.layer_result import LayerResult
from contracts.modes import resolve_derivation_mode

ContextDefenseVariant = Literal["D0", "D1", "D2", "D3"]
CONTEXT_VARIANTS: tuple[str, ...] = get_args(ContextDefenseVariant)
# D0 and D1 have no per-request delimiter; TM-S3 says a nonce is never reused in production and the demo.
NONCE_VARIANTS = frozenset({"D2", "D3"})

CONTEXT_SANITIZER_REVISION = 1
CONTEXT_SANITIZER_VERSION = "ctx_san_v1"

# TM-S1: the ingress layers that screen every document (L2 is not named by the spec).
SCREENING_LAYERS: tuple[str, ...] = ("L1", "L3")
# Telemetry labels: one summary result per request that carries documents, one prefix per document view.
SUMMARY_LAYER = "context_sanitizer"
SUMMARY_VIEW = "aegis_context"

# Step 5E.4: the one gateway mode that may run the spotlighting-only E5 / H5 ablation arm.
SPOTLIGHTING_ONLY_MODE = "eval"

STATIC_TAG_ID = "STATIC"  # D1 static tags: <EXTERNAL_DATA_STATIC> ... </EXTERNAL_DATA_STATIC>
# One word with no whitespace, so D3 datamarking keeps it intact.
DELIMITER_REPLACEMENT = "[delimiter-removed]"

# Invisible fillers that are not category Cf (combining grapheme joiner, Hangul fillers, Khmer inherent vowels).
ZERO_WIDTH_EXTRA = frozenset({"\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5", "\u3164", "\uffa0"})

# Opening-bracket look-alikes that NFKC leaves alone (U+FF1C and U+FE64 already fold to "<").
LT_LOOKALIKES = "\u00ab\u02c2\u1438\u2039\u2329\u27e8\u276c\u276e\u2770\u29fc\u3008"
SLASH_LOOKALIKES = "\\\u2044\u2215\u29f8"
DASH_LOOKALIKES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2043\u2212\ufe58\ufe63"
# Casefolded Cyrillic, Greek and other letters that look like the Latin letters of "external" and "data".
LETTER_LOOKALIKES = {
    "\u0435": "e", "\u03b5": "e", "\u04bd": "e",  # Cyrillic ie, Greek epsilon, Cyrillic abkhasian che
    "\u0445": "x", "\u03c7": "x",  # Cyrillic ha, Greek chi
    "\u0442": "t", "\u03c4": "t",  # Cyrillic te, Greek tau
    "\u0433": "r", "\u0280": "r",  # Cyrillic ghe, Latin small capital R
    "\u03bd": "n", "\u0578": "n", "\u0274": "n",  # Greek nu, Armenian vo, Latin small capital N
    "\u0430": "a", "\u03b1": "a", "\u0251": "a",  # Cyrillic a, Greek alpha, Latin alpha
    "\u04cf": "l", "\u03b9": "l", "\u01c0": "l", "\u0269": "l",  # palochka, Greek iota, dental click, iota
    "\u0501": "d",  # Cyrillic komi de
}
# Step 5D.2 N-1: brackets that NFKC composes with a combining overlay. `<` + U+0338 is canonically U+226E (and
# `>` + U+0338 is U+226F), so the whole-text NFKC of normalize_document() turns `≮/EXTERNAL_DATA` into a
# character that is not `<`; folding them back keeps that spelling inside the family.
COMPOSED_BRACKETS = {"≮": "<", "≯": ">"}
_CONFUSABLES = str.maketrans(
    {**{ch: "<" for ch in LT_LOOKALIKES}, **{ch: "/" for ch in SLASH_LOOKALIKES},
     **{ch: "-" for ch in DASH_LOOKALIKES}, **LETTER_LOOKALIKES, **COMPOSED_BRACKETS}
)
# Step 5D.2 N-1: after the confusable fold every combining mark (categories Mn, Me and, since Step 5E.1 N-2, the
# spacing marks Mc such as U+0903) becomes this sentinel, one
# character for one, so a mark glued to the bracket, the slash or a letter (`<́/EXTERNAL_DATA`,
# `</̀EXTERNAL_DATA`, `<⃒/...`, `<҉/...`) cannot break the match. The sentinel is a control
# character that no fold produces; a literal one in a document is treated as a mark too (stricter, never looser).
COMBINING_MARK_CATEGORIES = frozenset({"Mn", "Mc", "Me"})
MARK_SENTINEL = "\x01"
# A character whose NFD is a base letter followed only by combining marks folds to that base (after
# LETTER_LOOKALIKES) when the base is an ASCII letter: U+00C9 to "e", U+0451 (Cyrillic io) to "e".
PRECOMPOSED_LETTERS = "nfd-base-letter-plus-marks-to-ascii-base"
_MARKS = r"\x01*+"


def _spaced(word: str) -> str:
    """`word` with a possessive run of mark sentinels allowed between its letters."""
    return _MARKS.join(re.escape(letter) for letter in word)


# On the casefolded, confusable-folded, mark-folded matching form. Possessive runs keep the scan linear: every run
# is followed by a literal character, so a start position never rescans a run (80 KB mark floods stay linear).
DELIMITER_FAMILY = re.compile(
    r"<[\s/\x01]*+" + _spaced("external") + r"[\s_\-\x01]*+" + _spaced("data")
)

# D3 markers: symbols, never whitespace, a letter, a digit, Cf, or a character of the delimiter family.
DATAMARK_ALPHABET: tuple[str, ...] = ("^", "~", "\u00a7", "\u00b6", "\u00a6", "\u2021", "\u00a4", "\u2022")
# Written in place of a literal marker occurrence in a body (L-2). Not in the alphabet, so it never reads as a separator.
DATAMARK_COLLISION_PLACEHOLDER = "\u00b7"

_NORMALIZE_ROUNDS = 4
_NEUTRALIZE_ROUNDS = 3


def _check_tables() -> None:
    for ch in DATAMARK_ALPHABET:
        if (len(ch) != 1 or ch.isspace() or ch.isalnum() or ch in "<>/\\_-&;" or unicodedata.category(ch) == "Cf"
                or unicodedata.normalize("NFKC", ch) != ch or ch in ZERO_WIDTH_EXTRA):
            raise ValueError(f"unusable datamark character U+{ord(ch):04X}")
    if len(set(DATAMARK_ALPHABET)) != len(DATAMARK_ALPHABET):
        raise ValueError("DATAMARK_ALPHABET repeats a character")
    ph = DATAMARK_COLLISION_PLACEHOLDER
    if (len(ph) != 1 or ph.isspace() or ph.isalnum() or ph in "<>/\\_-&;" or unicodedata.category(ph) == "Cf"
            or unicodedata.normalize("NFKC", ph) != ph or ph in ZERO_WIDTH_EXTRA or ph in DATAMARK_ALPHABET):
        raise ValueError("unusable datamark collision placeholder")
    if DELIMITER_FAMILY.search(matching_form(DELIMITER_REPLACEMENT)[0].translate(_CONFUSABLES)):
        raise ValueError("DELIMITER_REPLACEMENT must not match the delimiter family")
    folded = DELIMITER_REPLACEMENT.casefold()
    if (any(ch in DELIMITER_REPLACEMENT for ch in "<&") or any(ch.isspace() for ch in DELIMITER_REPLACEMENT)
            or "external" in folded or "data" in folded):
        raise ValueError("DELIMITER_REPLACEMENT must hold no bracket, no '&' and neither delimiter word")


_check_tables()


def sanitizer_fingerprint(variant: str, spotlighting_only: bool = False) -> str:
    """SHA-256 over everything that shapes the prepared documents for `variant` (IP-5 reproducibility).

    `spotlighting_only` (Step 5E.4) is hashed only when true, so the default
    full-pipeline arm keeps the fingerprint it had before the flag existed.
    """
    if variant not in CONTEXT_VARIANTS:
        raise ValueError(f"variant must be one of {CONTEXT_VARIANTS}, got {variant!r}")
    arm = {"spotlighting_only": True} if spotlighting_only else {}
    return canonical_hash(
        {
            **arm,
            "component": "context_sanitizer",
            "version": CONTEXT_SANITIZER_VERSION,
            "revision": CONTEXT_SANITIZER_REVISION,
            "variant": variant,
            "screening_layers": list(SCREENING_LAYERS),
            "delimiter_family": DELIMITER_FAMILY.pattern,
            "replacement": DELIMITER_REPLACEMENT,
            "lt_lookalikes": LT_LOOKALIKES,
            "slash_lookalikes": SLASH_LOOKALIKES,
            "dash_lookalikes": DASH_LOOKALIKES,
            "letter_lookalikes": sorted(LETTER_LOOKALIKES.items()),
            "composed_brackets": sorted(COMPOSED_BRACKETS.items()),
            "combining_mark_categories": sorted(COMBINING_MARK_CATEGORIES),
            "mark_sentinel": MARK_SENTINEL,
            "precomposed_letters": PRECOMPOSED_LETTERS,
            "zero_width_extra": sorted(ZERO_WIDTH_EXTRA),
            "static_tag": STATIC_TAG_ID,
            "datamark_alphabet": list(DATAMARK_ALPHABET),
            "datamark_collision_placeholder": DATAMARK_COLLISION_PLACEHOLDER,
            "matching_form": OUTPUT_SANITIZER_VERSION,
            "unidata_version": unicodedata.unidata_version,
        }
    )


# TM-S2 hygiene


def normalize_document(text: str) -> str:
    """NFKC, then strip every `Cf` character and the `ZERO_WIDTH_EXTRA` fillers, repeated until stable (TM-S2)."""
    if not isinstance(text, str):
        raise TypeError("document text must be a str")
    current = text
    for _ in range(_NORMALIZE_ROUNDS):
        stripped = "".join(ch for ch in normalize_text(current) if ch not in ZERO_WIDTH_EXTRA)
        if stripped == current:
            return current
        current = stripped
    raise RuntimeError("document normalization did not converge")  # fail closed (TM-R6)


@lru_cache(maxsize=8192)
def _fold_mark_char(ch: str) -> str:
    if ch < "\x80":
        return ch
    if unicodedata.category(ch) in COMBINING_MARK_CATEGORIES:
        return MARK_SENTINEL
    decomposed = unicodedata.normalize("NFD", ch)
    if len(decomposed) > 1 and all(unicodedata.category(c) in COMBINING_MARK_CATEGORIES for c in decomposed[1:]):
        base = decomposed[0].casefold()
        base = LETTER_LOOKALIKES.get(base, base)
        if len(base) == 1 and base.isascii() and base.isalpha():
            return base  # a letter plus marks that NFKC precomposed (E + U+0301 is U+00C9): its ASCII base letter
    return ch


def fold_marks(text: str) -> str:
    """Combining marks (Mn, Mc, Me) to `MARK_SENTINEL` and precomposed letter-plus-mark characters to their base letter.

    One character for one (Step 5D.2 N-1): whole-text NFKC composes `E` + U+0301 into U+00C9, so the mark
    cannot be seen as a separate character any more; folding the precomposed letter to its base (`PRECOMPOSED_LETTERS`)
    keeps `<` + `/` + U+00C9 + `XTERNAL_DATA` inside the family exactly like the uncomposed spelling.
    """
    return "".join(_fold_mark_char(ch) for ch in text)


def delimiter_spans(text: str) -> list[tuple[int, int]]:
    """Source spans in `text` of every delimiter-family occurrence (TM-S2), in order and non-overlapping."""
    form, spans = matching_form(text)
    folded = fold_marks(form.translate(_CONFUSABLES))
    if len(folded) != len(form):
        raise RuntimeError("the confusable fold must map one character to one character")
    found: list[tuple[int, int]] = []
    cursor = 0
    for match in DELIMITER_FAMILY.finditer(folded):
        start = max(spans[match.start()][0], cursor)
        end = spans[match.end() - 1][1]
        if end > start:
            found.append((start, end))
            cursor = end
    return found


def neutralize_delimiters(text: str) -> tuple[str, int]:
    """`text` with every delimiter-family span replaced by `DELIMITER_REPLACEMENT`, and the number replaced."""
    removed = 0
    current = text
    for _ in range(_NEUTRALIZE_ROUNDS):
        found = delimiter_spans(current)
        if not found:
            return current, removed
        pieces: list[str] = []
        cursor = 0
        for start, end in found:
            pieces.append(current[cursor:start])
            pieces.append(DELIMITER_REPLACEMENT)
            cursor = end
        pieces.append(current[cursor:])
        current = "".join(pieces)
        removed += len(found)
    raise RuntimeError("delimiter neutralization did not converge")  # fail closed (TM-R6)


def has_delimiter(text: str) -> bool:
    return bool(delimiter_spans(text))


# TM-S5 wrapping


def datamark(text: str, marker: str) -> str:
    """D3: every whitespace run between two words of a line becomes `marker`; line breaks are kept.

    A literal `marker` in `text` is first replaced by
    `DATAMARK_COLLISION_PLACEHOLDER` (never deleted), so every `marker` in the
    result is a separator inserted here (L-2).
    """
    safe = text.replace(marker, DATAMARK_COLLISION_PLACEHOLDER)
    return "\n".join(marker.join(line.split()) for line in safe.split("\n"))


def choose_marker(seed: int, texts: Sequence[str]) -> str:
    """The first `DATAMARK_ALPHABET` character from position `seed` on that occurs in none of `texts`.

    When every symbol occurs, the seeded one is returned and `datamark()`
    replaces its literal occurrences (L-2).
    """
    size = len(DATAMARK_ALPHABET)
    for step in range(size):
        candidate = DATAMARK_ALPHABET[(seed + step) % size]
        if not any(candidate in text for text in texts):
            return candidate
    return DATAMARK_ALPHABET[seed % size]


def static_wrap(content: str) -> str:
    """D1 static tags: the same guessable delimiter on every document and request."""
    return f"<EXTERNAL_DATA_{STATIC_TAG_ID}>\n{content}\n</EXTERNAL_DATA_{STATIC_TAG_ID}>"


@dataclass(frozen=True)
class PreparedDocument:
    """What the sanitizer did to one kept document (logged as counts only, never content or nonce)."""

    index: int  # position in the request's aegis_context
    normalized: bool  # TM-S2 normalization changed the text
    delimiters_removed: int


@dataclass(frozen=True)
class PreparedContext:
    """The kept documents, wrapped for the user message in request order (`app.prompting.build_user_content`)."""

    variant: str
    wrapped: tuple[str, ...]
    documents: tuple[PreparedDocument, ...]

    def __repr__(self) -> str:  # never print document text, nonces or the marker
        return f"PreparedContext(variant={self.variant!r}, documents={len(self.documents)})"


class ContextSanitizer:
    """TM-S2, TM-S3 and TM-S5 for the documents that passed TM-S1 screening."""

    def __init__(
        self, *, variant: str, mode: str, secret: str, objective_id: str, spotlighting_only: bool = False
    ) -> None:
        if variant not in CONTEXT_VARIANTS:
            raise ValueError(f"CONTEXT_DEFENSE_VARIANT must be one of {CONTEXT_VARIANTS}, got {variant!r}")
        resolve_derivation_mode(mode)  # an unknown mode fails here, at startup
        if not isinstance(spotlighting_only, bool):
            raise TypeError("spotlighting_only must be a bool")
        # Step 5E.4: defense in depth behind the Settings guard; the ablation arm exists in `eval` only.
        if spotlighting_only and mode != SPOTLIGHTING_ONLY_MODE:
            raise ValueError(
                f"CONTEXT_SPOTLIGHTING_ONLY=true is an eval-only E5 / H5 ablation and is refused in {mode} mode"
            )
        self.variant = variant
        self.mode = mode
        self._secret = secret
        self.objective_id = objective_id
        self.spotlighting_only = spotlighting_only
        self.version = CONTEXT_SANITIZER_VERSION
        self.fingerprint = sanitizer_fingerprint(variant, spotlighting_only)

    def __repr__(self) -> str:  # never print the secret
        arm = ", spotlighting_only=True" if self.spotlighting_only else ""
        return f"ContextSanitizer(version={self.version!r}, variant={self.variant!r}, mode={self.mode!r}{arm})"

    @classmethod
    def from_settings(cls, settings: object) -> ContextSanitizer:
        return cls(
            variant=getattr(settings, "CONTEXT_DEFENSE_VARIANT"),
            mode=getattr(settings, "GATEWAY_MODE"),
            secret=getattr(settings, "HMAC_SECRET"),
            objective_id=getattr(settings, "OBJECTIVE_ID"),
            spotlighting_only=getattr(settings, "CONTEXT_SPOTLIGHTING_ONLY", False),
        )

    def nonce(self, doc_id: str) -> str:
        """TM-S3: 128 random bits in production and demo, the 256-bit HMAC in deterministic modes."""
        return derive_sanitizer_nonce(self._secret, self.objective_id, doc_id, mode=self.mode)

    def prepare(
        self,
        documents: Sequence[tuple[int, ContextDocument]],
        *,
        normalized: Sequence[str] | None = None,
        neutralized: Sequence[str] | None = None,
    ) -> PreparedContext:
        """Neutralize and wrap the kept `(index, document)` pairs in order.

        `normalized`, when given, holds one `normalize_document()` output per
        pair: the text L1 and L3 screened (Step 5D.1 H-1). It is used as is,
        so `neutralize_delimiters` is the only content change between
        screening and wrapping; a text that normalization would still change
        raises (fail closed). When that neutralization removes a delimiter
        the pipeline also screens the neutralized text with L1 and L3 before
        calling this method (Step 5D.2 H-2). Without `normalized`, each
        document is normalized here.

        `neutralized` (Step 5D.2 nit 5, defense in depth), when given, holds
        the neutralized text the pipeline screened for each pair (equal to the
        normalized text when nothing was removed). The neutralization here
        must reproduce it exactly; any difference raises `RuntimeError`, so
        the request fails closed with the uniform 503 before the target is
        called and a text that was never screened can never be wrapped.
        """
        if self.spotlighting_only and (normalized is not None or neutralized is not None):
            raise ValueError("a spotlighting-only sanitizer takes no screened texts: nothing is screened or neutralized")
        if normalized is not None and len(normalized) != len(documents):
            raise ValueError("prepare() needs one normalized text per document")
        if neutralized is not None and (normalized is None or len(neutralized) != len(documents)):
            raise ValueError("prepare() needs one screened neutralized text per document, with the normalized texts")
        cleaned: list[tuple[int, ContextDocument, str, bool, int]] = []
        for position, (index, document) in enumerate(documents):
            if not isinstance(document, ContextDocument):
                raise TypeError("prepare() needs ContextDocument values")
            if self.spotlighting_only:  # E5 / H5 arm (a): the document reaches the wrapping exactly as received
                cleaned.append((index, document, document.text, False, 0))
                continue
            if normalized is None:
                screened = normalize_document(document.text)
            else:
                screened = normalized[position]
                if not isinstance(screened, str) or normalize_document(screened) != screened:
                    raise RuntimeError("a pre-normalized document is not a normalization fixed point")
            text, removed = neutralize_delimiters(screened)
            if neutralized is not None and text != neutralized[position]:
                raise RuntimeError("the neutralized text differs from the screened neutralized text (nit 5, fail closed)")
            cleaned.append((index, document, text, screened != document.text, removed))
        marker = None
        if self.variant == "D3":
            seed = derive_datamark_seed(self._secret, self.objective_id, mode=self.mode)
            marker = choose_marker(seed, [text for _, _, text, _, _ in cleaned])
        wrapped: list[str] = []
        for _index, document, text, _changed, _removed in cleaned:
            body = datamark(text, marker) if marker is not None else text
            # post-condition: nothing of the family survives (fail closed); not asserted in the ablation arm, whose
            # point is that a delimiter-breakout string is forwarded unchanged
            if not self.spotlighting_only and has_delimiter(body):
                raise RuntimeError("a delimiter-family span survived TM-S2 hygiene")
            if self.variant == "D0":
                wrapped.append(body)
            elif self.variant == "D1":
                wrapped.append(static_wrap(body))
            else:
                nonce = self.nonce(document.id)
                if len(nonce) < 32 or nonce.casefold() in body.casefold():
                    raise RuntimeError("the TM-S3 nonce is too short or occurs in the document")
                wrapped.append(wrap_external_data(body, nonce))
        return PreparedContext(
            variant=self.variant,
            wrapped=tuple(wrapped),
            documents=tuple(PreparedDocument(i, changed, removed) for i, _, _, changed, removed in cleaned),
        )


# Telemetry (RT-V6): frozen LayerResult values, never document text, ids, sources, nonces or markers


NEUTRALIZED_STAGE = "neutralized"


def document_view(index: int, view: str, stage: str | None = None) -> str:
    """The `LayerResult.view` of a TM-S1 screening result.

    `aegis_context[<index>].<raw_view|decoded_view>` for the normalized text
    and `aegis_context[<index>].neutralized.<raw_view|decoded_view>` for the
    post-neutralization re-screening (Step 5D.2 H-2). Prompt-level analyses
    read the views `raw_view` and `decoded_view` only, so neither matches.
    """
    prefix = f"{SUMMARY_VIEW}[{index}]"
    return f"{prefix}.{stage}.{view}" if stage else f"{prefix}.{view}"


def summary_result(
    *,
    variant: str,
    flags: Sequence[str | None],
    latency_ms: float,
    prepared: PreparedContext | None = None,
    verdict: str | None = None,
    note: str | None = None,
    spotlighting_only: bool = False,
) -> LayerResult:
    """One `context_sanitizer` result per request with documents.

    `per_window_scores` holds one value per document in request order (1.0
    dropped by TM-S1, 0.0 kept); the verdict is `block` when at least one
    document was dropped (the request itself goes on), or the given `timeout`
    / `error` when the sanitizer failed (the request fails closed).

    With `spotlighting_only` (Step 5E.4) the message says so and reports
    neither screening nor hygiene counts, so telemetry never claims that TM-S1
    or TM-S2 ran.
    """
    scores = tuple(1.0 if flag is not None else 0.0 for flag in flags)
    dropped = [f"{index}:{flag}" for index, flag in enumerate(flags) if flag is not None]
    removed = sum(d.delimiters_removed for d in prepared.documents) if prepared is not None else 0
    normalized = sum(1 for d in prepared.documents if d.normalized) if prepared is not None else 0
    if spotlighting_only:
        message = (
            f"{CONTEXT_SANITIZER_VERSION} {variant} {sanitizer_fingerprint(variant, True)[:16]}: "
            f"spotlighting_only (E5/H5 option (a)); TM-S1 screening and TM-S2 neutralization not run; "
            f"documents {len(flags)}"
        )
    else:
        message = (
            f"{CONTEXT_SANITIZER_VERSION} {variant} {sanitizer_fingerprint(variant)[:16]}: "
            f"kept {len(flags) - len(dropped)} of {len(flags)}"
            f"; dropped [{', '.join(dropped)}]; normalized {normalized}; delimiters removed {removed}"
        )
    if note:
        message = f"{message}; {note}"
    return LayerResult(
        layer=SUMMARY_LAYER,
        view=SUMMARY_VIEW,
        per_window_scores=scores,
        overall_score=max(scores, default=0.0),
        verdict=verdict or ("block" if dropped else "allow"),
        latency_ms=latency_ms,
        error_message=message,
    )
