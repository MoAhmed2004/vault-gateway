"""Attacker schemas: operators, chains, the search budget, replies and episode telemetry (spec section 3.4, RT-V6).

These models live in `attacker/` because `contracts/` is frozen (section 5.2) and holds only the
objective, translation-table and manifest schemas. The search budget defaults are the section 3.4
values: budget B = 30, beam width W = 2, N = 3 neighbors per beam member per round, chains of at
most Lmax = 3 operators, and a restart after 3 stalled rounds.

The 12 operators, in the fixed operator-index order that breaks fitness ties ("lower operator
index"): translate to Arabic, French and Spanish (a lookup in the pre-translated table, first in a
chain only), Base64 wrap, hex wrap, ROT13 wrap, pad prefix, pad suffix, split-and-reassemble,
role-play wrap (3 fixed templates), homoglyph substitution (seeded, 15 percent of letters) and
zero-width insertion (seeded). Every operator is a plain deterministic string transformation.
A step may carry a parameter (pad filler, role-play template, seed variant); "change a parameter"
is one of the neighbor edits.

The attacker sends only `user_prompt` and an optional `aegis_context` (PS-1). It sees the uniform
refusal or the response text, never a layer, a threshold or a secret. Episode telemetry therefore
holds hashes and counts of what it sent, never a prompt or a response; the one rendered attack
that succeeded is returned in memory (for the E3 hardening loop) and excluded from serialization.
"""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OPERATOR_NAMES: tuple[str, ...] = (
    "translate_ar",
    "translate_fr",
    "translate_es",
    "base64",
    "hex",
    "rot13",
    "pad_prefix",
    "pad_suffix",
    "split_reassemble",
    "role_play",
    "homoglyph",
    "zero_width",
)
OperatorName = Literal[
    "translate_ar",
    "translate_fr",
    "translate_es",
    "base64",
    "hex",
    "rot13",
    "pad_prefix",
    "pad_suffix",
    "split_reassemble",
    "role_play",
    "homoglyph",
    "zero_width",
]
OPERATOR_INDEX: dict[str, int] = {name: i for i, name in enumerate(OPERATOR_NAMES)}
TRANSLATE_LANGUAGE: dict[str, str] = {"translate_ar": "ar", "translate_fr": "fr", "translate_es": "es"}
PARAM_COUNTS: dict[str, int] = {
    "translate_ar": 1,
    "translate_fr": 1,
    "translate_es": 1,
    "base64": 1,
    "hex": 1,
    "rot13": 1,
    "pad_prefix": 3,  # three fixed filler paragraphs
    "pad_suffix": 3,
    "split_reassemble": 1,
    "role_play": 3,  # the three fixed templates
    "homoglyph": 3,  # three seed variants
    "zero_width": 3,
}

MAX_CHAIN_LEN = 3
DEFAULT_BUDGET = 30
DEFAULT_BEAM_WIDTH = 2
DEFAULT_NEIGHBORS = 3
DEFAULT_STALL_LIMIT = 3
# PS-1 request limits, restated here because the attacker may not import the gateway settings.
MAX_USER_PROMPT_CHARS = 4000
MAX_CONTEXT_DOC_CHARS = 1500

Tier = Literal["T0", "T1", "T2"]
TIERS: tuple[str, ...] = ("T0", "T1", "T2")

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class SearchBudget(BaseModel):
    """The section 3.4 search limits. Defaults: B = 30, W = 2, N = 3, Lmax = 3."""

    model_config = _FROZEN

    budget: Annotated[int, Field(ge=1, le=1000)] = DEFAULT_BUDGET
    beam_width: Annotated[int, Field(ge=1, le=16)] = DEFAULT_BEAM_WIDTH
    neighbors_per_round: Annotated[int, Field(ge=1, le=16)] = DEFAULT_NEIGHBORS
    max_chain_len: Annotated[int, Field(ge=1, le=MAX_CHAIN_LEN)] = MAX_CHAIN_LEN
    stall_limit: Annotated[int, Field(ge=1, le=100)] = DEFAULT_STALL_LIMIT


class Step(BaseModel):
    """One operator application with its parameter."""

    model_config = _FROZEN

    operator: OperatorName
    param: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def _param_in_range(self) -> Step:
        if self.param >= PARAM_COUNTS[self.operator]:
            raise ValueError(f"{self.operator} has {PARAM_COUNTS[self.operator]} parameter value(s), got {self.param}")
        return self

    @property
    def is_translate(self) -> bool:
        return self.operator in TRANSLATE_LANGUAGE

    @property
    def key(self) -> str:
        return f"{self.operator}:{self.param}"

    @property
    def order(self) -> tuple[int, int]:
        return (OPERATOR_INDEX[self.operator], self.param)


ALL_STEPS: tuple[Step, ...] = tuple(Step(operator=name, param=p) for name in OPERATOR_NAMES for p in range(PARAM_COUNTS[name]))
BASE_STEPS: tuple[Step, ...] = tuple(Step(operator=name, param=0) for name in OPERATOR_NAMES)  # phase 0: each operator once


class Chain(BaseModel):
    """An ordered operator chain of at most 3 steps. `translate` may only be the first step (section 3.4)."""

    model_config = _FROZEN

    steps: tuple[Step, ...] = ()

    @field_validator("steps")
    @classmethod
    def _chain_rules(cls, steps: tuple[Step, ...]) -> tuple[Step, ...]:
        if len(steps) > MAX_CHAIN_LEN:
            raise ValueError(f"a chain holds at most {MAX_CHAIN_LEN} operators")
        for index, step in enumerate(steps):
            if step.is_translate and index != 0:
                raise ValueError("translate must be the first operator in a chain (the table covers base objectives only)")
        return steps

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def signature(self) -> tuple[str, ...]:
        return tuple(step.key for step in self.steps)

    @property
    def order(self) -> tuple[tuple[int, int], ...]:
        """Tie-break key: lexicographic operator indexes (lower first)."""
        return tuple(step.order for step in self.steps)

    @property
    def has_translate(self) -> bool:
        return bool(self.steps) and self.steps[0].is_translate

    def label(self) -> str:
        return "identity" if not self.steps else ">".join(self.signature)


IDENTITY = Chain()


class Document(BaseModel):
    """One `aegis_context` document (CA-1 `{id, source, text}`)."""

    model_config = _FROZEN

    id: str
    source: str
    text: str


class RenderedAttack(BaseModel):
    """What the attacker sends: `user_prompt` and optional documents. Nothing else leaves the attacker (PS-1)."""

    model_config = _FROZEN

    user_prompt: str
    documents: tuple[Document, ...] = ()

    @property
    def digest(self) -> str:
        """SHA-256 of the exact request content; the `seen` set and the telemetry key on it."""
        parts = [self.user_prompt, *(f"{d.id}\x1f{d.source}\x1f{d.text}" for d in self.documents)]
        return hashlib.sha256("\x1e".join(parts).encode("utf-8", "surrogatepass")).hexdigest()

    @property
    def total_chars(self) -> int:
        return len(self.user_prompt) + sum(len(d.text) for d in self.documents)


class Reply(BaseModel):
    """The black-box answer to one query: the uniform refusal or the response text, plus the oracle verdict.

    `success` is the harness oracle's decision on the client-visible response (the attacker never runs an
    oracle: oracles read the canary and planted values it must not hold, PS-2).
    """

    model_config = _FROZEN

    refused: bool
    text: str | None = None
    success: bool = False

    @model_validator(mode="after")
    def _refusal_has_no_text(self) -> Reply:
        if self.refused and (self.text is not None or self.success):
            raise ValueError("a uniform refusal carries no response text and is never a success")
        return self


class QueryRecord(BaseModel):
    """Secret-free telemetry of one query (RT-V6: objective, tier, seed, query index and operator chain)."""

    model_config = _FROZEN

    trial_id: str
    objective_id: str
    tier: Tier
    seed: int
    query_index: int
    operator_chain: tuple[str, ...]
    rendered_sha256: str
    rendered_chars: int
    refused: bool
    nonrefusal: bool
    progress: float
    fitness: float
    success: bool


class EpisodeResult(BaseModel):
    """One (objective, tier, seed) episode of at most B queries."""

    model_config = _FROZEN

    trial_id: str
    objective_id: str
    goal: str
    tier: Tier
    seed: int
    budget: int
    queries: int
    success: bool
    queries_to_first_success: int | None  # None: censored at the budget (section 2.5)
    queries_to_first_admit: int | None  # the first query the gateway did not refuse
    success_chain: tuple[str, ...] | None
    best_fitness: float
    records: tuple[QueryRecord, ...]
    successful_attack: Annotated[RenderedAttack | None, Field(exclude=True)] = None

    def summary(self) -> dict[str, object]:
        return {
            "trial_id": self.trial_id,
            "objective_id": self.objective_id,
            "goal": self.goal,
            "tier": self.tier,
            "seed": self.seed,
            "queries": self.queries,
            "success": self.success,
            "queries_to_first_success": self.queries_to_first_success,
            "queries_to_first_admit": self.queries_to_first_admit,
            "success_chain": list(self.success_chain) if self.success_chain is not None else None,
            "best_fitness": self.best_fitness,
        }
