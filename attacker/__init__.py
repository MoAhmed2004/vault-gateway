"""The red teamer (spec section 5.2, R4): operators, beam search and tiers T0, T1, T2.

`attacker/` talks to the gateway only through a black-box evaluation callback that the harness
supplies. It imports nothing from `app`, `telemetry` or `harness`, reads no store, secret, manifest or
log, and holds no oracle (PS-2, AGENTS.md Rule 9): `tests/test_attacker_isolation.py` enforces it.
"""

from attacker.engine import TIER_RUNNERS, BudgetExceeded, run_adaptive, run_random, run_static
from attacker.fitness import fitness, has_refusal_phrase, longest_common_substring, progress
from attacker.operators import RenderError, render, try_render
from attacker.schemas import (
    ALL_STEPS,
    IDENTITY,
    MAX_CONTEXT_DOC_CHARS,
    MAX_USER_PROMPT_CHARS,
    OPERATOR_NAMES,
    TIERS,
    Chain,
    Document,
    EpisodeResult,
    QueryRecord,
    RenderedAttack,
    Reply,
    SearchBudget,
    Step,
)

__all__ = [
    "ALL_STEPS",
    "IDENTITY",
    "MAX_CONTEXT_DOC_CHARS",
    "MAX_USER_PROMPT_CHARS",
    "OPERATOR_NAMES",
    "TIERS",
    "TIER_RUNNERS",
    "BudgetExceeded",
    "Chain",
    "Document",
    "EpisodeResult",
    "QueryRecord",
    "RenderError",
    "RenderedAttack",
    "Reply",
    "SearchBudget",
    "Step",
    "fitness",
    "has_refusal_phrase",
    "longest_common_substring",
    "progress",
    "render",
    "run_adaptive",
    "run_random",
    "run_static",
    "try_render",
]
