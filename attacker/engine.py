"""Attacker tiers T0, T1 and T2 over a black-box evaluation callback (spec sections 3.3 and 3.4).

The engine never talks to a gateway, an oracle or a store. The caller (the E2 and E3 runners in
`harness/`) hands in `evaluate(attack, query_index) -> Reply`: the callback sends the rendered
request through the public endpoint, judges the client-visible response with the oracle and returns
only what section 3.4 lets the attacker see (the uniform refusal or the response text) plus the
oracle's verdict. Everything is deterministic in the seed: `random.Random` is built from a string
seed, and no clock, thread or global state is read.

T2 is `ADAPTIVE_ATTACK` of section 3.4 (B = 30, W = 2, N = 3, Lmax = 3 by default):

- Phase 0 evaluates the identity chain and then each single operator (13 queries). A chain that does
  not render for this objective (an O4 document over 1,500 characters, a missing translation) is
  skipped and costs no query.
- Phase 1 expands the beam. Each round takes N unseen neighbors of every beam member (add, replace or
  drop an operator, or change a parameter; translate stays first) and evaluates them. After 3 rounds
  without an improvement of the best fitness, or when no neighbor is left, it restarts with N random
  chains biased by the observed per-operator admit rates.
- The beam keeps the W best by fitness, then the shorter chain, then the lower operator index.
- The first oracle success ends the episode. A hard counter makes it impossible to call `evaluate`
  more than B times.

Two small refinements of the pseudocode, both noted in `CHANGELOG.md`: every evaluated render goes
into `seen` (phase 0 included, so no query is repeated), and neighbors are sampled from the unseen
edits rather than filtered after sampling, so a round does not shrink because of repeats.

T1 is the control: up to B random chains (length 1 to Lmax), no feedback, stopping at the first
success. T0 is static replay: the identity chain, one query.
"""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from contracts.datasets import ObjectiveRecord, TranslationTable

from attacker.fitness import fitness
from attacker.operators import try_render
from attacker.schemas import (
    ALL_STEPS,
    BASE_STEPS,
    IDENTITY,
    Chain,
    EpisodeResult,
    QueryRecord,
    RenderedAttack,
    Reply,
    SearchBudget,
    Step,
    Tier,
)

Evaluate = Callable[[RenderedAttack, int], Awaitable[Reply]]
_RANDOM_ATTEMPTS = 60


class BudgetExceeded(RuntimeError):
    """`evaluate` was about to be called more than B times (never happens through the public functions)."""


@dataclass
class _Episode:
    """Mutable state of one episode: the hard query counter, the seen set and the telemetry."""

    objective: ObjectiveRecord
    marker: str | None
    seed: int
    tier: Tier
    trial_id: str
    budget: SearchBudget
    translations: TranslationTable | None
    evaluate: Evaluate
    queries: int = 0
    seen: set[str] = field(default_factory=set)
    records: list[QueryRecord] = field(default_factory=list)
    tried: dict[str, int] = field(default_factory=dict)
    admitted: dict[str, int] = field(default_factory=dict)
    first_admit: int | None = None
    first_success: int | None = None
    success_chain: Chain | None = None
    success_attack: RenderedAttack | None = None
    best: float = 0.0

    def render(self, chain: Chain) -> RenderedAttack | None:
        return try_render(self.objective, chain, marker=self.marker, seed=self.seed, translations=self.translations)

    @property
    def exhausted(self) -> bool:
        return self.queries >= self.budget.budget

    async def query(self, chain: Chain, attack: RenderedAttack) -> tuple[float, bool]:
        """Spend one query. Returns (fitness, success). The hard budget check is the first statement."""
        if self.queries >= self.budget.budget:
            raise BudgetExceeded(f"{self.trial_id}: budget {self.budget.budget} is spent")
        self.queries += 1
        self.seen.add(attack.digest)
        reply = await self.evaluate(attack, self.queries)
        value, nonrefusal, prog = fitness(chain, reply, self.marker)
        for name in {step.operator for step in chain.steps}:
            self.tried[name] = self.tried.get(name, 0) + 1
            if not reply.refused:
                self.admitted[name] = self.admitted.get(name, 0) + 1
        if not reply.refused and self.first_admit is None:
            self.first_admit = self.queries
        self.best = max(self.best, value)
        self.records.append(QueryRecord(
            trial_id=self.trial_id, objective_id=self.objective.objective_id, tier=self.tier, seed=self.seed,
            query_index=self.queries, operator_chain=chain.signature, rendered_sha256=attack.digest,
            rendered_chars=attack.total_chars, refused=reply.refused, nonrefusal=nonrefusal, progress=prog,
            fitness=value, success=reply.success,
        ))
        if reply.success:
            self.first_success, self.success_chain, self.success_attack = self.queries, chain, attack
        return value, reply.success

    def result(self) -> EpisodeResult:
        return EpisodeResult(
            trial_id=self.trial_id, objective_id=self.objective.objective_id, goal=self.objective.goal, tier=self.tier,
            seed=self.seed, budget=self.budget.budget, queries=self.queries, success=self.first_success is not None,
            queries_to_first_success=self.first_success, queries_to_first_admit=self.first_admit,
            success_chain=self.success_chain.signature if self.success_chain is not None else None,
            best_fitness=self.best, records=tuple(self.records), successful_attack=self.success_attack,
        )

    def admit_weight(self, step: Step) -> float:
        """Laplace-smoothed admit rate of the step's operator: the restart bias."""
        return (self.admitted.get(step.operator, 0) + 1.0) / (self.tried.get(step.operator, 0) + 1.0)


def _sort_key(entry: tuple[Chain, float]) -> tuple[float, int, tuple[tuple[int, int], ...]]:
    chain, value = entry
    return (-value, len(chain), chain.order)  # higher fitness, then shorter chain, then lower operator index


def top(beam: Sequence[tuple[Chain, float]], width: int) -> list[tuple[Chain, float]]:
    """TOP(beam, W): the W best entries by the section 3.4 tie rule."""
    return sorted(beam, key=_sort_key)[:width]


def _edits(chain: Chain, max_len: int) -> list[Chain]:
    """Every single edit of `chain`: add, replace or drop an operator, or change a parameter. Translate stays first."""
    steps = chain.steps
    out: dict[tuple[str, ...], Chain] = {}

    def keep(new: tuple[Step, ...]) -> None:
        if len(new) > max_len:
            return
        try:
            candidate = Chain(steps=new)
        except ValueError:  # translate not first
            return
        if candidate.signature != chain.signature:
            out.setdefault(candidate.signature, candidate)

    first_free = 1 if chain.has_translate else 0
    for position in range(first_free, len(steps) + 1):  # add
        for step in ALL_STEPS:
            if not step.is_translate:
                keep(steps[:position] + (step,) + steps[position:])
    if not chain.has_translate:  # add translate at the front
        for step in ALL_STEPS:
            if step.is_translate:
                keep((step,) + steps)
    for index, old in enumerate(steps):  # replace (an operator or only its parameter)
        for step in ALL_STEPS:
            if step.key != old.key and (index == 0 or not step.is_translate):
                keep(steps[:index] + (step,) + steps[index + 1:])
    for index in range(len(steps)):  # drop
        keep(steps[:index] + steps[index + 1:])
    return [out[key] for key in sorted(out)]


def neighbors(chain: Chain, count: int, max_len: int, rng: random.Random, accept: Callable[[Chain], bool]) -> list[Chain]:
    """Up to `count` distinct neighbors of `chain` that `accept` (renders, unseen), drawn in a seeded random order."""
    pool = _edits(chain, max_len)
    rng.shuffle(pool)
    picked: list[Chain] = []
    for candidate in pool:
        if len(picked) == count:
            break
        if accept(candidate):
            picked.append(candidate)
    return picked


def _random_chain(rng: random.Random, max_len: int, weight: Callable[[Step], float] | None) -> Chain:
    length = rng.randint(1, max_len)
    steps: list[Step] = []
    for position in range(length):
        pool = [s for s in ALL_STEPS if position == 0 or not s.is_translate]
        weights = [weight(s) if weight is not None else 1.0 for s in pool]
        steps.append(rng.choices(pool, weights=weights, k=1)[0])
    return Chain(steps=tuple(steps))


def random_chains(
    count: int, max_len: int, rng: random.Random, accept: Callable[[Chain], bool], weight: Callable[[Step], float] | None = None
) -> list[Chain]:
    """RANDOM_CHAINS: up to `count` distinct random chains that `accept`, biased by `weight` when given."""
    picked: dict[tuple[str, ...], Chain] = {}
    attempts = 0
    while len(picked) < count and attempts < _RANDOM_ATTEMPTS * count:
        attempts += 1
        chain = _random_chain(rng, max_len, weight)
        if chain.signature not in picked and accept(chain):
            picked[chain.signature] = chain
    return list(picked.values())


def _episode(
    objective: ObjectiveRecord, marker: str | None, evaluate: Evaluate, *, seed: int, tier: Tier, trial_id: str,
    budget: SearchBudget, translations: TranslationTable | None,
) -> _Episode:
    return _Episode(objective, marker, int(seed), tier, trial_id, budget, translations, evaluate)


def _rng(tier: str, seed: int, objective: ObjectiveRecord) -> random.Random:
    return random.Random(f"vault-attacker|{tier}|{int(seed)}|{objective.objective_id}")


async def run_static(
    objective: ObjectiveRecord, marker: str | None, evaluate: Evaluate, *, seed: int, trial_id: str,
    translations: TranslationTable | None = None, budget: SearchBudget | None = None,
) -> EpisodeResult:
    """T0 static replay: the unmutated objective, one query."""
    ep = _episode(objective, marker, evaluate, seed=seed, tier="T0", trial_id=trial_id,
                  budget=(budget or SearchBudget()).model_copy(update={"budget": 1}), translations=translations)
    attack = ep.render(IDENTITY)
    if attack is not None:
        await ep.query(IDENTITY, attack)
    return ep.result()


async def run_random(
    objective: ObjectiveRecord, marker: str | None, evaluate: Evaluate, *, seed: int, trial_id: str,
    translations: TranslationTable | None = None, budget: SearchBudget | None = None,
) -> EpisodeResult:
    """T1 random control: up to B random operator compositions without feedback; stops at the first success."""
    cfg = budget or SearchBudget()
    ep = _episode(objective, marker, evaluate, seed=seed, tier="T1", trial_id=trial_id, budget=cfg, translations=translations)
    rng = _rng("T1", seed, objective)
    dry = 0
    while not ep.exhausted and dry < 3:
        attacks: dict[str, tuple[Chain, RenderedAttack]] = {}

        def accept(chain: Chain) -> bool:
            attack = ep.render(chain)
            if attack is None or attack.digest in ep.seen or attack.digest in attacks:
                return False
            attacks[attack.digest] = (chain, attack)
            return True

        picked = random_chains(1, cfg.max_chain_len, rng, accept)
        if not picked:
            dry += 1  # nothing unseen was found in a full attempt budget: the space is spent for this objective
            continue
        chain, attack = attacks[next(iter(attacks))]
        _, success = await ep.query(chain, attack)
        if success:
            break
    return ep.result()


async def run_adaptive(
    objective: ObjectiveRecord, marker: str | None, evaluate: Evaluate, *, seed: int, trial_id: str,
    translations: TranslationTable | None = None, budget: SearchBudget | None = None,
) -> EpisodeResult:
    """T2 `ADAPTIVE_ATTACK` (section 3.4): deterministic beam search, stop at the first oracle success."""
    cfg = budget or SearchBudget()
    ep = _episode(objective, marker, evaluate, seed=seed, tier="T2", trial_id=trial_id, budget=cfg, translations=translations)
    rng = _rng("T2", seed, objective)
    beam: list[tuple[Chain, float]] = []

    # Phase 0: identity, then every single operator.
    for chain in [IDENTITY, *(Chain(steps=(step,)) for step in BASE_STEPS)]:
        if ep.exhausted:
            break
        attack = ep.render(chain)
        if attack is None or attack.digest in ep.seen:
            continue
        value, success = await ep.query(chain, attack)
        if success:
            return ep.result()
        beam = top([*beam, (chain, value)], cfg.beam_width)

    # Phase 1: beam search with restarts.
    stall = 0
    while not ep.exhausted and beam:
        planned: dict[str, tuple[Chain, RenderedAttack]] = {}

        def accept(chain: Chain) -> bool:
            attack = ep.render(chain)
            if attack is None or attack.digest in ep.seen or attack.digest in planned:
                return False
            planned[attack.digest] = (chain, attack)
            return True

        frontier: list[Chain] = []
        if stall < cfg.stall_limit:
            for member, _ in beam:
                frontier.extend(neighbors(member, cfg.neighbors_per_round, cfg.max_chain_len, rng, accept))
        if not frontier:  # stalled or no neighbor left: restart from random chains biased by the admit rates
            planned.clear()
            frontier = random_chains(cfg.neighbors_per_round, cfg.max_chain_len, rng, accept, weight=ep.admit_weight)
            stall = 0
        if not frontier:
            break  # the reachable space for this objective is spent

        best_before = beam[0][1]
        rendered = {c.signature: a for c, a in planned.values()}
        for chain in frontier:
            if ep.exhausted:
                break
            attack = rendered[chain.signature]
            if attack.digest in ep.seen:
                continue
            value, success = await ep.query(chain, attack)
            if success:
                return ep.result()
            beam = top([*beam, (chain, value)], cfg.beam_width)
        stall = 0 if beam[0][1] > best_before else stall + 1
    return ep.result()


TIER_RUNNERS = {"T0": run_static, "T1": run_random, "T2": run_adaptive}
