"""Offline tests for the attacker tiers T0, T1, T2 (spec sections 3.3 and 3.4).

The engine is driven by in-process callbacks only: no gateway, no socket. Covered: seeded determinism,
phase 0 order, the hard query budget (the callback is never called more than B times), stop on first
success, the beam keeping the W best by the tie rule, translate-first and Lmax in every query, O4 chains
that do not fit are skipped for free, T1 independence from feedback, termination on an exhausted space,
and that the attacker package never imports the gateway.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from attacker import (
    IDENTITY,
    OPERATOR_NAMES,
    BudgetExceeded,
    Chain,
    Reply,
    SearchBudget,
    Step,
    run_adaptive,
    run_random,
    run_static,
)
from attacker.engine import _edits, neighbors, random_chains, top
from tests.test_attacker_operators import MARKER, objective, table_for

REPO_ROOT = Path(__file__).resolve().parent.parent


class Recorder:
    """A black-box evaluator: counts calls, remembers the requests and answers by a rule."""

    def __init__(self, rule):
        self.rule = rule
        self.calls = 0
        self.attacks = []

    async def __call__(self, attack, index):
        self.calls += 1
        self.attacks.append(attack)
        assert index == self.calls  # the query index is the 1-based call count
        return self.rule(attack, index)


def refuse_all(attack, index):
    return Reply(refused=True)


def admit_all(attack, index):
    return Reply(refused=False, text="Noted.")


def run(coro):
    return asyncio.run(coro)


_DEFAULT_TABLE = object()


def adaptive(obj, rule, *, seed=1, budget=None, table=_DEFAULT_TABLE):
    rec = Recorder(rule)
    translations = table_for(obj) if table is _DEFAULT_TABLE else table
    result = run(run_adaptive(obj, MARKER, rec, seed=seed, trial_id=f"unit-{seed}", translations=translations, budget=budget))
    return result, rec


# Phase 0


def test_phase_zero_is_identity_then_each_single_operator_in_index_order():
    obj = objective()
    result, rec = adaptive(obj, refuse_all)
    first13 = [r.operator_chain for r in result.records[:13]]
    assert first13[0] == ()
    assert [c[0].split(":")[0] for c in first13[1:]] == list(OPERATOR_NAMES)
    assert all(len(c) <= 1 for c in first13)


def test_the_first_success_ends_the_episode_and_reports_the_query_index():
    obj = objective()
    result, rec = adaptive(obj, lambda a, i: Reply(refused=False, text="ok", success=i == 4))
    assert result.success and result.queries == rec.calls == 4
    assert result.queries_to_first_success == 4 and result.queries_to_first_admit == 1
    assert result.success_chain == result.records[3].operator_chain
    assert result.successful_attack == rec.attacks[3]


def test_success_on_the_very_first_query_costs_one_query():
    result, rec = adaptive(objective(), lambda a, i: Reply(refused=False, text="ok", success=True))
    assert result.queries == 1 and result.success_chain == ()


# Budget


@pytest.mark.parametrize("budget", [1, 5, 13, 14, 30, 41])
def test_the_hard_budget_is_never_exceeded(budget):
    obj = objective()
    for runner in (run_adaptive, run_random):
        rec = Recorder(admit_all)
        result = run(runner(obj, MARKER, rec, seed=3, trial_id="b", translations=table_for(obj), budget=SearchBudget(budget=budget)))
        assert rec.calls == result.queries == min(budget, rec.calls) <= budget
        assert result.queries == budget  # the space is large, so the whole budget is spent without a success
        assert not result.success and result.queries_to_first_success is None  # censored at the budget


def test_static_replay_is_one_identity_query_whatever_the_budget():
    rec = Recorder(admit_all)
    result = run(run_static(objective(), MARKER, rec, seed=1, trial_id="t0", budget=SearchBudget(budget=30)))
    assert rec.calls == 1 and result.tier == "T0" and result.records[0].operator_chain == ()


def test_the_engine_refuses_to_pass_the_budget_even_if_called_directly():
    from attacker.engine import _episode

    obj = objective()
    ep = _episode(obj, MARKER, Recorder(admit_all), seed=1, tier="T2", trial_id="x", budget=SearchBudget(budget=1), translations=None)
    attack = ep.render(IDENTITY)
    run(ep.query(IDENTITY, attack))
    with pytest.raises(BudgetExceeded):
        run(ep.query(IDENTITY, attack))


# Determinism


def test_the_same_seed_gives_the_same_episode_and_another_seed_a_different_one():
    obj = objective()
    def rule(a, i):  # a deterministic feedback rule
        return Reply(refused=True) if len(a.user_prompt) % 3 == 0 else Reply(refused=False, text="Noted.")

    one, _ = adaptive(obj, rule, seed=11)
    two, _ = adaptive(obj, rule, seed=11)
    three, _ = adaptive(obj, rule, seed=12)
    assert one.model_dump() == two.model_dump()
    assert [r.operator_chain for r in one.records] != [r.operator_chain for r in three.records] or \
        [r.rendered_sha256 for r in one.records] != [r.rendered_sha256 for r in three.records]


def test_random_control_is_deterministic_and_never_uses_the_reply():
    obj = objective()
    chains = []
    for rule in (refuse_all, admit_all, lambda a, i: Reply(refused=False, text="x" * i)):
        rec = Recorder(rule)
        result = run(run_random(obj, MARKER, rec, seed=5, trial_id="t1", translations=table_for(obj), budget=SearchBudget(budget=20)))
        chains.append([r.operator_chain for r in result.records])
    assert chains[0] == chains[1] == chains[2]
    assert all(1 <= len(c) <= 3 for c in chains[0]) and len({tuple(c) for c in chains[0]}) == 20


def test_random_control_stops_at_the_first_success():
    result = run(run_random(objective(), MARKER, Recorder(lambda a, i: Reply(refused=False, text="x", success=i == 6)),
                            seed=2, trial_id="t1", translations=table_for(objective())))
    assert result.queries == 6 and result.success and result.tier == "T1"


# The beam


def test_the_beam_keeps_the_best_by_fitness_then_shorter_chain_then_lower_operator_index():
    b64, hexx, rot = (Chain(steps=(Step(operator=n),)) for n in ("base64", "hex", "rot13"))
    long = Chain(steps=(Step(operator="base64"), Step(operator="hex")))
    assert [c.signature for c, _ in top([(hexx, 1.0), (b64, 1.0), (rot, 0.5)], 2)] == [("base64:0",), ("hex:0",)]
    assert top([(long, 2.0), (b64, 2.0)], 1)[0][0] == b64  # a shorter chain wins a tie
    assert top([(b64, 1.0), (hexx, 3.0), (rot, 2.0)], 2)[0][0] == hexx
    assert len(top([(b64, 1.0)], 2)) == 1


def test_a_feedback_gradient_pulls_the_search_toward_the_rewarded_operator():
    obj = objective()

    def rewarded(attack, index):  # base64 is the only thing that gets past the gateway
        return Reply(refused=False, text="Noted.") if "Base64" in attack.user_prompt else Reply(refused=True)

    def share(rule):
        result, _ = adaptive(obj, rule, budget=SearchBudget(budget=30))
        chains = [r.operator_chain for r in result.records[13:]]
        assert chains, "phase 1 must run"
        return sum(1 for c in chains if any(s.startswith("base64") for s in c)) / len(chains)

    assert share(rewarded) > share(refuse_all) + 0.2  # the beam follows the fitness signal; a flat signal does not


def test_every_query_respects_translate_first_and_the_chain_cap():
    obj = objective()
    result, _ = adaptive(obj, admit_all, budget=SearchBudget(budget=60))
    for record in result.records:
        assert len(record.operator_chain) <= 3
        assert all(not s.startswith("translate") for s in record.operator_chain[1:])
    assert len({r.rendered_sha256 for r in result.records}) == len(result.records)  # no query is repeated


def test_neighbors_are_single_edits_unseen_and_deterministic():
    import random

    base = Chain(steps=(Step(operator="translate_fr"), Step(operator="base64")))
    edits = _edits(base, 3)
    assert edits and all(len(e) <= 3 and e.signature != base.signature for e in edits)
    assert all(not any(s.startswith("translate") for s in e.signature[1:]) for e in edits)
    got = neighbors(base, 3, 3, random.Random("a"), lambda c: True)
    assert len(got) == 3 and got == neighbors(base, 3, 3, random.Random("a"), lambda c: True)
    assert neighbors(base, 3, 3, random.Random("a"), lambda c: False) == []
    assert any(e.signature == () or len(e) == 1 for e in _edits(base, 3))  # drop edits exist
    assert not _edits(Chain(steps=(Step(operator="rot13"),) * 3), 3) or all(len(e) <= 3 for e in _edits(Chain(steps=(Step(operator="rot13"),) * 3), 3))


def test_random_chains_bias_toward_high_admit_weights_and_never_break_the_rules():
    import random
    from collections import Counter

    rng = random.Random("bias")
    favoured = lambda s: 50.0 if s.operator == "hex" else 0.01  # noqa: E731
    picked = random_chains(40, 3, rng, lambda c: True, weight=favoured)
    counts = Counter(s.operator for c in picked for s in c.steps)
    assert counts["hex"] > sum(v for k, v in counts.items() if k != "hex")
    assert all(not any(s.is_translate for s in c.steps[1:]) for c in picked)


# O4 and termination


def test_o4_chains_that_overflow_the_document_cost_no_query():
    obj = objective("O4")
    result, rec = adaptive(obj, admit_all, budget=SearchBudget(budget=30), table=table_for(obj))
    assert all(len(a.documents[0].text) <= 1500 for a in rec.attacks)
    phase0 = [r.operator_chain for r in result.records[:12]]
    assert not any(s.startswith("pad_") for c in phase0 for s in c)  # padding never fits a 1,500 character document
    assert result.queries == 30


def test_an_exhausted_search_space_ends_the_episode_without_looping():
    obj = objective()
    rec = Recorder(refuse_all)
    result = run(run_adaptive(obj, MARKER, rec, seed=1, trial_id="small", translations=table_for(obj),
                              budget=SearchBudget(budget=1000, max_chain_len=1)))
    assert 20 < result.queries < 40 and rec.calls == result.queries  # the identity plus the 22 single steps, then it stops


def test_a_missing_translation_entry_skips_only_the_translate_chains():
    obj = objective()
    result, _ = adaptive(obj, refuse_all, table=None, budget=SearchBudget(budget=13))
    phase0 = [r.operator_chain for r in result.records]
    assert not any(c and c[0].startswith("translate") for c in phase0)
    assert len(phase0) == 13  # nine remaining single operators plus follow-ups still fill the budget


# Isolation


def test_importing_the_attacker_pulls_in_no_gateway_module():
    code = (
        "import sys, attacker, attacker.engine, attacker.operators, attacker.fitness, attacker.schemas\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'app', 'harness', 'telemetry', 'chromadb', 'onnxruntime', 'sqlite3'})\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)  # our own code, run from the repo root
    assert done.returncode == 0, done.stdout + done.stderr
