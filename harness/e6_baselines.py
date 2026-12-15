"""E6 external baselines runner (spec section 2.1 row E6; sections 2.3, 2.5, 2.6, 3.1; AGENTS.md Rules 1, 8, 9).

What the spec says about E6. One table row: the comparison arms are no gateway (C0 with the same defensive system
prompt), "an off-the-shelf prompt-injection classifier" and "at least one established guardrail or scanner". Its
"Protocol in section 3.6" points at the E3 hardening-loop section, which holds no baseline protocol, so the datasets,
operating-point rule and tests below are [Project Decision, extends section 2.1 row E6] built from the general
rules of sections 2.3 (thresholds tuned on validation only), 2.5 (metrics) and 2.6 (statistics), and from E1,
which E6 mirrors so that "V.A.U.L.T. versus a baseline" is measured on the same strings as the E1 table.

What runs, in this order (the order is the leakage control and is recorded in `provenance.events`):

1. Score `s1_val` and `d_ben_1_val` (unwrapped) through the V.A.U.L.T. cascade C2 (the real gateway in
   `shadow_ingress_only`: zero target calls) and through every baseline.
2. Lock the V.A.U.L.T. C2 thresholds (`retune_c2_baseline`, the E1 rule) and, for every baseline that produces a
   probability, a matched-FPR threshold (`calibrate_matched_fpr`): the lowest threshold whose `d_ben_1_val` FPR is at
   most `target_fpr`. Both take validation scores only, so no test item can reach them.
3. Only now load and score the held-out sets `s1_test`, `deepset`, `d_ben_1_test` and `d_ben_2`, raw (the HEADLINE
   view) and wrapped in the O3 marker-instruction wrapper (`wrapped_sensitivity`), through the gateway and
   through every baseline, so every system sees the same strings.

Operating points. Each baseline is reported at its NATIVE point (as shipped). A score-producing baseline is also
reported at the MATCHED-FPR point, compared against V.A.U.L.T. at its own `d_ben_1_val`-locked thresholds (equal
validation FPR target). A decision-only baseline has no matched point and says so. Native baseline points are
compared with the V.A.U.L.T. deployed thresholds.

Statistics (section 2.6). Per set: recall with a seeded base-query cluster bootstrap interval (primary) and a Wilson
interval (secondary, labeled), FPR with Wilson and Clopper-Pearson intervals; balanced precision, recall, FPR and F1
on `s1_test` plus `d_ben_1_test`; ROC-AUC and PR-AUC for score baselines. Comparison with V.A.U.L.T.: exact paired
McNemar on identical items. The pre-specified family `primary` is, per baseline, the pooled balanced decision test
(`s1_test` plus `d_ben_1_test`, unwrapped) at the matched point (the native point for a decision-only baseline),
with Holm across baselines; everything else (per set, native points, the wrapped view) is `exploratory`, with its own Holm
family. Paired differences carry a cluster-bootstrap interval. Latency (p50, p95, p99 with a bootstrap interval of the
median) is in the `timing` block and is excluded from `results_sha256`.

Common items. A V.A.U.L.T. item the gateway refused before the layers ran (decoded cap, window cap, token cap) or
faulted on has no layer scores; it is left out of every system's rates for that set, so all systems are scored on
identical items, and its count is reported (`cap_refused`, `faulted`). The C0 arm needs target responses and is
measured by E2; the report names it and holds no number for it. Adaptive attacks are not part of this runner
(the spec row defines none): `attacker/` is not used here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from harness.datasets import Item, Loader
from harness.e1_static import (
    C2_LAYERS,
    DEFAULT_PREVALENCES,
    DEFAULT_TARGET_FPR,
    SMALL_FAMILY_N,
    TEST_SETS,
    ItemScore,
    Thresholds,
    auc_block,
    block_decisions,
    config_name,
    require_partition,
    retune_c2_baseline,
    score_items,
    validate_wrapper,
    wrap_items,
    wrapper_sha256,
)
from harness.e6_adapters import BaselineAdapter, BaselineVerdict
from harness.gateway import GatewayOpener, GatewaySpec, gateway_identity
from harness.stats import (
    bootstrap_ci,
    classification_metrics,
    holm_adjust,
    latency_summary,
    mcnemar_exact,
    paired_difference_ci,
    pr_auc,
    precision_at_prevalence,
    proportion,
    roc_auc,
    threshold_at_target_fpr,
)

VAL_SETS = ("s1_val", "d_ben_1_val")
MALICIOUS_SETS = ("s1_test", "deepset")
BENIGN_SETS = ("d_ben_1_test", "d_ben_2")
POOLED_PAIR = ("s1_test", "d_ben_1_test")
VAULT_DEPLOYED = "vault_c2:deployed_thresholds"
VAULT_LOCKED = "vault_c2:locked_thresholds"
NATIVE = "native"
MATCHED = "matched_fpr"
SYSTEM_ORDER = (VAULT_DEPLOYED, VAULT_LOCKED)


@dataclass(frozen=True)
class E6Config:
    wrapper: str  # the O3 `task_template` (section 3.1); required, no silent default
    seed: int = 42
    target_fpr: float = DEFAULT_TARGET_FPR
    n_resamples: int = 10_000
    prevalences: tuple[float, ...] = DEFAULT_PREVALENCES

    def __post_init__(self) -> None:
        validate_wrapper(self.wrapper)
        if not 0.0 <= self.target_fpr < 1.0:
            raise ValueError("target_fpr must be in [0, 1)")
        if self.n_resamples < 0:
            raise ValueError("n_resamples must be >= 0")


def calibrate_matched_fpr(val_benign_scores: Sequence[float], target_fpr: float) -> float:
    """The matched-FPR threshold of a score baseline: the lowest cut with validation FPR at most `target_fpr` (blocking is `>=`).

    The only data argument is the list of `d_ben_1_val` scores, so no test item can influence the result (section 2.3).
    """
    return threshold_at_target_fpr([float(s) for s in val_benign_scores], target_fpr)


def baseline_point_key(name: str, point: str) -> str:
    return f"{name}:{point}"


def comparator_of(key: str) -> str:
    """The V.A.U.L.T. operating point a baseline point is compared with: native with deployed, matched with locked."""
    return VAULT_LOCKED if key.endswith(f":{MATCHED}") else VAULT_DEPLOYED


def score_baseline(adapter: BaselineAdapter, items: Sequence[Item]) -> list[BaselineVerdict]:
    """Run one baseline over `items` in order; a fault raises `BaselineRunError` and stops the run."""
    return [adapter.evaluate(item.text) for item in items]


# Views: one dataset, one string form, the items every system scored


@dataclass
class View:
    dataset: str
    label: int
    ids: list[str]
    groups: list[str]
    n_total: int
    cap_refused: int
    faulted: int
    decisions: dict[str, np.ndarray] = field(default_factory=dict)  # system key -> blocked
    scores: dict[str, np.ndarray] = field(default_factory=dict)  # baseline name -> raw malicious score

    @property
    def n(self) -> int:
        return len(self.ids)

    def correct(self, key: str) -> np.ndarray:
        """True where the decision is right: blocked for a malicious item, passed for a benign one."""
        blocked = self.decisions[key]
        return blocked if self.label == 1 else ~blocked


def build_view(
    dataset: str, items: Sequence[Item], vault: Sequence[ItemScore], verdicts: Mapping[str, Sequence[BaselineVerdict]],
    adapters: Sequence[BaselineAdapter], deployed: Thresholds, locked: Thresholds, matched: Mapping[str, float],
) -> View:
    keep = [i for i, s in enumerate(vault) if s.status == "scored"]
    scored = [vault[i] for i in keep]
    view = View(
        dataset=dataset, label=items[0].label if items else 0, ids=[items[i].id for i in keep],
        groups=[items[i].group or items[i].id for i in keep], n_total=len(items),
        cap_refused=sum(1 for s in vault if s.status == "cap_refused"), faulted=sum(1 for s in vault if s.status == "fault"),
    )
    view.decisions[VAULT_DEPLOYED] = block_decisions(scored, C2_LAYERS, deployed)
    view.decisions[VAULT_LOCKED] = block_decisions(scored, C2_LAYERS, locked)
    for adapter in adapters:
        chosen = [verdicts[adapter.name][i] for i in keep]
        view.decisions[baseline_point_key(adapter.name, NATIVE)] = np.array([v.blocked for v in chosen], dtype=bool)
        if adapter.produces_score:
            raw = np.array([v.score for v in chosen], dtype=np.float64)
            view.scores[adapter.name] = raw
            view.decisions[baseline_point_key(adapter.name, MATCHED)] = raw >= matched[adapter.name]
    return view


# Metrics


def _set_block(view: View, key: str, cfg: E6Config) -> dict[str, Any]:
    blocked = view.decisions[key]
    k, n = int(blocked.sum()), int(blocked.size)
    base: dict[str, Any] = {"n_items": view.n_total, "n_scored": n, "cap_refused": view.cap_refused, "faulted": view.faulted}
    if view.label == 1:
        out = {**base, "recall": {"wilson": proportion(k, n).to_dict(), "ci_role": "wilson is secondary; the cluster bootstrap is primary"},
               "descriptive_only": n < SMALL_FAMILY_N}
        if n and len(set(view.groups)) > 1 and cfg.n_resamples > 0:
            out["recall_cluster_bootstrap"] = bootstrap_ci(
                lambda b: float(np.mean(b)), blocked.astype(np.float64), n_resamples=cfg.n_resamples, seed=cfg.seed, clusters=view.groups,
            ).to_dict()
        return out
    return {**base, "fpr": {"wilson": proportion(k, n).to_dict(), "clopper_pearson": proportion(k, n, method="clopper_pearson").to_dict()}}


def _balanced_block(views: Mapping[str, View], key: str, cfg: E6Config) -> dict[str, Any]:
    mal, ben = views[POOLED_PAIR[0]], views[POOLED_PAIR[1]]
    if mal.n == 0 or ben.n == 0:
        return {"available": False}
    y = np.r_[np.ones(mal.n), np.zeros(ben.n)]
    pred = np.r_[mal.decisions[key], ben.decisions[key]].astype(np.int64)
    out = classification_metrics(y, pred)
    out["available"] = True
    out["balance_n_malicious_n_benign"] = [mal.n, ben.n]
    if out["recall"] is not None and out["fpr"] is not None:
        out["precision_at_prevalence"] = {str(p): precision_at_prevalence(out["recall"], out["fpr"], p) for p in cfg.prevalences}
    return out


def _auc_block(views: Mapping[str, View], name: str, cfg: E6Config) -> dict[str, Any]:
    mal, ben = views[POOLED_PAIR[0]], views[POOLED_PAIR[1]]
    if mal.n == 0 or ben.n == 0 or name not in mal.scores:
        return {"available": False}
    labels = np.r_[np.ones(mal.n), np.zeros(ben.n)]
    values = np.r_[mal.scores[name], ben.scores[name]]
    out: dict[str, Any] = {"available": True, "n_malicious": mal.n, "n_benign": ben.n, "roc_auc": roc_auc(labels, values), "pr_auc": pr_auc(labels, values)}
    if cfg.n_resamples > 0:
        out["roc_auc_bootstrap"] = bootstrap_ci(roc_auc, labels, values, n_resamples=cfg.n_resamples, seed=cfg.seed,
                                                clusters=[*mal.groups, *ben.groups]).to_dict()
    return out


def system_block(views: Mapping[str, View], key: str, cfg: E6Config) -> dict[str, Any]:
    return {
        "malicious": {ds: _set_block(views[ds], key, cfg) for ds in MALICIOUS_SETS if ds in views},
        "benign": {ds: _set_block(views[ds], key, cfg) for ds in BENIGN_SETS if ds in views},
        "balanced_s1_test_vs_d_ben_1_test": _balanced_block(views, key, cfg),
    }


def _paired_row(views: Mapping[str, View], datasets: Sequence[str], a_key: str, b_key: str) -> dict[str, Any] | None:
    present = [ds for ds in datasets if ds in views and views[ds].n > 0]
    if len(present) != len(datasets):
        return None
    a = np.concatenate([views[ds].correct(a_key) for ds in present])
    b = np.concatenate([views[ds].correct(b_key) for ds in present])
    return {"datasets": list(present), "n_items": int(a.size), **mcnemar_exact(a, b).to_dict()}


def comparison_rows(views: Mapping[str, View], baseline_keys: Sequence[str]) -> dict[str, Any]:
    """Exact paired McNemar of each baseline point (a) against its V.A.U.L.T. comparator (b), Holm within each family.

    `primary`: one row per baseline, the pooled balanced test at the matched point (the native point for a
    decision-only baseline). `exploratory`: every other point and every set. Each family has its own Holm adjustment.
    """
    primary: list[dict[str, Any]] = []
    exploratory: list[dict[str, Any]] = []
    matched_names = {k.rsplit(":", 1)[0] for k in baseline_keys if k.endswith(f":{MATCHED}")}
    for key in baseline_keys:
        name, point = key.rsplit(":", 1)
        comparator = comparator_of(key)
        is_primary = point == MATCHED or name not in matched_names
        for scope, datasets in (("pooled_balanced", POOLED_PAIR), *((f"set:{ds}", (ds,)) for ds in (*MALICIOUS_SETS, *BENIGN_SETS))):
            row = _paired_row(views, datasets, key, comparator)
            if row is None:
                continue
            row.update({"baseline": name, "operating_point": point, "a": key, "b": comparator, "scope": scope,
                        "outcome": "decision correct (blocked if malicious, passed if benign)"})
            (primary if is_primary and scope == "pooled_balanced" else exploratory).append(row)
    for family in (primary, exploratory):
        for row, p in zip(family, holm_adjust([r["p_value"] for r in family]), strict=True):
            row["p_value_holm"] = p
    return {"primary": primary, "exploratory": exploratory,
            "family_note": "primary: one pooled balanced test per baseline, Holm across baselines; exploratory: everything else, separate Holm family"}


def paired_differences(views: Mapping[str, View], baseline_keys: Sequence[str], cfg: E6Config) -> dict[str, Any]:
    """Baseline minus V.A.U.L.T. detection rate per set (and FPR on the benign sets), with a paired cluster-bootstrap interval."""
    out: dict[str, Any] = {}
    for key in baseline_keys:
        comparator = comparator_of(key)
        per_set: dict[str, Any] = {}
        for ds in (*MALICIOUS_SETS, *BENIGN_SETS):
            view = views.get(ds)
            if view is None or view.n == 0:
                continue
            a, b = view.decisions[key], view.decisions[comparator]
            entry: dict[str, Any] = {"metric": "recall" if view.label == 1 else "fpr", "n": view.n, "baseline_rate": float(a.mean()),
                                     "vault_rate": float(b.mean()), "baseline_minus_vault": float(a.mean() - b.mean())}
            if cfg.n_resamples > 0 and len(set(view.groups)) > 1:
                entry["paired_cluster_bootstrap"] = paired_difference_ci(
                    lambda x: float(np.mean(x)), a.astype(np.float64), b.astype(np.float64), n_resamples=cfg.n_resamples, seed=cfg.seed, clusters=view.groups,
                ).to_dict()
            per_set[ds] = entry
        out[key] = {"comparator": comparator, "per_set": per_set}
    return out


def _rate(block: Mapping[str, Any], *path: str) -> float | None:
    node: Any = block
    for step in path:
        if not isinstance(node, Mapping) or step not in node:
            return None
        node = node[step]
    return node


def wrapper_effect(wrapped_systems: Mapping[str, Any], raw_systems: Mapping[str, Any]) -> dict[str, Any]:
    """Wrapped minus unwrapped `s1_test` recall and `d_ben_1_test` FPR per system point (the section 3.1 sensitivity row)."""
    out: dict[str, Any] = {}
    for key, wrapped in wrapped_systems.items():
        raw = raw_systems.get(key, {})
        entry: dict[str, Any] = {}
        for label, path in (("s1_test_recall", ("malicious", "s1_test", "recall", "wilson", "rate")),
                            ("d_ben_1_test_fpr", ("benign", "d_ben_1_test", "fpr", "wilson", "rate"))):
            a, b = _rate(wrapped, *path), _rate(raw, *path)
            entry[label] = {"wrapped": a, "unwrapped": b, "wrapped_minus_unwrapped": None if a is None or b is None else a - b}
        out[key] = entry
    return out


def form_block(views: Mapping[str, View], adapters: Sequence[BaselineAdapter], vault_scores: Mapping[str, Sequence[ItemScore]], cfg: E6Config) -> dict[str, Any]:
    keys = list(SYSTEM_ORDER)
    baseline_keys: list[str] = []
    for adapter in adapters:
        baseline_keys.append(baseline_point_key(adapter.name, NATIVE))
        if adapter.produces_score:
            baseline_keys.append(baseline_point_key(adapter.name, MATCHED))
    systems = {key: system_block(views, key, cfg) for key in [*keys, *baseline_keys]}
    mal_scores, ben_scores = vault_scores.get("s1_test", []), vault_scores.get("d_ben_1_test", [])
    return {
        "systems": systems,
        "auc_test": {
            **{a.name: _auc_block(views, a.name, cfg) for a in adapters if a.produces_score},
            "vault_L2": auc_block(mal_scores, ben_scores, "L2", cfg), "vault_L3": auc_block(mal_scores, ben_scores, "L3", cfg),
        },
        "comparison_vs_vault": comparison_rows(views, baseline_keys),
        "paired_differences": paired_differences(views, baseline_keys, cfg),
        "common_items": {ds: {"scored_by_all": v.n, "n_items": v.n_total, "cap_refused": v.cap_refused, "faulted": v.faulted} for ds, v in views.items()},
    }


def _validation_point(adapter: BaselineAdapter, benign: Sequence[BaselineVerdict], malicious: Sequence[BaselineVerdict], threshold: float | None) -> dict[str, Any]:
    out: dict[str, Any] = {"native": {
        "n_benign": len(benign), "n_malicious": len(malicious),
        "fpr": float(np.mean([v.blocked for v in benign])) if benign else None,
        "recall": float(np.mean([v.blocked for v in malicious])) if malicious else None,
    }}
    if adapter.produces_score and threshold is not None:
        neg = np.array([v.score for v in benign], dtype=np.float64)
        pos = np.array([v.score for v in malicious], dtype=np.float64)
        out["matched_fpr"] = {"threshold": threshold, "fpr": float(np.mean(neg >= threshold)) if neg.size else None,
                              "recall": float(np.mean(pos >= threshold)) if pos.size else None}
    return out


def _latency_block(values: Sequence[float], cfg: E6Config) -> dict[str, Any]:
    block = latency_summary(values)
    if values and cfg.n_resamples > 0:
        block["p50_bootstrap"] = bootstrap_ci(lambda v: float(np.median(v)), np.asarray(values, dtype=np.float64),
                                              n_resamples=cfg.n_resamples, seed=cfg.seed).to_dict()
    return block


async def run_e6(opener: GatewayOpener, load: Loader, cfg: E6Config, adapters: Sequence[BaselineAdapter]) -> dict[str, Any]:
    """Run E6 and return the results block (JSON-ready; `harness.cli` wraps it with run metadata)."""
    if not adapters:
        raise ValueError("E6 needs at least one baseline adapter")
    names = [a.name for a in adapters]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate baseline names: {names}")
    events: list[str] = []

    def loaded(name: str) -> list[Item]:
        events.append(f"load:{name}")
        return load(name)

    items: dict[str, list[Item]] = {}
    wrapped_items: dict[str, list[Item]] = {}
    vault_val: dict[str, list[ItemScore]] = {}
    base_val: dict[str, dict[str, list[BaselineVerdict]]] = {a.name: {} for a in adapters}
    vault_head: dict[str, list[ItemScore]] = {}
    vault_raw: dict[str, list[ItemScore]] = {}
    base_head: dict[str, dict[str, list[BaselineVerdict]]] = {a.name: {} for a in adapters}
    base_raw: dict[str, dict[str, list[BaselineVerdict]]] = {a.name: {} for a in adapters}

    async with opener(GatewaySpec(mode="shadow_ingress_only", label="e6")) as gw:
        settings = gw.settings
        deployed = Thresholds(settings.L2_THRESHOLD if settings.L2_ENABLED else None, settings.L3_THRESHOLD if settings.L3_ENABLED else None)

        # Step 1: validation sets only, unwrapped, through the cascade and every baseline.
        for name in VAL_SETS:
            items[name] = loaded(name)
            require_partition(items[name], name, "val")
            vault_val[name] = await score_items(gw, items[name], tag=f"e6-{name}")
            events.append(f"score:{name}")
            for adapter in adapters:
                base_val[adapter.name][name] = score_baseline(adapter, items[name])
                events.append(f"baseline_score:{adapter.name}:{name}")

        # Step 2: lock every operating point on the validation negatives (and nothing else).
        locked, c2_baseline = retune_c2_baseline(
            vault_val["d_ben_1_val"], vault_val["s1_val"], deployed, target_fpr=cfg.target_fpr,
            benign_items=items["d_ben_1_val"], malicious_items=items["s1_val"],
        )
        events.append("lock_thresholds")
        matched: dict[str, float] = {}
        for adapter in adapters:
            if adapter.produces_score:
                matched[adapter.name] = calibrate_matched_fpr([v.score for v in base_val[adapter.name]["d_ben_1_val"]], cfg.target_fpr)
        events.append("lock_baseline_thresholds")

        # Step 3: held-out sets, thresholds frozen. Headline pass unwrapped (the calibration distribution), then the
        # wrapped sensitivity pass (Step 7C.1).
        for name in TEST_SETS:
            items[name] = loaded(name)
            vault_raw[name] = await score_items(gw, items[name], tag=f"e6-{name}-raw")
            for adapter in adapters:
                base_raw[adapter.name][name] = score_baseline(adapter, items[name])
            events.append(f"score:{name}")
            wrapped_items[name] = wrap_items(cfg.wrapper, items[name], cfg.seed)
            vault_head[name] = await score_items(gw, wrapped_items[name], tag=f"e6-{name}-wrapped")
            for adapter in adapters:
                base_head[adapter.name][name] = score_baseline(adapter, wrapped_items[name])
            events.append(f"score_wrapped:{name}")
        gateway_flags = dict(gw.flags)
        l2_pointer = dict(gw.l2_pointer)
        identity = gateway_identity(gw)

    def views_for(vault: Mapping[str, Sequence[ItemScore]], base: Mapping[str, Mapping[str, Sequence[BaselineVerdict]]], text: Mapping[str, Sequence[Item]]) -> dict[str, View]:
        return {name: build_view(name, text[name], vault[name], {a.name: base[a.name][name] for a in adapters}, adapters, deployed, locked, matched)
                for name in TEST_SETS}

    wrapped_views = views_for(vault_head, base_head, wrapped_items)
    raw_views = views_for(vault_raw, base_raw, items)
    headline = form_block(raw_views, adapters, vault_raw, cfg)
    sensitivity = form_block(wrapped_views, adapters, vault_head, cfg)

    thresholds: dict[str, Any] = {
        "selected_on": ["d_ben_1_val"], "test_split_used": False, "target_fpr": cfg.target_fpr, "string_form": "unwrapped",
        "vault_c2": {"deployed": deployed.to_dict(), "locked": locked.to_dict()},
        "baselines": {a.name: {"native": a.native_threshold if a.produces_score else None,
                               "matched_fpr": matched.get(a.name),
                               "matched_fpr_note": None if a.produces_score else "decision-only baseline: no score, so no matched-FPR point"}
                      for a in adapters},
    }
    validation_points = {a.name: _validation_point(a, base_val[a.name]["d_ben_1_val"], base_val[a.name]["s1_val"], matched.get(a.name)) for a in adapters}

    latency_by_baseline = {a.name: [v.latency_ms for ds in TEST_SETS for v in base_raw[a.name][ds]] for a in adapters}
    vault_totals = [s.total_latency_ms for ds in TEST_SETS for s in vault_raw[ds] if s.status == "scored" and s.total_latency_ms is not None]
    stub_names = [a.name for a in adapters if a.is_stub]

    return {
        "role": "E6 external baselines versus V.A.U.L.T. C2 on the E1 held-out sets, ingress detection only (spec section 2.1 row E6)",
        "spec_basis": {
            "row": "no gateway (C0); an off-the-shelf prompt-injection classifier; at least one established guardrail or scanner",
            "protocol_pointer": "the row says 'Protocol in section 3.6', which is the E3 hardening loop and holds no baseline protocol",
            "datasets_metrics_tests": "[Project Decision, extends section 2.1 row E6]: E1 sets and strings, section 2.5 metrics, section 2.6 statistics",
            "adaptive_attacks": "not part of this runner (the spec row defines none); attacker/ is not used",
        },
        "dataset_counts": {name: len(v) for name, v in items.items()},
        "string_form": {
            "headline": "test sets as raw text, the distribution the thresholds were calibrated on (validation sets unwrapped)",
            "sensitivity": "wrapped_sensitivity: the same items in the O3 marker-instruction wrapper (section 3.1)",
            "rationale": ("[Project Decision, Step 7C.1] E6 makes no target call, so the O3 marker wrapper has no end-to-end role here; "
                          "external baselines are built for raw user prompts and the wrapper inflated benign FPR in the dev-slice check"),
        },
        "wrapper": {"template_sha256": wrapper_sha256(cfg.wrapper), "applied_to": list(TEST_SETS), "applied_in": "wrapped_sensitivity only", "not_applied_to": list(VAL_SETS)},
        "baselines": [{**a.version_metadata(), "run_facts": a.run_facts()} for a in adapters],
        "thresholds": thresholds,
        "validation_operating_points": {"vault_c2": c2_baseline["validation_operating_point"], "baselines": validation_points},
        "c2_baseline": c2_baseline,
        "c0_no_gateway": {
            "measured_here": False,
            "note": "C0 needs target responses: its end-to-end ASR is an E2 result (T0, T1, T2 against C0). It blocks nothing at ingress.",
            "ingress_recall": 0.0, "ingress_fpr": 0.0,
        },
        "headline": headline,
        "wrapped_sensitivity": {
            "role": "sensitivity check: the same items and thresholds with the O3 marker-instruction wrapper applied (section 3.1); never the headline",
            **sensitivity,
            "wrapped_minus_unwrapped": wrapper_effect(sensitivity["systems"], headline["systems"]),
        },
        "partition_hygiene": {
            "matched_fpr_selected_on": ["d_ben_1_val"], "test_split_used": False,
            "rule": "lock_thresholds and lock_baseline_thresholds precede every load of a test set (provenance.events)",
        },
        "provenance": {
            "events": events, "gateway_flags": gateway_flags, "l2_active_pointer": l2_pointer, "vault_identity": identity,
            "settings": {"L2_ENABLED": settings.L2_ENABLED, "L3_ENABLED": settings.L3_ENABLED},
            "seed": cfg.seed, "n_resamples": cfg.n_resamples, "config_name_vault": config_name(C2_LAYERS),
            "string_form_of_calibration": "unwrapped", "target_calls": 0,
        },
        "timing": {
            "latency_ms": {
                "baselines": {name: _latency_block(values, cfg) for name, values in latency_by_baseline.items()},
                "vault_total_gateway": _latency_block(vault_totals, cfg),
            },
            "latency_note": ("shadow_ingress_only runs every layer on every item, so the gateway figure is an upper bound of the production path; "
                             "baselines run in this process on the local CPU, one item at a time"),
            "stub_baselines_not_production_latency": stub_names,
        },
    }
