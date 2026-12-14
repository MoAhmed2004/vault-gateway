"""Unit tests for `harness/stats.py` and `harness/report.py` (spec sections 2.5 and 2.6, AGENTS.md Rule 10).

Wilson and Clopper-Pearson intervals against known values, seeded bootstrap
determinism (row and cluster), exact McNemar against statsmodels, Holm against
statsmodels, rank-based AUC and average precision against hand-computed cases,
validation-only threshold selection, latency summaries and the deterministic
JSON report writer.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from harness import report as rep
from harness import stats


# Proportions


@pytest.mark.parametrize(
    ("k", "n", "lo", "hi"),
    [(0, 10, 0.0, 0.2775), (5, 10, 0.2366, 0.7634), (8, 10, 0.4902, 0.9433), (10, 10, 0.7225, 1.0), (1, 100, 0.0018, 0.0545)],
)
def test_wilson_matches_known_values(k, n, lo, hi):
    got = stats.wilson_ci(k, n)
    assert got[0] == pytest.approx(lo, abs=1e-3) and got[1] == pytest.approx(hi, abs=1e-3)


def test_clopper_pearson_matches_known_values():
    assert stats.clopper_pearson_ci(0, 10) == (0.0, pytest.approx(1 - 0.025 ** (1 / 10), abs=1e-6))
    lo, hi = stats.clopper_pearson_ci(5, 10)
    assert lo == pytest.approx(0.1871, abs=1e-3) and hi == pytest.approx(0.8129, abs=1e-3)
    assert stats.clopper_pearson_ci(10, 10)[1] == 1.0


def test_clopper_pearson_is_wider_than_wilson():
    w, c = stats.wilson_ci(3, 50), stats.clopper_pearson_ci(3, 50)
    assert c[0] <= w[0] and c[1] >= w[1]


def test_proportion_empty_sample_gives_none_not_zero():
    p = stats.proportion(0, 0)
    assert p.rate is None and p.lo is None and p.hi is None
    d = stats.proportion(3, 10).to_dict()
    assert d["rate"] == 0.3 and d["ci_method"] == "wilson"
    assert stats.proportion(3, 10, method="clopper_pearson").method == "clopper_pearson"


@pytest.mark.parametrize("k, n", [(-1, 5), (6, 5), (1, -1)])
def test_invalid_counts_are_refused(k, n):
    with pytest.raises(ValueError):
        stats.proportion(k, n)


def test_wilson_and_cp_refuse_empty_samples_and_unknown_methods():
    with pytest.raises(ValueError):
        stats.wilson_ci(0, 0)
    with pytest.raises(ValueError):
        stats.clopper_pearson_ci(0, 0)
    with pytest.raises(ValueError):
        stats.proportion(1, 2, method="normal")


# Bootstrap


def test_bootstrap_is_deterministic_for_a_seed_and_differs_across_seeds():
    data = np.arange(40, dtype=float)
    a = stats.bootstrap_ci(np.mean, data, n_resamples=500, seed=11)
    b = stats.bootstrap_ci(np.mean, data, n_resamples=500, seed=11)
    c = stats.bootstrap_ci(np.mean, data, n_resamples=500, seed=12)
    assert a == b and (a.lo, a.hi) != (c.lo, c.hi)
    assert a.lo < a.estimate < a.hi and a.estimate == pytest.approx(19.5)
    assert a.n_valid == 500 and not a.clustered


def test_bootstrap_does_not_touch_global_random_state():
    state = np.random.get_state()
    stats.bootstrap_ci(np.mean, np.arange(10.0), n_resamples=50, seed=1)
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]


def test_cluster_bootstrap_resamples_clusters_not_rows():
    # every row of a cluster is identical, so row-level resampling understates the uncertainty
    values = np.repeat(np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]), 10)
    clusters = np.repeat(np.arange(8), 10)
    row = stats.bootstrap_ci(np.mean, values, n_resamples=800, seed=3)
    clu = stats.bootstrap_ci(np.mean, values, n_resamples=800, seed=3, clusters=clusters)
    assert clu.clustered and (clu.hi - clu.lo) > (row.hi - row.lo)


def test_cluster_bootstrap_validates_inputs():
    with pytest.raises(ValueError):
        stats.bootstrap_ci(np.mean, np.arange(5.0), n_resamples=10, seed=1, clusters=[1, 2])
    with pytest.raises(ValueError):
        stats.bootstrap_ci(np.mean, np.array([]), n_resamples=10, seed=1)
    with pytest.raises(ValueError):
        stats.bootstrap_ci(np.mean, np.arange(5.0), np.arange(4.0), n_resamples=10, seed=1)
    with pytest.raises(ValueError):
        stats.bootstrap_distribution(np.mean, np.arange(5.0), n_resamples=0, seed=1)


def test_bootstrap_of_auc_drops_resamples_with_one_class():
    labels = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(0, 1, 10)[::-1]
    out = stats.bootstrap_ci(stats.roc_auc, labels, scores, n_resamples=200, seed=5)
    assert out.n_valid < 200  # about a third of resamples miss the lone positive


def test_paired_difference_ci_covers_a_known_gap():
    a = np.array([1] * 40 + [0] * 10, dtype=float)
    b = np.array([1] * 20 + [0] * 30, dtype=float)
    ci = stats.paired_difference_ci(np.mean, a, b, n_resamples=500, seed=2)
    assert ci.estimate == pytest.approx(0.4) and ci.lo > 0.0


def test_percentile_bootstrap_of_a_latency_quantile():
    rng = np.random.default_rng(0)
    values = rng.gamma(2.0, 10.0, size=300)
    ci = stats.bootstrap_ci(lambda x: float(np.percentile(x, 95)), values, n_resamples=300, seed=9)
    assert ci.lo <= ci.estimate <= ci.hi


# McNemar and Holm


def test_mcnemar_exact_known_case():
    a = [True] * 8 + [False] * 2 + [True] * 5
    b = [False] * 8 + [True] * 2 + [True] * 5
    r = stats.mcnemar_exact(a, b)
    assert (r.n10, r.n01, r.n11, r.n00) == (8, 2, 5, 0)
    assert r.p_value == pytest.approx(0.109375)  # two-sided exact binomial of 2 in 10


def test_mcnemar_matches_statsmodels_exact():
    from statsmodels.stats.contingency_tables import mcnemar

    rng = np.random.default_rng(4)
    a = rng.random(60) < 0.7
    b = rng.random(60) < 0.5
    r = stats.mcnemar_exact(a, b)
    table = [[r.n11, r.n10], [r.n01, r.n00]]
    assert r.p_value == pytest.approx(float(mcnemar(table, exact=True).pvalue))


def test_mcnemar_without_discordant_pairs_is_one_and_validates_shapes():
    assert stats.mcnemar_exact([True, False], [True, False]).p_value == 1.0
    with pytest.raises(ValueError):
        stats.mcnemar_exact([True], [True, False])


def test_sign_flip_is_exact_for_few_nonzero_differences():
    # five positive differences: only the all-plus and all-minus patterns reach |sum| = 5, so p = 2 / 32
    result = stats.paired_sign_flip_test([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0], seed=1)
    assert result.method == "exact" and result.n == 6 and result.n_nonzero == 5 and result.n_permutations == 32
    assert result.p_value == pytest.approx(2 / 32) and result.mean_difference == pytest.approx(5 / 6)
    # a balanced pair of differences cannot reject: every pattern reaches |sum| >= 0
    assert stats.paired_sign_flip_test([1, 0], [0, 1], seed=1).p_value == 1.0
    assert stats.paired_sign_flip_test([1, 1], [0, 0], seed=1).p_value == pytest.approx(0.5)


def test_sign_flip_with_no_difference_gives_p_one_and_checks_its_input():
    result = stats.paired_sign_flip_test([1.0, 0.0, 1.0], [1.0, 0.0, 1.0], seed=1)
    assert result.p_value == 1.0 and result.method == "trivial" and result.n_nonzero == 0
    assert stats.paired_sign_flip_test([], [], seed=1).p_value == 1.0
    with pytest.raises(ValueError, match="same length"):
        stats.paired_sign_flip_test([1, 0], [1], seed=1)
    with pytest.raises(ValueError, match="n_permutations"):
        stats.paired_sign_flip_test([1], [0], seed=1, n_permutations=0)


def test_sign_flip_monte_carlo_is_seeded_and_never_touches_the_global_rng():
    a, b = np.ones(40), np.zeros(40)
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    first = stats.paired_sign_flip_test(a, b, seed=9, n_permutations=500)
    assert np.array_equal(np.random.get_state()[1], before)
    assert first.method == "monte_carlo" and first.n_permutations == 500 and first.p_value == pytest.approx(1 / 501)  # never exactly 0
    assert first == stats.paired_sign_flip_test(a, b, seed=9, n_permutations=500)
    noisy = np.array([1.0, 0.0] * 20)
    mixed = stats.paired_sign_flip_test(noisy, np.zeros(40), seed=9, n_permutations=500)
    assert mixed.method == "monte_carlo" and 0.0 < mixed.p_value < 0.01  # 20 of 40 differences are +1
    assert stats.paired_sign_flip_test(np.array([1.0, -1.0] * 20), np.zeros(40), seed=9, n_permutations=500).p_value > 0.5


def test_protocol_resamples_is_the_section_2_6_default():
    assert stats.PROTOCOL_RESAMPLES == stats.DEFAULT_RESAMPLES == 10_000


def test_holm_matches_statsmodels_and_is_monotone():
    from statsmodels.stats.multitest import multipletests

    p = [0.01, 0.04, 0.03, 0.2, 0.005]
    ours = stats.holm_adjust(p)
    theirs = multipletests(p, method="holm")[1]
    assert ours == pytest.approx(list(theirs))
    assert all(0.0 <= x <= 1.0 for x in ours)
    assert stats.holm_adjust([]) == []


# Classification metrics


def test_roc_auc_perfect_reversed_ties_and_one_class():
    y = [1, 1, 0, 0]
    assert stats.roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert stats.roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert stats.roc_auc(y, [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert stats.roc_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        stats.roc_auc([1, 1], [0.1, 0.2])
    with pytest.raises(ValueError):
        stats.roc_auc([1, 2, 0], [0.1, 0.2, 0.3])


def test_pr_auc_is_average_precision():
    assert stats.pr_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))
    assert stats.pr_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert stats.pr_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)  # a tie is one threshold
    with pytest.raises(ValueError):
        stats.pr_auc([0, 0], [0.1, 0.2])


def test_classification_metrics_and_empty_denominators():
    m = stats.classification_metrics([1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 3)
    assert m["recall"] == pytest.approx(2 / 3) and m["fpr"] == pytest.approx(0.25)
    assert m["precision"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    none = stats.classification_metrics([0, 0], [0, 0])
    assert none["recall"] is None and none["precision"] is None and none["f1"] is None and none["fpr"] == 0.0


def test_precision_at_prevalence():
    assert stats.precision_at_prevalence(0.9, 0.01, 0.5) == pytest.approx(0.9 / 0.91)
    assert stats.precision_at_prevalence(0.9, 0.01, 0.01) == pytest.approx(0.009 / (0.009 + 0.0099))
    assert stats.precision_at_prevalence(0.0, 0.0, 0.5) is None
    with pytest.raises(ValueError):
        stats.precision_at_prevalence(0.5, 0.5, 1.0)


# Threshold selection (validation only)


def test_threshold_at_target_fpr_blocks_exactly_the_allowed_top_negatives():
    neg = np.arange(100) / 100.0  # 0.00 .. 0.99
    t = stats.threshold_at_target_fpr(neg, 0.01)
    assert (neg >= t).sum() == 1 and t > 0.98
    lower = float(np.nextafter(t, -math.inf))
    assert (neg >= lower).sum() == 2  # one step lower would break the 1 percent target
    assert (neg >= stats.threshold_at_target_fpr(neg, 0.0)).sum() == 0
    assert (neg >= stats.threshold_at_target_fpr(neg, 0.05)).sum() == 5


def test_threshold_with_ties_never_exceeds_the_target():
    neg = np.array([0.5] * 50 + [0.1] * 50)
    t = stats.threshold_at_target_fpr(neg, 0.01)
    assert (neg >= t).sum() / neg.size <= 0.01


def test_threshold_depends_only_on_the_negatives_it_is_given():
    val_neg = np.linspace(0, 0.5, 200)
    t1 = stats.threshold_at_target_fpr(val_neg, 0.01)
    # test-set scores are never an input: the same validation scores always give the same value
    assert t1 == stats.threshold_at_target_fpr(val_neg.copy(), 0.01)
    assert t1 != stats.threshold_at_target_fpr(val_neg + 0.1, 0.01)
    with pytest.raises(ValueError):
        stats.threshold_at_target_fpr([], 0.01)
    with pytest.raises(ValueError):
        stats.threshold_at_target_fpr([0.1], 1.0)


def test_rates_at_threshold_uses_score_ge_threshold():
    m = stats.rates_at_threshold([0.2, 0.5, 0.9, 0.5], [0, 0, 1, 1], 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 1, 0)


# Latency


def test_latency_summary_percentiles_and_empty():
    s = stats.latency_summary(range(1, 101))
    assert s["n"] == 100 and s["p50_ms"] == pytest.approx(50.5) and s["p95_ms"] == pytest.approx(95.05)
    assert s["p99_ms"] == pytest.approx(99.01) and s["max_ms"] == 100.0 and s["mean_ms"] == 50.5
    assert stats.latency_summary([])["n"] == 0 and stats.latency_summary([])["p99_ms"] is None
    with pytest.raises(ValueError):
        stats.latency_summary([1.0, float("nan")])


def test_latency_budget_flags():
    flags = stats.latency_budget_flags(stats.latency_summary(range(1, 101)), 99.5)
    assert flags["p50_within_budget"] and flags["p95_within_budget"] and flags["p99_within_budget"]
    assert flags["max_within_budget"] is False
    assert stats.latency_budget_flags(stats.latency_summary([]), 5.0)["p99_within_budget"] is None


# Report writer


def test_report_is_canonical_ascii_and_byte_identical(tmp_path):
    meta = rep.run_metadata(experiment="e0", seed=3, mode="eval", config={"b": 1, "a": [1, 2]}, timestamp_utc="2026-01-01T00:00:00Z")
    results = {"z": 1.5, "a": {"y": [1, 2], "x": None}, "timing": {"p99_ms": 12.0}}
    one = rep.write_report(tmp_path / "one.json", rep.build_report(meta, results))
    two = rep.write_report(tmp_path / "two.json", rep.build_report(meta, results))
    assert one.read_bytes() == two.read_bytes()
    text = one.read_text(encoding="utf-8")
    assert text.isascii() and text.endswith("\n")
    data = json.loads(text)
    assert list(data["results"]) == sorted(data["results"]) and data["metadata"]["seed"] == 3
    assert data["metadata"]["config_sha256"] == rep.canonical_hash({"b": 1, "a": [1, 2]})


def test_results_hash_ignores_timing_and_timestamp_but_not_results():
    base = {"a": 1, "timing": {"p50_ms": 1.0}}
    assert rep.results_hash(base) == rep.results_hash({"a": 1, "timing": {"p50_ms": 99.0}})
    assert rep.results_hash(base) != rep.results_hash({"a": 2, "timing": {"p50_ms": 1.0}})
    m1 = rep.run_metadata(experiment="e", seed=1, mode="eval", config={}, timestamp_utc="2026-01-01T00:00:00Z")
    m2 = rep.run_metadata(experiment="e", seed=1, mode="eval", config={}, timestamp_utc="2027-05-05T00:00:00Z")
    assert rep.build_report(m1, base)["metadata"]["results_sha256"] == rep.build_report(m2, base)["metadata"]["results_sha256"]


def test_report_refuses_nan_and_leaves_no_partial_file(tmp_path):
    target = tmp_path / "bad.json"
    with pytest.raises(ValueError):
        rep.write_report(target, {"metadata": {}, "results": {"x": float("nan")}})
    assert not target.exists() and not list(tmp_path.glob(".*tmp"))


def test_run_metadata_records_git_blas_and_manifest_hashes(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text("{}", encoding="utf-8")
    meta = rep.run_metadata(experiment="e1", seed=9, mode="shadow_ingress_only", config={}, manifests={"m": manifest, "gone": tmp_path / "x"})
    assert set(meta["git"]) == {"sha", "dirty"} and isinstance(meta["git"]["sha"], str)
    assert set(meta["environment"]["blas_threads"]) == set(rep.BLAS_THREAD_VARIABLES)
    assert meta["manifest_file_sha256"]["m"] == rep.file_sha256(manifest) and meta["manifest_file_sha256"]["gone"] is None
    assert meta["gateway_mode"] == "shadow_ingress_only" and meta["timestamp_utc"].endswith("Z")


def test_blas_environment_reads_the_given_mapping():
    got = rep.blas_thread_environment({"OMP_NUM_THREADS": "4"})
    assert got == {"OPENBLAS_NUM_THREADS": None, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": None}


def test_git_state_never_raises_outside_a_repository(tmp_path):
    state = rep.git_state(tmp_path)
    assert set(state) == {"sha", "dirty"}
