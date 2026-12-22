import numpy as np
import pytest

from failpred import metrics as M


def brute_auroc(score, positive):
    pos = [s for s, p in zip(score, positive) if p]
    neg = [s for s, p in zip(score, positive) if not p]
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def test_rank_ties_get_average_rank():
    assert M.rankdata_average(np.array([10.0, 20.0, 10.0, 30.0])).tolist() == [1.5, 3.0, 1.5, 4.0]
    assert M.rankdata_average(np.array([5.0, 5.0, 5.0])).tolist() == [2.0, 2.0, 2.0]


def test_auroc_known_values():
    y = np.array([0, 0, 1, 1])
    assert M.auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert M.auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert M.auroc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    # textbook example: one of the four positive/negative pairs is ordered wrongly
    assert M.auroc(np.array([0.1, 0.4, 0.35, 0.8]), y) == pytest.approx(0.75)


def test_auroc_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        score = rng.integers(0, 6, size=40).astype(float)
        y = rng.integers(0, 2, size=40)
        if y.min() == y.max():
            continue
        assert M.auroc(score, y) == pytest.approx(brute_auroc(score, y))


def test_auroc_single_class_is_nan():
    assert np.isnan(M.auroc(np.array([1.0, 2.0]), np.array([1, 1])))


def test_spearman():
    x = np.arange(10.0)
    assert M.spearman(x, x ** 3) == pytest.approx(1.0)
    assert M.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(M.spearman(x, np.ones(10)))


def test_selective_success():
    # failures carry the four highest scores
    score = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    failure = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    assert M.selective_success(score, failure, 0.0) == pytest.approx(0.6)
    assert M.selective_success(score, failure, 0.2) == pytest.approx(6 / 8)
    assert M.selective_success(score, failure, 0.5) == pytest.approx(1.0)
    # an uninformative (reversed) score makes things worse
    assert M.selective_success(-score, failure, 0.5) == pytest.approx(1 / 5)
    assert M.oracle_selective_success(failure, 0.2) == pytest.approx(6 / 8)


def test_risk_coverage_curve_starts_at_base_rate():
    rng = np.random.default_rng(1)
    failure = rng.integers(0, 2, size=200)
    fr, sr = M.risk_coverage_curve(rng.random(200), failure)
    assert fr[0] == 0.0 and sr[0] == pytest.approx(1 - failure.mean())
    assert len(fr) == len(sr)


def test_bootstrap_ci_is_deterministic_and_brackets_the_value():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=300)
    score = y + rng.normal(0, 1.0, size=300)
    a = M.auroc_ci(score, y, n_boot=300, seed=7)
    b = M.auroc_ci(score, y, n_boot=300, seed=7)
    assert a == b
    assert a["ci_low"] < a["value"] < a["ci_high"]
    assert a["value"] == pytest.approx(M.auroc(score, y))
    assert 0.6 < a["value"] < 0.9


def test_paired_difference_of_a_signal_with_itself_is_zero():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=100)
    s = rng.random(100)
    d = M.auroc_diff_ci(s, s, y, n_boot=50, seed=0)
    assert d["value"] == 0.0 and d["ci_low"] == 0.0 and d["ci_high"] == 0.0


def test_failure_definition_keeps_task_criterion_when_balanced():
    cov = np.concatenate([np.full(40, 0.97), np.full(60, 0.30)])
    d = M.choose_failure_definition(cov, 0.95, ladder=(0.87, 0.8, 0.5))
    assert d["kind"] == "task_success" and d["threshold"] == 0.95
    assert d["failure_rate"] == pytest.approx(0.6)
    assert M.failure_labels(cov, d).sum() == 60


def test_failure_definition_falls_back_when_success_is_rare():
    # 2% task success: use the highest rung that leaves both outcomes >= 10%
    cov = np.concatenate([np.full(2, 0.97), np.full(28, 0.90), np.full(70, 0.20)])
    d = M.choose_failure_definition(cov, 0.95, ladder=(0.87, 0.8, 0.5))
    assert d["kind"] == "coverage_threshold" and d["threshold"] == 0.87
    assert d["task_failure_rate"] == pytest.approx(0.98)
    assert d["failure_rate"] == pytest.approx(0.70)
    assert M.failure_labels(cov, d).sum() == 70


def test_failure_definition_median_when_no_rung_fits():
    cov = np.linspace(0.0, 0.05, 100)
    d = M.choose_failure_definition(cov, 0.95, ladder=(0.87, 0.8, 0.5))
    assert d["kind"] == "coverage_median"
    assert d["failure_rate"] == pytest.approx(0.5)
