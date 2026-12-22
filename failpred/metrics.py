"""Evaluation maths: AUROC, bootstrap confidence intervals, selective execution.

Everything here is plain numpy so it can be unit-tested without torch or the
simulator. Convention used throughout the project: a *higher* signal value
means "more likely to fail", and ``failure`` is a 0/1 array with 1 = failed.
"""

from __future__ import annotations

import numpy as np


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Ranks starting at 1, with ties given the average of their ranks."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    is_new = np.concatenate(([True], sorted_x[1:] != sorted_x[:-1]))
    group = np.cumsum(is_new) - 1                 # index of the tie group of each sorted item
    counts = np.bincount(group)
    last_rank = np.cumsum(counts)                 # rank of the last member of each tie group
    avg_rank = last_rank - (counts - 1) / 2.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = avg_rank[group]
    return ranks


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` for detecting ``positive == 1``.

    Equal to the probability that a random positive has a higher score than a
    random negative, counting ties as one half (Mann-Whitney U / (n1 * n0)).
    Returns NaN when only one class is present.
    """
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive).astype(bool)
    n_pos = int(positive.sum())
    n_neg = int(positive.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata_average(score)
    u = ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation. NaN if either input is constant."""
    rx = rankdata_average(x)
    ry = rankdata_average(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def selective_success(score: np.ndarray, failure: np.ndarray, abstain_frac: float) -> float:
    """Success rate on the attempts kept after refusing the most uncertain ones.

    The ``abstain_frac`` share of attempts with the highest score is refused
    (``floor(abstain_frac * n)`` attempts; ties are broken by original order,
    which is arbitrary but fixed). Returns NaN if nothing is kept.
    """
    score = np.asarray(score, dtype=np.float64)
    failure = np.asarray(failure).astype(np.float64)
    n = len(score)
    n_drop = int(np.floor(abstain_frac * n))
    n_keep = n - n_drop
    if n_keep <= 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")  # ascending: most certain first
    kept = order[:n_keep]
    return float(1.0 - failure[kept].mean())


def risk_coverage_curve(score: np.ndarray, failure: np.ndarray, n_points: int = 41, max_frac: float = 0.8):
    """Success rate on the kept attempts as the abstention share goes 0 -> ``max_frac``.

    Returns (abstain_fracs, success_rates) as float arrays.
    """
    fracs = np.linspace(0.0, max_frac, n_points)
    succ = np.array([selective_success(score, failure, f) for f in fracs])
    return fracs, succ


def oracle_selective_success(failure: np.ndarray, abstain_frac: float) -> float:
    """Best possible success rate after refusing ``abstain_frac`` of attempts."""
    failure = np.asarray(failure).astype(np.float64)
    return selective_success(failure, failure, abstain_frac)


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) array of resampled row indices, deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(stat_fn, n: int, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
                 indices: np.ndarray | None = None) -> dict:
    """Percentile bootstrap confidence interval for ``stat_fn(idx)``.

    ``stat_fn`` receives an index array into the episodes and returns a float.
    Resamples where the statistic is undefined (NaN, for example a resample
    with only one outcome class) are dropped and counted in ``n_dropped``.
    """
    if indices is None:
        indices = bootstrap_indices(n, n_boot, seed)
    point = float(stat_fn(np.arange(n)))
    vals = np.array([stat_fn(idx) for idx in indices], dtype=np.float64)
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        lo = hi = float("nan")
    else:
        lo, hi = np.quantile(vals[ok], [alpha / 2, 1 - alpha / 2])
    return {
        "value": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(len(indices)),
        "n_dropped": int((~ok).sum()),
    }


def auroc_ci(score, positive, n_boot=2000, seed=0, indices=None) -> dict:
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive).astype(bool)
    return bootstrap_ci(lambda i: auroc(score[i], positive[i]), len(score), n_boot, seed, indices=indices)


def auroc_diff_ci(score_a, score_b, positive, n_boot=2000, seed=0, indices=None) -> dict:
    """Paired bootstrap CI for AUROC(score_a) - AUROC(score_b) on the same episodes."""
    score_a = np.asarray(score_a, dtype=np.float64)
    score_b = np.asarray(score_b, dtype=np.float64)
    positive = np.asarray(positive).astype(bool)
    return bootstrap_ci(
        lambda i: auroc(score_a[i], positive[i]) - auroc(score_b[i], positive[i]),
        len(positive), n_boot, seed, indices=indices,
    )


def mean_ci(x, n_boot=2000, seed=0, indices=None) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return bootstrap_ci(lambda i: float(x[i].mean()), len(x), n_boot, seed, indices=indices)


def choose_failure_definition(max_coverage: np.ndarray, success_threshold: float = 0.95,
                              ladder=(0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
                              min_rate: float = 0.10, max_rate: float = 0.90) -> dict:
    """Pick the failure label used for AUROC, by a rule fixed before any run.

    Default: an attempt fails if it never reaches the task's own success
    criterion (coverage of the target above ``success_threshold``).

    If that makes failures rarer than ``min_rate`` the task's own definition is
    kept (a lower threshold could only make failures rarer still) and the result
    is flagged as imbalanced.

    If failures are more common than ``max_rate`` the threshold is lowered along
    a fixed ladder and the *highest* rung is used at which the failure rate falls
    inside [min_rate, max_rate]: this keeps "success" as close as possible to the
    task's own definition while leaving both outcomes with enough attempts for a
    ranking metric to mean something. If no rung qualifies, the median of
    max coverage is used (a 50/50 split by construction).
    """
    max_coverage = np.asarray(max_coverage, dtype=np.float64)
    ladder = [float(x) for x in ladder]
    env_fail_rate = float((max_coverage <= success_threshold).mean())
    out = {
        "task_success_threshold": float(success_threshold),
        "task_failure_rate": env_fail_rate,
        "ladder": ladder,
        "min_rate": min_rate,
        "max_rate": max_rate,
    }
    if env_fail_rate <= max_rate:
        out.update(threshold=float(success_threshold), failure_rate=env_fail_rate,
                   kind="task_success", imbalanced=bool(env_fail_rate < min_rate))
        return out
    for thr in ladder:
        rate = float((max_coverage < thr).mean())
        if min_rate <= rate <= max_rate:
            out.update(threshold=thr, failure_rate=rate, kind="coverage_threshold", imbalanced=False)
            return out
    thr = float(np.median(max_coverage))
    rate = float((max_coverage < thr).mean())
    out.update(threshold=thr, failure_rate=rate, kind="coverage_median",
               imbalanced=bool(rate < min_rate or rate > max_rate))
    return out


def failure_labels(max_coverage: np.ndarray, definition: dict) -> np.ndarray:
    """0/1 failure labels under a definition returned by ``choose_failure_definition``."""
    max_coverage = np.asarray(max_coverage, dtype=np.float64)
    if definition["kind"] == "task_success":
        return (max_coverage <= definition["threshold"]).astype(np.int64)
    return (max_coverage < definition["threshold"]).astype(np.int64)
