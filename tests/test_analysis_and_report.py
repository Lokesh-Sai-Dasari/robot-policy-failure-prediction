"""End-to-end check of the analysis and report code on made-up rollouts.

The rollouts here are random numbers with a planted effect, so the test can
check that the pipeline finds it, and that both branches of the failure
definition produce a complete report.
"""

import json

import numpy as np
import pytest

from failpred import analysis, report
from failpred.config import smoke_config
from failpred.rollout import build_tasks
from failpred.signals import SIGNAL_ORDER
from run import jsonable


def synthetic_run(success_rate, seed=0):
    cfg = smoke_config()
    cfg.n_id_per_actor, cfg.n_ood_per_actor, cfg.n_boot = 150, 60, 50
    tasks, conditions = build_tasks(cfg)
    n = len(tasks)
    rng = np.random.default_rng(seed)
    success = rng.random(n) < success_rate
    max_cov = np.where(success, rng.uniform(0.951, 1.0, n), rng.uniform(0.0, 0.94, n))
    arr = {
        "cond": np.array([t["cond"] for t in tasks]),
        "actor": np.array([t["actor"] for t in tasks]),
        "seed": np.array([t["seed"] for t in tasks]),
        "success": success,
        "max_coverage": max_cov,
        "final_coverage": max_cov,
        "n_steps": np.where(success, 120, 300),
    }
    signals, notes = {}, {}
    for T in cfg.horizons_T:
        signals[T] = {name: rng.random(n) for name in SIGNAL_ORDER}
        signals[T]["disagreement"] = (1.0 - max_cov) + rng.normal(0, 0.3, n)   # planted: informative
        notes[T] = {name: 0 for name in SIGNAL_ORDER}
    return cfg, conditions, arr, signals, notes


def as_metrics(cfg, conditions, results, n_total):
    return jsonable({
        "meta": {"command": "python run.py --smoke", "finished_at": "test", "hardware": "test", "device": "cpu",
                 "gpu_peak_memory_gb": 0.0, "n_workers": 1, "n_rollouts_total": n_total, "config": cfg.to_dict(),
                 "overrides": {}, "versions": {"torch": "x"}, "timing_seconds": {"total": 1.0}},
        "data": {"n_episodes": 40, "n_frames": 5000},
        "demo_replay_check": {"n_episodes": 40, "max_abs_error_px": 0.1, "median_abs_error_px": 0.0,
                              "n_reaching_task_success": 2, "max_coverage_min": 0.86, "max_coverage_p05": 0.87,
                              "max_coverage_median": 0.9, "max_coverage_max": 0.97},
        "training": {"n_parameters": 10, "members": [
            {"member": 0, "seed": 1, "n_unique_train_episodes": 25, "n_heldout_episodes": 15,
             "final_train_l1": 0.1, "final_heldout_l1": float("nan"), "train_seconds": 1.0}]},
        "conditions": conditions,
        **results,
    })


@pytest.mark.parametrize("success_rate, expected_kind", [(0.4, "task_success"), (0.02, "coverage_threshold")])
def test_analysis_finds_planted_signal_and_report_renders(tmp_path, success_rate, expected_kind):
    cfg, conditions, arr, signals, notes = synthetic_run(success_rate)
    results = analysis.analyze(arr, signals, notes, conditions, cfg, human_level=0.87)
    assert results["failure_definition"]["kind"] == expected_kind

    t50 = results["failure_prediction"]["T50"]
    assert t50["disagreement"]["auroc"]["value"] > 0.65          # the planted signal is found
    assert 0.3 < t50["random"]["auroc"]["value"] < 0.7           # an uninformative one is not
    assert t50["disagreement"]["spearman_with_max_coverage"] < -0.3
    sel = results["selective_execution"]
    base = sel["base_success_rate"]
    assert sel["T50"]["disagreement"]["abstain_0.5"]["value"] > base
    assert sel["oracle"]["abstain_0.5"] >= sel["T50"]["disagreement"]["abstain_0.5"]["value"]
    assert [r["name"] for r in results["stress_test"]] == [c["name"] for c in conditions]

    metrics = as_metrics(cfg, conditions, results, len(arr["actor"]))
    json.dumps(metrics, allow_nan=False)                         # strict JSON: no NaN anywhere
    text = report.render_results(metrics)
    assert "## 1. Does early uncertainty predict failure?" in text and "SMOKE RUN" in text
    assert "nan" not in text.lower()
    figs = report.make_figures(metrics, arr["max_coverage"][arr["cond"] == "in_distribution"], tmp_path)
    assert all((tmp_path / f).stat().st_size > 1000 for f in figs) and len(figs) == 4
