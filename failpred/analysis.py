"""Turn recorded rollouts into every number that the report shows."""

from __future__ import annotations

import numpy as np

from . import metrics as M
from .config import SUCCESS_COVERAGE
from .signals import SIGNAL_ORDER

MIN_CLASS_FOR_AUROC = 10   # below this many failures or successes, AUROC is not reported


def _tkey(T: int) -> str:
    return f"T{T}"


def _auroc_or_none(score, failure, n_boot, seed, indices=None):
    failure = np.asarray(failure)
    n_fail = int(failure.sum())
    if min(n_fail, len(failure) - n_fail) < MIN_CLASS_FOR_AUROC:
        return None
    return M.auroc_ci(score, failure, n_boot=n_boot, seed=seed, indices=indices)


def analyze(arr: dict, signals: dict, sig_notes: dict, conditions: list[dict], cfg,
            human_level: float | None, log=lambda msg: None) -> dict:
    """``signals[T][name]`` is an (N,) array over all rollouts in ``arr``."""
    Ts = list(cfg.horizons_T)
    max_cov = arr["max_coverage"]
    cond = arr["cond"]
    id_mask = cond == "in_distribution"
    id_idx = np.flatnonzero(id_mask)
    n_id = len(id_idx)

    # ---------------- failure definition (decided on in-distribution rollouts only) ----------------
    base_ladder = (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
    if human_level is not None:
        ladder = [round(float(human_level), 3)] + [x for x in base_ladder if x < human_level]
    else:
        ladder = list(base_ladder)
    fdef = M.choose_failure_definition(max_cov[id_mask], SUCCESS_COVERAGE, ladder)
    fdef["human_level_threshold"] = None if human_level is None else round(float(human_level), 3)
    failure = M.failure_labels(max_cov, fdef)

    boot_id = M.bootstrap_indices(n_id, cfg.n_boot, cfg.seed + 11)
    out: dict = {"failure_definition": fdef}

    # ---------------- plain policy performance ----------------
    def performance(mask, indices=None, seed=0):
        idx = np.flatnonzero(mask)
        succ = arr["success"][idx].astype(float)
        return {
            "n": int(len(idx)),
            "task_success_rate": M.mean_ci(succ, cfg.n_boot, seed, indices=indices),
            "mean_max_coverage": M.mean_ci(max_cov[idx], cfg.n_boot, seed, indices=indices),
            "median_max_coverage": float(np.median(max_cov[idx])),
            "failure_rate_used": float(failure[idx].mean()),
            "n_failures_used": int(failure[idx].sum()),
            "mean_episode_steps": float(arr["n_steps"][idx].mean()),
        }

    perf = performance(id_mask, boot_id)
    perf["per_actor"] = []
    for a in range(cfg.ensemble_size):
        m = id_mask & (arr["actor"] == a)
        perf["per_actor"].append({
            "actor": a,
            "n": int(m.sum()),
            "task_success_rate": float(arr["success"][m].mean()) if m.any() else None,
            "mean_max_coverage": float(max_cov[m].mean()) if m.any() else None,
            "failure_rate_used": float(failure[m].mean()) if m.any() else None,
        })
    perf["frac_ended_before_T"] = {_tkey(T): float((arr["n_steps"][id_mask] < T).mean()) for T in Ts}
    perf["max_coverage_quantiles"] = {
        f"p{int(q * 100):02d}": float(np.quantile(max_cov[id_mask], q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    out["policy_performance"] = perf

    # ---------------- (1) failure prediction, in distribution ----------------
    log("[analysis] 1/4 failure prediction (AUROC) ...")
    f_id = failure[id_mask]
    pred: dict = {}
    diffs: dict = {}
    for T in Ts:
        tk = _tkey(T)
        pred[tk], diffs[tk] = {}, {}
        for name in SIGNAL_ORDER:
            s = signals[T][name][id_mask]
            entry = {
                "auroc": _auroc_or_none(s, f_id, cfg.n_boot, cfg.seed, boot_id),
                "spearman_with_max_coverage": M.spearman(s, max_cov[id_mask]),
                "per_actor_auroc": [],
                "n_undefined_filled": int(sig_notes[T][name]),
            }
            for a in range(cfg.ensemble_size):
                m = arr["actor"][id_mask] == a
                ok = m.any() and min(f_id[m].sum(), (1 - f_id[m]).sum()) >= MIN_CLASS_FOR_AUROC
                entry["per_actor_auroc"].append(M.auroc(s[m], f_id[m]) if ok else None)
            pred[tk][name] = entry
            if name != "disagreement" and entry["auroc"] is not None:
                diffs[tk][name] = M.auroc_diff_ci(signals[T]["disagreement"][id_mask], s, f_id,
                                                  cfg.n_boot, cfg.seed, boot_id)
    out["failure_prediction"] = pred
    out["auroc_disagreement_minus_other"] = diffs

    # ---------------- (2) selective execution ----------------
    log("[analysis] 2/4 selective execution ...")
    sel: dict = {
        "base_success_rate": float(1.0 - f_id.mean()),
        "oracle": {f"abstain_{f:g}": M.oracle_selective_success(f_id, f) for f in cfg.abstain_fracs},
        "curves": {},
    }
    for T in Ts:
        tk = _tkey(T)
        sel[tk] = {}
        sel["curves"][tk] = {}
        for name in SIGNAL_ORDER:
            s = signals[T][name][id_mask]
            sel[tk][name] = {}
            for f in cfg.abstain_fracs:
                sel[tk][name][f"abstain_{f:g}"] = M.bootstrap_ci(
                    lambda i, s=s, f=f: M.selective_success(s[i], f_id[i], f), n_id, cfg.n_boot,
                    cfg.seed, indices=boot_id)
            fr, sr = M.risk_coverage_curve(s, f_id)
            sel["curves"][tk][name] = {"abstain_frac": fr.tolist(), "success_rate": sr.tolist()}
    fr, sr = M.risk_coverage_curve(f_id.astype(float), f_id)
    sel["curves"]["oracle"] = {"abstain_frac": fr.tolist(), "success_rate": sr.tolist()}
    out["selective_execution"] = sel

    # ---------------- sensitivity to where "failure" is drawn ----------------
    log("[analysis] 3/4 sensitivity to the failure threshold ...")
    thresholds = [SUCCESS_COVERAGE]
    if human_level is not None:
        thresholds.append(round(float(human_level), 3))
    thresholds += [t for t in cfg.sensitivity_thresholds if t not in thresholds]
    if fdef["threshold"] not in thresholds:
        thresholds.append(fdef["threshold"])
    thresholds = sorted(set(thresholds), reverse=True)
    sens = []
    for thr in thresholds:
        fl = (max_cov[id_mask] <= thr) if thr == SUCCESS_COVERAGE else (max_cov[id_mask] < thr)
        row = {"threshold": float(thr), "failure_rate": float(fl.mean()), "n_failures": int(fl.sum()),
               "is_used": bool(thr == fdef["threshold"]), "auroc": {}}
        ok = min(fl.sum(), (~fl).sum()) >= MIN_CLASS_FOR_AUROC
        for T in Ts:
            row["auroc"][_tkey(T)] = {
                name: (M.auroc(signals[T][name][id_mask], fl) if ok else None) for name in SIGNAL_ORDER}
        sens.append(row)
    out["sensitivity_failure_threshold"] = sens

    # ---------------- (3) out-of-distribution stress test ----------------
    ood = []
    for c_i, c in enumerate(conditions):
        mask = cond == c["name"]
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        log(f"[analysis] 4/4 stress test: {c['name']} ({c_i + 1}/{len(conditions)}) ...")
        boot_c = boot_id if c["name"] == "in_distribution" else M.bootstrap_indices(
            len(idx), cfg.n_boot, cfg.seed + 100 + c_i)
        row = {"name": c["name"], "family": c["family"], "strength": c["strength"]}
        row.update(performance(mask, boot_c))
        f_c = failure[idx]
        both = np.concatenate([id_idx, idx])
        is_ood = np.concatenate([np.zeros(n_id), np.ones(len(idx))])
        boot_both = M.bootstrap_indices(len(both), cfg.n_boot, cfg.seed + 500 + c_i)
        for T in Ts:
            tk = _tkey(T)
            d = signals[T]["disagreement"]
            k = signals[T]["knn_distance"]
            row[tk] = {
                "mean_disagreement_px": M.mean_ci(d[idx], cfg.n_boot, cfg.seed, indices=boot_c),
                "mean_knn_distance_px": M.mean_ci(k[idx], cfg.n_boot, cfg.seed, indices=boot_c),
                "disagreement_ratio_to_in_distribution": float(d[idx].mean() / d[id_idx].mean()),
                "failure_auroc": {
                    name: (pred[tk][name]["auroc"] if c["name"] == "in_distribution" else
                           _auroc_or_none(signals[T][name][idx], f_c, cfg.n_boot, cfg.seed, boot_c))
                    for name in SIGNAL_ORDER},
            }
            if c["name"] != "in_distribution":
                row[tk]["shift_detection_auroc"] = {
                    name: M.auroc_ci(signals[T][name][both], is_ood, cfg.n_boot, cfg.seed, boot_both)
                    for name in ("disagreement", "knn_distance")}
        ood.append(row)
    out["stress_test"] = ood
    return out
