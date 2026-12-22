"""Can a learned robot policy tell when it is about to fail?

    python run.py --smoke    # a few minutes on a laptop CPU; proves the pipeline runs
    python run.py --full     # the real experiment; writes out/metrics.json, out/RESULTS.md, figures

See README.md for what the experiment does.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from failpred.env import setup_headless

setup_headless()  # must run before pygame / matplotlib are imported anywhere


def log(msg: str) -> None:
    print(msg, flush=True)


def available_cpus() -> int:
    """CPU cores this process may really use (respects affinity and container limits)."""
    n = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        n = min(n, len(os.sched_getaffinity(0)))
    try:  # cgroup v2 quota, e.g. "2400000 100000" = 24 cores
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except Exception:
        pass
    return max(1, n)


def hardware_string(device) -> str:
    import torch

    parts = [f"{platform.system()} {platform.release()}", f"{available_cpus()} usable CPU cores",
             f"Python {platform.python_version()}"]
    try:
        gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        parts.append(f"{gb:.0f} GB RAM")
    except Exception:
        pass
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        parts.append(f"GPU {p.name} ({p.total_memory / 2**30:.0f} GB)")
    else:
        parts.append("no GPU used (CPU training)")
    return ", ".join(parts)


def jsonable(x):
    """numpy -> plain Python; NaN / inf -> null so the file is strict JSON."""
    import numpy as np

    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if np.isfinite(x) else None
    return x


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true", help="tiny end-to-end pass (CPU, minutes); not a result")
    g.add_argument("--full", action="store_true", help="the real run")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="rollout processes (default: one per usable core)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--train-steps", type=int, default=None, help="override gradient steps per member")
    ap.add_argument("--ensemble-size", type=int, default=None)
    ap.add_argument("--n-id-per-actor", type=int, default=None)
    ap.add_argument("--n-ood-per-actor", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    import numpy as np
    import torch

    from failpred import analysis, report
    from failpred.config import DATASET_ID, DATASET_REVISION, full_config, smoke_config
    from failpred.data import build_windows, download_dataset, load_demos
    from failpred.env import make_env
    from failpred.policy import ChunkPolicy, arch_from_config, save_ensemble, train_ensemble
    from failpred.replay import replay_demos
    from failpred.rollout import build_tasks, run_rollouts, stack_records
    from failpred.signals import SIGNAL_ORDER, knn_distance_per_step, window_signals

    cfg = smoke_config() if args.smoke else full_config()
    overrides = {}
    for arg, field in (("seed", "seed"), ("workers", "n_workers"), ("out_dir", "out_dir"),
                       ("train_steps", "train_steps"), ("ensemble_size", "ensemble_size"),
                       ("n_id_per_actor", "n_id_per_actor"), ("n_ood_per_actor", "n_ood_per_actor")):
        v = getattr(args, arg)
        if v is not None:
            setattr(cfg, field, v)
            overrides[field] = v
    cfg.log_every = max(1, min(cfg.log_every, cfg.train_steps))
    if cfg.ensemble_size < 2:
        raise SystemExit("ensemble disagreement needs at least 2 members (--ensemble-size >= 2)")
    n_workers = cfg.n_workers if cfg.n_workers > 0 else min(32, available_cpus())

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    timing: dict = {}

    hw = hardware_string(device)
    log(f"=== robot-policy-failure-prediction: {cfg.mode} run ===")
    log(f"hardware: {hw}")
    log(f"device for training: {device}; rollout workers: {n_workers}")
    if overrides:
        log(f"command-line overrides: {overrides}")

    # ------------------------------------------------------------------ data
    t0 = time.time()
    log(f"[data] downloading {DATASET_ID}@{DATASET_REVISION[:12]} ...")
    parquet = download_dataset(cfg.data_dir)
    episodes = load_demos(parquet, cfg.max_demo_episodes)
    windows = build_windows(episodes, cfg.n_obs_steps, cfg.horizon)
    n_frames = int(len(windows["obs"]))
    log(f"[data] {len(episodes)} human demonstration episodes, {n_frames} frames")
    timing["data"] = time.time() - t0

    # ------------------------------------------------ simulator / data check
    t0 = time.time()
    log("[check] replaying the demonstrations in the simulator ...")
    env = make_env()
    replay = replay_demos(env, episodes)
    env.close()
    log(f"[check] worst state mismatch {replay['max_abs_error_px']:.3f} px; "
        f"{replay['n_reaching_task_success']}/{replay['n_episodes']} demos reach the task's 95% criterion; "
        f"demo best coverage min/p05/median/max = {replay['max_coverage_min']:.3f}/"
        f"{replay['max_coverage_p05']:.3f}/{replay['max_coverage_median']:.3f}/{replay['max_coverage_max']:.3f}")
    if replay["max_abs_error_px"] > 5.0:
        log("[check] WARNING: the simulator does not reproduce the recorded demonstrations; "
            "results below would not be trustworthy.")
    timing["demo_replay_check"] = time.time() - t0

    # ------------------------------------------------------------- training
    t0 = time.time()
    states, train_info = train_ensemble(windows, len(episodes), cfg, device, log)
    model_path = str(out_dir / "models" / "ensemble.pt")
    arch = arch_from_config(cfg)
    save_ensemble(model_path, states, arch)
    n_params = sum(p.numel() for p in ChunkPolicy(**arch).parameters())
    timing["training"] = time.time() - t0
    log(f"[train] done in {timing['training']:.0f}s; {n_params:,} parameters per member")

    # ------------------------------------------------------------- rollouts
    t0 = time.time()
    tasks, conditions = build_tasks(cfg)
    t_record = max(cfg.horizons_T)
    log(f"[rollout] {len(tasks)} episodes over {len(conditions)} conditions on {n_workers} processes")
    records = run_rollouts(tasks, model_path, cfg.n_exec, cfg.n_obs_steps, t_record, n_workers, log)
    arr = stack_records(records)
    timing["rollouts"] = time.time() - t0
    for c in conditions:
        mk = arr["cond"] == c["name"]
        log(f"[rollout] {c['name']:>20s}: n={int(mk.sum()):5d}  task success {arr['success'][mk].mean():6.1%}  "
            f"mean best coverage {arr['max_coverage'][mk].mean():.3f}")

    # -------------------------------------------------------------- signals
    t0 = time.time()
    log("[signals] nearest-neighbour distances to the training states ...")
    knn = knn_distance_per_step(arr["obs_seen"], windows["states"], cfg.knn_k, device=device)
    signals, sig_notes = {}, {}
    for T in cfg.horizons_T:
        signals[T], sig_notes[T] = window_signals(arr, knn, T, cfg.seed)
    timing["signals"] = time.time() - t0
    gpu_peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    if device.type == "cuda":
        log(f"[signals] peak GPU memory so far {gpu_peak_gb:.2f} GB")

    # ------------------------------------------------------------- analysis
    t0 = time.time()
    log(f"[analysis] bootstrap confidence intervals ({cfg.n_boot} resamples) ...")
    results = analysis.analyze(arr, signals, sig_notes, conditions, cfg, human_level=replay["max_coverage_p05"],
                               log=log)
    timing["analysis"] = time.time() - t0
    fd = results["failure_definition"]
    log(f"[analysis] failure definition: {fd['kind']}, threshold {fd['threshold']:.3g}, "
        f"failure rate {fd['failure_rate']:.1%} (task-criterion failure rate {fd['task_failure_rate']:.1%})")

    # ---------------------------------------------------------------- write
    versions = {"torch": torch.__version__, "numpy": np.__version__}
    for mod in ("gymnasium", "gym_pusht", "pymunk", "pandas", "huggingface_hub", "matplotlib"):
        try:
            from importlib.metadata import version

            versions[mod] = version(mod.replace("_", "-"))
        except Exception:
            versions[mod] = "unknown"
    timing["total"] = time.time() - t_start
    metrics = {
        "meta": {
            "command": "python " + " ".join(sys.argv),
            "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "hardware": hw,
            "device": str(device),
            "gpu_peak_memory_gb": gpu_peak_gb,
            "n_workers": n_workers,
            "n_rollouts_total": len(tasks),
            "config": cfg.to_dict(),
            "overrides": overrides,
            "versions": versions,
            "timing_seconds": timing,
        },
        "data": {"n_episodes": len(episodes), "n_frames": n_frames},
        "demo_replay_check": replay,
        "training": {"n_parameters": n_params, "members": train_info},
        "conditions": conditions,
        **results,
    }
    metrics = jsonable(metrics)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")

    figs = report.make_figures(metrics, arr["max_coverage"][arr["cond"] == "in_distribution"], out_dir)
    (out_dir / "RESULTS.md").write_text(report.render_results(metrics), encoding="utf-8")

    np.savez_compressed(out_dir / "rollouts.npz", **{k: v for k, v in arr.items()})
    with open(out_dir / "rollouts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = [f"{n}_T{T}" for T in cfg.horizons_T for n in SIGNAL_ORDER]
        w.writerow(["cond", "actor", "seed", "task_success", "max_coverage", "final_coverage", "n_steps"] + cols)
        for i in range(len(arr["actor"])):
            w.writerow([arr["cond"][i], int(arr["actor"][i]), int(arr["seed"][i]), int(arr["success"][i]),
                        f"{arr['max_coverage'][i]:.6f}", f"{arr['final_coverage'][i]:.6f}", int(arr["n_steps"][i])]
                       + [f"{signals[T][n][i]:.6f}" for T in cfg.horizons_T for n in SIGNAL_ORDER])

    # ------------------------------------------------------- console summary
    perf = metrics["policy_performance"]
    log("")
    log(f"=== summary ({cfg.mode} run{'; NOT a result' if cfg.mode != 'full' else ''}) ===")
    log(f"task success rate: {perf['task_success_rate']['value']:.1%}   "
        f"mean best coverage: {perf['mean_max_coverage']['value']:.3f}   n = {perf['n']}")
    for T in cfg.horizons_T:
        log(f"AUROC for predicting failure from the first {T} steps:")
        for name in SIGNAL_ORDER:
            a = metrics["failure_prediction"][f"T{T}"][name]["auroc"]
            txt = "n/a" if a is None or a["value"] is None else (
                f"{a['value']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}]" if a["ci_low"] is not None
                else f"{a['value']:.3f}")
            log(f"    {name:>14s}: {txt}")
    log(f"wrote {out_dir / 'metrics.json'}, {out_dir / 'RESULTS.md'}, {', '.join(figs)}")
    log(f"total time {timing['total'] / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
