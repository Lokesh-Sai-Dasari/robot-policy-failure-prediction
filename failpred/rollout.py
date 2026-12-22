"""Roll the policies out in the simulator and record what they saw and did.

One ensemble member (the "actor") drives the robot. During the first
``t_record`` control steps all K members are asked what they would do from the
current observation, and how much they disagree is stored. Nothing recorded
after step ``t_record`` is ever used as a warning signal; later steps only
decide the outcome.

Rollouts are CPU-bound (pymunk physics), so they run in a pool of processes.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections import deque

import numpy as np

from .config import MAX_EPISODE_STEPS, WORKSPACE_PX
from .data import OBS_DIM, normalize, unnormalize
from .env import flatten_obs, make_env, sample_shifted_start

PX_PER_UNIT = WORKSPACE_PX / 2.0   # one normalised unit = 256 pixels


def run_episode(env, models, task: dict, n_exec: int, n_obs_steps: int, t_record: int) -> dict:
    """Run one attempt. ``task`` holds: actor, seed, noise_px, shift_px, cond, idx."""
    from .policy import predict_chunks

    seed = int(task["seed"])
    rng = np.random.default_rng([seed, 7919])   # start-state shift and observation noise
    noise_px = float(task.get("noise_px", 0.0))
    shift_px = float(task.get("shift_px", 0.0))
    actor = int(task["actor"])

    if shift_px > 0:
        start = sample_shifted_start(rng, shift_px)
        obs, _ = env.reset(seed=seed, options={"reset_to_state": start})
    else:
        obs, _ = env.reset(seed=seed)

    obs_seen = np.full((t_record, OBS_DIM), np.nan, dtype=np.float32)   # normalised, as the policy saw it
    act_rec = np.full((t_record, 2), np.nan, dtype=np.float32)          # normalised commanded target
    disagree_var = np.full(t_record, np.nan, dtype=np.float32)          # ensemble variance, normalised units^2
    cov_rec = np.full(t_record, np.nan, dtype=np.float32)               # coverage after each step

    hist: deque = deque(maxlen=n_obs_steps)
    plan, plan_i = None, 0
    max_cov, final_cov, success, n_steps = 0.0, 0.0, False, 0

    for t in range(MAX_EPISODE_STEPS):
        o = flatten_obs(obs)
        if noise_px > 0:
            o = o + rng.normal(0.0, noise_px, size=OBS_DIM).astype(np.float32)
        o_n = normalize(o).astype(np.float32)
        if t == 0:
            for _ in range(n_obs_steps):
                hist.append(o_n)
        else:
            hist.append(o_n)
        x = np.concatenate(list(hist))

        need_plan = plan is None or plan_i >= n_exec
        if t < t_record:
            chunks = predict_chunks(models, x)                       # (K, horizon, 2)
            disagree_var[t] = chunks[:, :n_exec].var(axis=0, ddof=1).mean()
            if need_plan:
                plan, plan_i = chunks[actor], 0
        elif need_plan:
            plan, plan_i = predict_chunks([models[actor]], x)[0], 0

        a_n = plan[plan_i]
        plan_i += 1
        action = np.clip(unnormalize(a_n), 0.0, WORKSPACE_PX).astype(np.float32)
        if t < t_record:
            obs_seen[t] = o_n
            act_rec[t] = normalize(action)

        obs, _, terminated, _, info = env.step(action)
        n_steps = t + 1
        # The simulator's area computation differs in the last bit from run to run
        # (about 1e-16), so the score is rounded to keep reruns exactly repeatable.
        final_cov = round(float(info["coverage"]), 12)
        max_cov = max(max_cov, final_cov)
        if t < t_record:
            cov_rec[t] = final_cov
        if terminated:
            success = True
            break

    return {
        "idx": int(task["idx"]),
        "cond": task["cond"],
        "actor": actor,
        "seed": seed,
        "noise_px": noise_px,
        "shift_px": shift_px,
        "success": bool(success),
        "max_coverage": float(max_cov),
        "final_coverage": float(final_cov),
        "n_steps": int(n_steps),
        "obs_seen": obs_seen,
        "act": act_rec,
        "disagree_var": disagree_var,
        "cov": cov_rec,
    }


# ----------------------------------------------------------------------------
# process pool
# ----------------------------------------------------------------------------
_W: dict = {}


def _worker_init(model_path: str, n_exec: int, n_obs_steps: int, t_record: int) -> None:
    import torch

    from .policy import load_ensemble

    torch.set_num_threads(1)
    _W["models"] = load_ensemble(model_path, device="cpu")
    _W["env"] = make_env()
    _W["args"] = (n_exec, n_obs_steps, t_record)


def _worker_run(task: dict) -> dict:
    n_exec, n_obs_steps, t_record = _W["args"]
    return run_episode(_W["env"], _W["models"], task, n_exec, n_obs_steps, t_record)


def _check_worker_can_start(ctx, init_args: tuple, timeout_s: float = 600.0) -> None:
    """Start one worker process and make sure it comes up, before building the pool.

    A pool silently replaces a worker that dies while starting, so a start-up
    error (a broken import, say) turns into an endless loop that never runs a
    single rollout. One trial process turns that into an immediate error.
    """
    p = ctx.Process(target=_worker_init, args=init_args)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        raise RuntimeError(f"a rollout worker did not finish starting within {timeout_s:.0f}s")
    if p.exitcode != 0:
        raise RuntimeError(f"a rollout worker failed to start (exit code {p.exitcode}); "
                           "its error is printed above")


def run_rollouts(tasks: list[dict], model_path: str, n_exec: int, n_obs_steps: int, t_record: int,
                 n_workers: int, log=print) -> list[dict]:
    """Run every task; returns the records in task order (independent of scheduling)."""
    t0 = time.time()
    n = len(tasks)
    results: list = [None] * n
    report_every = max(1, n // 10)
    last_print = t0

    def _note(done):
        nonlocal last_print
        now = time.time()
        if done % report_every == 0 or done == n or now - last_print > 60:
            rate = done / max(now - t0, 1e-9)
            log(f"[rollout] {done}/{n} episodes  {rate:.1f}/s  elapsed {now - t0:.0f}s  "
                f"eta {(n - done) / max(rate, 1e-9):.0f}s")
            last_print = now

    init_args = (model_path, n_exec, n_obs_steps, t_record)
    if n_workers <= 1:
        _worker_init(*init_args)
        for i, task in enumerate(tasks):
            rec = _worker_run(task)
            results[rec["idx"]] = rec
            _note(i + 1)
    else:
        ctx = mp.get_context("spawn")
        _check_worker_can_start(ctx, init_args)
        chunk = max(1, min(16, n // (n_workers * 8)))
        with ctx.Pool(n_workers, initializer=_worker_init, initargs=init_args) as pool:
            for i, rec in enumerate(pool.imap_unordered(_worker_run, tasks, chunksize=chunk)):
                results[rec["idx"]] = rec
                _note(i + 1)
    return results


def build_tasks(cfg) -> tuple[list[dict], list[dict]]:
    """All rollouts of a run, plus a description of each condition.

    Every (condition, actor, attempt) gets its own seed, so no two rollouts
    share a start state by construction.
    """
    conditions = [{"name": "in_distribution", "family": "none", "strength": 0.0, "noise_px": 0.0,
                   "shift_px": 0.0, "n_per_actor": cfg.n_id_per_actor}]
    for s in cfg.obs_noise_px:
        conditions.append({"name": f"obs_noise_{s:g}px", "family": "obs_noise", "strength": float(s),
                           "noise_px": float(s), "shift_px": 0.0, "n_per_actor": cfg.n_ood_per_actor})
    for s in cfg.start_shift_px:
        conditions.append({"name": f"start_shift_{s:g}px", "family": "start_shift", "strength": float(s),
                           "noise_px": 0.0, "shift_px": float(s), "n_per_actor": cfg.n_ood_per_actor})
    tasks = []
    for c_i, c in enumerate(conditions):
        for actor in range(cfg.ensemble_size):
            for i in range(c["n_per_actor"]):
                seed = cfg.seed * 100_000_000 + (c_i + 1) * 1_000_000 + actor * 100_000 + i
                tasks.append({"idx": len(tasks), "cond": c["name"], "actor": actor, "seed": seed,
                              "noise_px": c["noise_px"], "shift_px": c["shift_px"]})
    return tasks, conditions


def stack_records(records: list[dict]) -> dict:
    """List of per-episode dicts -> dict of arrays (first axis = episode)."""
    out = {}
    for key in ("actor", "seed", "n_steps"):
        out[key] = np.array([r[key] for r in records], dtype=np.int64)
    for key in ("noise_px", "shift_px", "max_coverage", "final_coverage"):
        out[key] = np.array([r[key] for r in records], dtype=np.float64)
    out["success"] = np.array([r["success"] for r in records], dtype=bool)
    out["cond"] = np.array([r["cond"] for r in records])
    for key in ("obs_seen", "act", "disagree_var", "cov"):
        out[key] = np.stack([r[key] for r in records])
    return out
