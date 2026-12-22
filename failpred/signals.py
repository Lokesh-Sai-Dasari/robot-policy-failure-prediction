"""Warning signals, each computed ONLY from the first T control steps of a rollout.

Convention: higher value = "more likely to fail".

  disagreement   ensemble method: how much the K policies disagree about what to do
  knn_distance   baseline: how far the observed states are from the training states
  action_jerk    baseline (single model): how jerky the executed commands are
  action_step    baseline (single model): how far ahead of the pusher the commands are
  random         baseline: a random number
  low_progress   reference only: 1 - best target coverage so far. It reads the
                 simulator's own score, which the other signals never see.
"""

from __future__ import annotations

import warnings

import numpy as np

from .rollout import PX_PER_UNIT

SIGNALS = {
    "disagreement": {"label": "Ensemble disagreement", "role": "method"},
    "knn_distance": {"label": "Distance to training states (kNN)", "role": "baseline"},
    "action_jerk": {"label": "Action jerk (single model)", "role": "baseline"},
    "action_step": {"label": "Commanded step size (single model)", "role": "baseline"},
    "random": {"label": "Random score", "role": "baseline"},
    "low_progress": {"label": "Low early progress (reads simulator score)", "role": "reference"},
}
SIGNAL_ORDER = list(SIGNALS)


def knn_distance_per_step(obs_seen: np.ndarray, ref_states: np.ndarray, k: int, device="cpu",
                          chunk: int = 1024) -> np.ndarray:
    """Mean Euclidean distance (normalised units) from each observed state to its k nearest training states.

    ``obs_seen``: (N, T, 18) with NaN rows for steps that never happened.
    ``ref_states``: (M, 18). Returns (N, T) with NaN where the step never happened.
    """
    import torch

    n, t, d = obs_seen.shape
    flat = obs_seen.reshape(n * t, d)
    valid = np.isfinite(flat).all(axis=1)
    out = np.full(n * t, np.nan, dtype=np.float32)
    ref = torch.from_numpy(np.ascontiguousarray(ref_states, dtype=np.float32)).to(device)
    q_all = torch.from_numpy(np.ascontiguousarray(flat[valid], dtype=np.float32))
    k = min(k, ref.shape[0])
    res = []
    with torch.no_grad():
        for s in range(0, q_all.shape[0], chunk):
            q = q_all[s:s + chunk].to(device)
            # exact distances (the faster matrix-multiply shortcut loses precision near zero)
            dist = torch.cdist(q, ref, compute_mode="donot_use_mm_for_euclid_dist")
            res.append(dist.topk(k, dim=1, largest=False).values.mean(dim=1).cpu())
    if res:
        out[valid] = torch.cat(res).numpy()
    return out.reshape(n, t)


def _nanmean_rows(x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(x, axis=1)


def window_signals(arr: dict, knn_per_step: np.ndarray, T: int, seed: int) -> tuple[dict, dict]:
    """All signals for every rollout from its first ``T`` steps.

    ``arr`` is the stacked rollout record (see ``rollout.stack_records``).
    Returns (signals, notes). Values are in pixels where that makes sense.
    A rollout that ended before a signal could be defined (for example it
    succeeded within two steps, so jerk does not exist) gets the median value of
    the other rollouts for that signal; ``notes`` counts how often that happened.
    """
    n = len(arr["actor"])
    act = arr["act"][:, :T]                       # (N, T, 2) normalised
    agent_seen = arr["obs_seen"][:, :T, :2]

    sig = {}
    sig["disagreement"] = np.sqrt(_nanmean_rows(arr["disagree_var"][:, :T])) * PX_PER_UNIT
    sig["knn_distance"] = _nanmean_rows(knn_per_step[:, :T]) * PX_PER_UNIT
    if T >= 3:
        jerk = np.linalg.norm(act[:, 2:] - 2 * act[:, 1:-1] + act[:, :-2], axis=2)
        sig["action_jerk"] = _nanmean_rows(jerk) * PX_PER_UNIT
    else:
        sig["action_jerk"] = np.full(n, np.nan)
    sig["action_step"] = _nanmean_rows(np.linalg.norm(act - agent_seen, axis=2)) * PX_PER_UNIT
    sig["random"] = np.random.default_rng([seed, T, 31337]).random(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sig["low_progress"] = 1.0 - np.nanmax(arr["cov"][:, :T], axis=1)

    notes = {}
    for name, v in sig.items():
        bad = ~np.isfinite(v)
        notes[name] = int(bad.sum())
        if bad.any():
            fill = float(np.median(v[~bad])) if (~bad).any() else 0.0
            v = v.copy()
            v[bad] = fill
            sig[name] = v
    return sig, notes
