"""Sanity check: replay the human demonstrations inside the simulator.

If the dataset and the simulator agree on coordinates, observation layout and
what an action means, then starting the simulator in a demonstration's first
state and feeding it the recorded actions must reproduce the recorded states.
The replay also tells us how much of the target the human demonstrators
actually covered, measured by this simulator.
"""

from __future__ import annotations

import numpy as np

from .env import flatten_obs


def block_template(env) -> np.ndarray:
    """The 8 block keypoints in the block's own frame, (8, 2)."""
    u = env.unwrapped
    env.reset(seed=0)
    kp = u.get_keypoints(u._block_shapes)
    pos, a = np.array(u.block.position), u.block.angle
    rot = np.array([[np.cos(-a), -np.sin(-a)], [np.sin(-a), np.cos(-a)]])
    return (kp - pos) @ rot.T


def pose_from_keypoints(keypoints: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, float]:
    """Rigid fit: block position (2,) and angle such that R(angle) @ template + pos = keypoints."""
    kp = np.asarray(keypoints, dtype=np.float64).reshape(8, 2)
    tc, kc = template - template.mean(0), kp - kp.mean(0)
    h = tc.T @ kc
    angle = float(np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pos = kp.mean(0) - template.mean(0) @ rot.T
    return pos, angle


def reset_to_pose(env, agent_xy, block_pos, block_angle):
    """Reset so that the block ends up at exactly this position and angle.

    gym-pusht sets the block position before its angle, and setting the angle
    turns the block about its centre of mass, which moves the position again.
    A couple of corrective resets remove that offset.
    """
    u = env.unwrapped
    p = np.array(block_pos, dtype=np.float64)
    obs = None
    for _ in range(3):
        obs, _ = env.reset(options={"reset_to_state": [agent_xy[0], agent_xy[1], p[0], p[1], block_angle]})
        p += np.asarray(block_pos) - np.array(u.block.position)
    return obs


def replay_demos(env, episodes: list[dict]) -> dict:
    template = block_template(env)
    max_cov, err = [], []
    for ep in episodes:
        pos, angle = pose_from_keypoints(ep["obs"][0, 2:], template)
        obs = reset_to_pose(env, ep["obs"][0, :2], pos, angle)
        e = float(np.abs(flatten_obs(obs) - ep["obs"][0]).max())
        best = 0.0
        for t in range(len(ep["action"])):
            obs, _, _, _, info = env.step(ep["action"][t])
            best = max(best, round(float(info["coverage"]), 12))
            if t + 1 < len(ep["obs"]):
                e = max(e, float(np.abs(flatten_obs(obs) - ep["obs"][t + 1]).max()))
        max_cov.append(best)
        err.append(e)
    max_cov, err = np.array(max_cov), np.array(err)
    return {
        "n_episodes": int(len(episodes)),
        "max_abs_error_px": float(err.max()),
        "median_abs_error_px": float(np.median(err)),
        "n_reaching_task_success": int((max_cov > 0.95).sum()),
        "max_coverage_min": float(max_cov.min()),
        "max_coverage_p05": float(np.quantile(max_cov, 0.05)),
        "max_coverage_median": float(np.median(max_cov)),
        "max_coverage_max": float(max_cov.max()),
    }
