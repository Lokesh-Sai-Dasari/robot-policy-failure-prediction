"""Thin helpers around the gym-pusht simulator (pymunk physics, CPU only)."""

from __future__ import annotations

import os

import numpy as np

from .config import ENV_ID

# Nominal start distribution of PushT-v0 (see gym_pusht.envs.pusht.PushTEnv.reset):
# pusher xy in [50, 450), block xy in [100, 400), block angle in [-pi, pi).
AGENT_START_RANGE = (50.0, 450.0)
BLOCK_START_RANGE = (100.0, 400.0)


def setup_headless() -> None:
    """Make pygame / matplotlib safe on a machine with no display. Call before importing them."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")


def import_cv2_or_stub() -> bool:
    """Import OpenCV, or install an empty stand-in if it cannot load. Returns True if real.

    gym-pusht imports OpenCV at module level but only uses it to draw images. On
    a bare server OpenCV can fail to load (missing libGL); keypoint observations
    never render, so an empty stand-in module is enough.

    OpenCV's loader puts its own folder on ``sys.path`` while it loads and only
    takes it off again when the load succeeds. After a failed load the folder
    stays there, and because it holds a ``typing`` sub-folder, every process
    started later with the "spawn" method crashes on ``import typing``. So the
    search path is put back by hand when the import fails.
    """
    import sys
    import types

    if "cv2" in sys.modules:
        return hasattr(sys.modules["cv2"], "__version__")
    saved_path = list(sys.path)
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        sys.path[:] = saved_path
        if hasattr(sys, "OpenCV_LOADER"):
            del sys.OpenCV_LOADER
        sys.modules["cv2"] = types.ModuleType("cv2")
        return False


def make_env():
    """PushT with keypoint observations. No rendering happens in this mode."""
    setup_headless()
    import_cv2_or_stub()
    import gymnasium as gym
    import gym_pusht  # noqa: F401  (registers the environment)

    return gym.make(ENV_ID, obs_type="environment_state_agent_pos", disable_env_checker=True)


def flatten_obs(obs: dict) -> np.ndarray:
    """Simulator observation -> (18,) float32 in pixels: pusher xy, then 8 keypoints."""
    return np.concatenate([
        np.asarray(obs["agent_pos"], dtype=np.float32).reshape(2),
        np.asarray(obs["environment_state"], dtype=np.float32).reshape(16),
    ])


def sample_shifted_start(rng: np.random.Generator, shift_px: float, band_px: float = 20.0) -> np.ndarray:
    """A start state whose block lies outside the box of starts seen in the demonstrations.

    The nominal block start is uniform in the box [100, 400) x [100, 400). Here
    one coordinate of the block is pushed outside that box by a distance drawn
    uniformly from (shift_px - band_px, shift_px]; the other coordinate is drawn
    uniformly from the box widened by the same distance. The pusher start and
    the block angle keep their nominal distributions.

    Returns [agent_x, agent_y, block_x, block_y, block_angle] for
    ``env.reset(options={"reset_to_state": ...})``.
    """
    lo, hi = BLOCK_START_RANGE
    e = float(rng.uniform(max(0.0, shift_px - band_px), shift_px))
    axis = int(rng.integers(0, 2))
    side = int(rng.integers(0, 2))
    block = np.empty(2)
    block[axis] = lo - e if side == 0 else hi + e
    block[1 - axis] = rng.uniform(lo - e, hi + e)
    agent = rng.uniform(AGENT_START_RANGE[0], AGENT_START_RANGE[1], size=2)
    angle = rng.uniform(-np.pi, np.pi)
    return np.array([agent[0], agent[1], block[0], block[1], angle], dtype=np.float64)


def start_shift_of_state(state: np.ndarray) -> float:
    """How far (pixels) the block of a start state lies outside the nominal start box."""
    lo, hi = BLOCK_START_RANGE
    b = np.asarray(state[2:4], dtype=np.float64)
    return float(np.max(np.maximum(lo - b, b - hi).clip(min=0.0)))
