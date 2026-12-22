import numpy as np
import pytest
import torch

from failpred.data import OBS_DIM
from failpred.env import flatten_obs, make_env, sample_shifted_start, start_shift_of_state
from failpred.policy import ChunkPolicy
from failpred.replay import block_template, pose_from_keypoints, reset_to_pose
from failpred.rollout import build_tasks, run_episode, stack_records


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def test_two_step_rollout(env):
    obs, info = env.reset(seed=123)
    flat = flatten_obs(obs)
    assert flat.shape == (OBS_DIM,) and flat.dtype == np.float32
    assert np.all(flat > 0) and np.all(flat < 512)
    for _ in range(2):
        obs, reward, terminated, truncated, info = env.step(np.array([256.0, 256.0], dtype=np.float32))
        assert 0.0 <= info["coverage"] <= 1.0
        assert 0.0 <= reward <= 1.0
        assert flatten_obs(obs).shape == (OBS_DIM,)


def test_reset_is_deterministic_in_the_seed(env):
    a = flatten_obs(env.reset(seed=5)[0])
    b = flatten_obs(env.reset(seed=5)[0])
    c = flatten_obs(env.reset(seed=6)[0])
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_shifted_start_is_outside_the_demo_box():
    rng = np.random.default_rng(0)
    for shift in (20.0, 40.0, 60.0):
        for _ in range(50):
            s = sample_shifted_start(rng, shift)
            d = start_shift_of_state(s)
            assert shift - 20.0 - 1e-9 <= d <= shift + 1e-9
            assert 50.0 <= s[0] <= 450.0 and 50.0 <= s[1] <= 450.0


def test_pose_recovered_from_keypoints(env):
    template = block_template(env)
    assert template.shape == (8, 2)
    obs = reset_to_pose(env, (100.0, 120.0), np.array([300.0, 200.0]), 0.7)
    pos, angle = pose_from_keypoints(flatten_obs(obs)[2:], template)
    assert np.allclose(pos, [300.0, 200.0], atol=0.05)
    assert angle == pytest.approx(0.7, abs=1e-3)


def _tiny_models(k=2):
    torch.manual_seed(0)
    return [ChunkPolicy(n_obs_steps=2, horizon=16, hidden=32, n_blocks=1, dropout=0.0).eval() for _ in range(k)]


def test_run_episode_records_only_the_early_window(env):
    models = _tiny_models()
    task = {"idx": 0, "cond": "in_distribution", "actor": 1, "seed": 42, "noise_px": 0.0, "shift_px": 0.0}
    rec = run_episode(env, models, task, n_exec=8, n_obs_steps=2, t_record=10)
    assert rec["obs_seen"].shape == (10, OBS_DIM) and rec["act"].shape == (10, 2)
    assert rec["disagree_var"].shape == (10,) and rec["cov"].shape == (10,)
    n = min(10, rec["n_steps"])
    assert np.isfinite(rec["disagree_var"][:n]).all() and (rec["disagree_var"][:n] >= 0).all()
    assert 0.0 <= rec["max_coverage"] <= 1.0 and 1 <= rec["n_steps"] <= 300
    assert rec["success"] == (rec["max_coverage"] > 0.95)
    # same task again gives the same trajectory
    rec2 = run_episode(env, models, task, n_exec=8, n_obs_steps=2, t_record=10)
    assert np.array_equal(rec["act"], rec2["act"]) and rec["max_coverage"] == rec2["max_coverage"]


def test_observation_noise_changes_what_the_policy_sees(env):
    models = _tiny_models()
    base = {"idx": 0, "cond": "x", "actor": 0, "seed": 9, "shift_px": 0.0}
    clean = run_episode(env, models, {**base, "noise_px": 0.0}, 8, 2, 5)
    noisy = run_episode(env, models, {**base, "noise_px": 16.0}, 8, 2, 5)
    assert not np.allclose(clean["obs_seen"][0], noisy["obs_seen"][0])
    arr = stack_records([clean, noisy])
    assert arr["obs_seen"].shape == (2, 5, OBS_DIM) and arr["success"].dtype == bool


def test_every_rollout_gets_its_own_seed():
    from failpred.config import smoke_config

    tasks, conditions = build_tasks(smoke_config())
    seeds = [t["seed"] for t in tasks]
    assert len(set(seeds)) == len(seeds)
    assert [t["idx"] for t in tasks] == list(range(len(tasks)))
    assert conditions[0]["name"] == "in_distribution"


def test_failed_opencv_import_leaves_the_search_path_clean(tmp_path, monkeypatch):
    """A broken OpenCV must not leave its folder on sys.path (it breaks spawned workers)."""
    import sys

    from failpred.env import import_cv2_or_stub

    fake = tmp_path / "cv2"
    fake.mkdir()
    (fake / "__init__.py").write_text(
        "import os, sys\n"
        "sys.OpenCV_LOADER = True\n"
        "sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))\n"
        "raise ImportError('libGL.so.1: cannot open shared object file')\n",
        encoding="utf-8")
    monkeypatch.delitem(sys.modules, "cv2", raising=False)
    monkeypatch.setattr(sys, "path", [str(tmp_path)] + list(sys.path))
    before = list(sys.path)

    assert import_cv2_or_stub() is False
    assert sys.path == before
    assert not hasattr(sys, "OpenCV_LOADER")
    assert "cv2" in sys.modules and not hasattr(sys.modules["cv2"], "__version__")


def test_worker_start_check_reports_a_broken_worker():
    """A worker that cannot start must raise at once instead of looping forever."""
    import multiprocessing as mp

    from failpred.rollout import _check_worker_can_start

    with pytest.raises(RuntimeError, match="failed to start"):
        _check_worker_can_start(mp.get_context("spawn"), ("no_such_model_file.pt", 8, 2, 20))
