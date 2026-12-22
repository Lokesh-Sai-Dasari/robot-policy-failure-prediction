import numpy as np
import torch

from failpred.config import smoke_config
from failpred.data import ACT_DIM, OBS_DIM
from failpred.policy import ChunkPolicy, bootstrap_episodes, predict_chunks, train_member
from failpred.signals import SIGNAL_ORDER, knn_distance_per_step, window_signals


def test_policy_output_shape():
    m = ChunkPolicy(n_obs_steps=2, horizon=16, hidden=32, n_blocks=1, dropout=0.0)
    assert m(torch.zeros(4, 2 * OBS_DIM)).shape == (4, 16, ACT_DIM)
    out = predict_chunks([m.eval(), m.eval()], np.zeros(2 * OBS_DIM, dtype=np.float32))
    assert out.shape == (2, 16, ACT_DIM)
    assert np.allclose(out[0], out[1])


def test_bootstrap_resample_is_seeded_and_leaves_some_episodes_out():
    a, b, c = bootstrap_episodes(100, 1), bootstrap_episodes(100, 1), bootstrap_episodes(100, 2)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(a) == 100 and 40 < len(np.unique(a)) < 80


def test_training_reduces_the_loss_on_a_learnable_problem():
    rng = np.random.default_rng(0)
    cfg = smoke_config()
    cfg.hidden, cfg.n_blocks, cfg.train_steps, cfg.log_every, cfg.batch_size = 32, 1, 400, 100, 64
    n = 600
    obs = rng.uniform(-1, 1, size=(n, cfg.n_obs_steps * OBS_DIM)).astype(np.float32)
    act = np.repeat(obs[:, None, :ACT_DIM], cfg.horizon, axis=1)        # target = first two inputs
    windows = {"obs": obs, "act": act, "episode": np.repeat(np.arange(20), n // 20)}
    state, info = train_member(windows, 20, cfg, member=0, device=torch.device("cpu"), log=lambda s: None)
    assert info["history"][-1]["train_l1"] < 0.6 * info["history"][0]["train_l1"]
    assert info["n_unique_train_episodes"] + info["n_heldout_episodes"] == 20
    assert set(state) == set(ChunkPolicy(cfg.n_obs_steps, cfg.horizon, 32, 1, cfg.dropout).state_dict())


def test_knn_distance_is_zero_on_training_states_and_grows_with_distance():
    rng = np.random.default_rng(0)
    ref = rng.uniform(-1, 1, size=(200, OBS_DIM)).astype(np.float32)
    obs = np.full((3, 4, OBS_DIM), np.nan, dtype=np.float32)
    obs[0, :2] = ref[:2]                 # exactly training states
    obs[1, :4] = ref[:4] + 0.5           # shifted away
    d = knn_distance_per_step(obs, ref, k=1)
    assert d.shape == (3, 4)
    assert np.allclose(d[0, :2], 0.0, atol=1e-3) and np.isnan(d[0, 2:]).all()
    assert (d[1] > 0.1).all() and np.isnan(d[2]).all()


def test_window_signals_use_only_the_first_T_steps():
    rng = np.random.default_rng(0)
    n, t_rec = 6, 12
    arr = {
        "actor": np.zeros(n, dtype=np.int64),
        "act": rng.uniform(-1, 1, size=(n, t_rec, 2)).astype(np.float32),
        "obs_seen": rng.uniform(-1, 1, size=(n, t_rec, OBS_DIM)).astype(np.float32),
        "disagree_var": rng.uniform(0, 1, size=(n, t_rec)).astype(np.float32),
        "cov": rng.uniform(0, 1, size=(n, t_rec)).astype(np.float32),
    }
    knn = rng.uniform(0, 1, size=(n, t_rec)).astype(np.float32)
    sig, notes = window_signals(arr, knn, T=5, seed=0)
    assert list(sig) == SIGNAL_ORDER and all(v.shape == (n,) for v in sig.values())

    changed = {k: v.copy() for k, v in arr.items()}
    for key in ("act", "obs_seen", "disagree_var", "cov"):
        changed[key][:, 5:] = 123.0     # tamper with everything after step 5
    knn2 = knn.copy()
    knn2[:, 5:] = 123.0
    sig2, _ = window_signals(changed, knn2, T=5, seed=0)
    for name in SIGNAL_ORDER:
        assert np.array_equal(sig[name], sig2[name]), name
    assert np.allclose(sig["disagreement"], np.sqrt(arr["disagree_var"][:, :5].mean(1)) * 256.0)
    assert np.allclose(sig["low_progress"], 1 - arr["cov"][:, :5].max(1))
    assert all(v == 0 for v in notes.values())
