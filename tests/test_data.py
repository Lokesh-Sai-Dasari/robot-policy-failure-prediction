import numpy as np
import pytest

from failpred.data import ACT_DIM, OBS_DIM, build_windows, normalize, unnormalize


def fake_episode(length, offset=0.0):
    obs = np.tile(np.arange(length, dtype=np.float32)[:, None], (1, OBS_DIM)) + offset
    act = np.tile(np.arange(length, dtype=np.float32)[:, None], (1, ACT_DIM)) + 100.0 + offset
    return {"episode_index": 0, "obs": obs, "action": act}


def test_normalize_round_trip():
    x = np.array([0.0, 256.0, 512.0])
    assert normalize(x).tolist() == [-1.0, 0.0, 1.0]
    assert np.allclose(unnormalize(normalize(x)), x)


def test_build_windows_shapes_and_padding():
    eps = [fake_episode(5), fake_episode(7, offset=50.0)]
    w = build_windows(eps, n_obs_steps=2, horizon=4)
    assert w["obs"].shape == (12, 2 * OBS_DIM)
    assert w["act"].shape == (12, 4, ACT_DIM)
    assert w["states"].shape == (12, OBS_DIM)
    assert w["episode"].tolist() == [0] * 5 + [1] * 7

    # first frame: the observation history repeats frame 0
    first = unnormalize(w["obs"][0]).reshape(2, OBS_DIM)
    assert np.allclose(first[0], 0.0, atol=1e-3) and np.allclose(first[1], 0.0, atol=1e-3)
    # frame 3: history is frames 2 and 3, action chunk is 3, 4, then the last action repeated
    mid = unnormalize(w["obs"][3]).reshape(2, OBS_DIM)
    assert np.allclose(mid[:, 0], [2.0, 3.0], atol=1e-3)
    chunk = unnormalize(w["act"][3])[:, 0]
    assert np.allclose(chunk, [103.0, 104.0, 104.0, 104.0], atol=1e-3)
    # windows never read across an episode boundary
    last_of_first = unnormalize(w["act"][4])[:, 0]
    assert np.allclose(last_of_first, 104.0, atol=1e-3)


def test_real_dataset_loads_with_expected_shape():
    """Downloads the pinned ~2 MB parquet file. Skipped when there is no network."""
    from failpred.data import download_dataset, load_demos

    try:
        path = download_dataset("data")
    except Exception as exc:  # offline machine
        pytest.skip(f"dataset not reachable: {exc!r}")
    episodes = load_demos(path)
    assert len(episodes) == 206
    assert sum(len(e["obs"]) for e in episodes) == 25650
    for e in episodes[:5]:
        assert e["obs"].shape[1] == OBS_DIM and e["action"].shape[1] == ACT_DIM
        assert e["obs"].dtype == np.float32 and len(e["obs"]) == len(e["action"])
    all_obs = np.concatenate([e["obs"] for e in episodes])
    assert all_obs.min() >= 0.0 and all_obs.max() <= 520.0   # pixels in a 512 px workspace
    assert len(load_demos(path, max_episodes=3)) == 3
