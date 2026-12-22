"""Human PushT demonstrations: download, load, and cut into training windows.

Source: Hugging Face dataset ``lerobot/pusht_keypoints`` (206 human
teleoperated episodes, 25,650 frames at 10 Hz). Each frame has the pusher
position (2 numbers), eight keypoints of the T block (16 numbers) and the
action, which is the target position the human commanded for the pusher.
All coordinates are pixels in a 512 x 512 workspace.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .config import DATASET_FILE, DATASET_ID, DATASET_REVISION, WORKSPACE_PX

OBS_DIM = 18   # pusher xy (2) + 8 block keypoints xy (16)
ACT_DIM = 2    # target pusher xy


def normalize(x):
    """Pixels in [0, 512] -> roughly [-1, 1]. Fixed scale, no data statistics."""
    return x / WORKSPACE_PX * 2.0 - 1.0


def unnormalize(x):
    return (x + 1.0) * 0.5 * WORKSPACE_PX


def download_dataset(data_dir: str | os.PathLike = "data") -> Path:
    """Fetch the pinned parquet file from the Hugging Face Hub (about 2 MB)."""
    from huggingface_hub import hf_hub_download

    def _get():
        return hf_hub_download(
            repo_id=DATASET_ID,
            filename=DATASET_FILE,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=str(data_dir),
        )

    try:
        path = _get()
    except Exception as exc:  # retry once with certifi's CA bundle on TLS errors
        if "CERTIFICATE" not in str(exc).upper() and "SSL" not in str(exc).upper():
            raise
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
        os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
        path = _get()
    return Path(path)


def load_demos(parquet_path: str | os.PathLike, max_episodes: int | None = None) -> list[dict]:
    """Read the parquet file into a list of episodes.

    Each episode is ``{"episode_index", "obs": (L, 18) float32, "action": (L, 2)
    float32}`` in pixel units, frames in time order.
    """
    import pandas as pd

    cols = ["observation.state", "observation.environment_state", "action", "episode_index", "frame_index"]
    df = pd.read_parquet(parquet_path, columns=cols)
    df = df.sort_values(["episode_index", "frame_index"], kind="mergesort")
    episodes = []
    for ep_idx, g in df.groupby("episode_index", sort=True):
        agent = np.stack(g["observation.state"].to_numpy()).astype(np.float32)
        keyp = np.stack(g["observation.environment_state"].to_numpy()).astype(np.float32)
        act = np.stack(g["action"].to_numpy()).astype(np.float32)
        if agent.shape[1] != 2 or keyp.shape[1] != 16 or act.shape[1] != 2:
            raise ValueError(f"unexpected feature shapes in episode {ep_idx}: "
                             f"{agent.shape}, {keyp.shape}, {act.shape}")
        episodes.append({
            "episode_index": int(ep_idx),
            "obs": np.concatenate([agent, keyp], axis=1),
            "action": act,
        })
        if max_episodes is not None and len(episodes) >= max_episodes:
            break
    return episodes


def build_windows(episodes: list[dict], n_obs_steps: int, horizon: int) -> dict:
    """Turn episodes into (observation history, future action chunk) pairs.

    For every frame t of every episode:
      * input  = the last ``n_obs_steps`` observations up to t (the first frame is
        repeated at the start of an episode), flattened and normalised;
      * target = the next ``horizon`` actions from t (the last action is repeated
        past the end of the episode), normalised.

    Returns numpy arrays ``obs`` (M, n_obs_steps*18), ``act`` (M, horizon, 2),
    ``episode`` (M,) = position of the source episode in ``episodes``, and
    ``states`` (M, 18) = the normalised single-frame observation (used as the
    reference set for the nearest-neighbour baseline).
    """
    obs_w, act_w, ep_w, states = [], [], [], []
    for e_i, ep in enumerate(episodes):
        obs = normalize(ep["obs"])
        act = normalize(ep["action"])
        L = len(obs)
        t = np.arange(L)
        obs_idx = np.clip(t[:, None] + np.arange(-n_obs_steps + 1, 1)[None, :], 0, L - 1)
        act_idx = np.clip(t[:, None] + np.arange(horizon)[None, :], 0, L - 1)
        obs_w.append(obs[obs_idx].reshape(L, n_obs_steps * OBS_DIM))
        act_w.append(act[act_idx])
        ep_w.append(np.full(L, e_i, dtype=np.int64))
        states.append(obs)
    return {
        "obs": np.concatenate(obs_w).astype(np.float32),
        "act": np.concatenate(act_w).astype(np.float32),
        "episode": np.concatenate(ep_w),
        "states": np.concatenate(states).astype(np.float32),
    }
