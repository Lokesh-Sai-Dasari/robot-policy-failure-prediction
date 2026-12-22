"""Behaviour-cloning policy with action chunking, and ensemble training.

Each ensemble member is the same small residual MLP. It reads the last few
observations and predicts the next ``horizon`` pusher targets in one shot
(an "action chunk"), trained with an L1 loss against what the human did.
Members differ in their random seed and in which demonstration episodes they
saw: each one trains on a bootstrap resample (episodes drawn with replacement).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .data import ACT_DIM, OBS_DIM


class ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(torch.nn.functional.gelu(self.norm(x)))
        h = self.fc2(self.drop(torch.nn.functional.gelu(h)))
        return x + h


class ChunkPolicy(nn.Module):
    """obs history (B, n_obs_steps*18) -> action chunk (B, horizon, 2), normalised units."""

    def __init__(self, n_obs_steps: int, horizon: int, hidden: int, n_blocks: int, dropout: float):
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.horizon = horizon
        self.inp = nn.Linear(n_obs_steps * OBS_DIM, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, horizon * ACT_DIM)

    def forward(self, obs_flat: torch.Tensor) -> torch.Tensor:
        h = self.inp(obs_flat)
        for blk in self.blocks:
            h = blk(h)
        h = torch.nn.functional.gelu(self.norm(h))
        return self.out(h).view(-1, self.horizon, ACT_DIM)


def arch_from_config(cfg) -> dict:
    return dict(n_obs_steps=cfg.n_obs_steps, horizon=cfg.horizon, hidden=cfg.hidden,
                n_blocks=cfg.n_blocks, dropout=cfg.dropout)


def member_seed(base_seed: int, member: int) -> int:
    return base_seed * 1000 + 17 * member + 1


def bootstrap_episodes(n_episodes: int, seed: int) -> np.ndarray:
    """Episode positions drawn with replacement (same count as the original set)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.integers(0, n_episodes, size=n_episodes))


def train_member(windows: dict, n_episodes: int, cfg, member: int, device: torch.device, log=print) -> tuple[dict, dict]:
    """Train one ensemble member. Returns (cpu state_dict, info dict)."""
    seed = member_seed(cfg.seed, member)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))

    drawn = bootstrap_episodes(n_episodes, seed)
    counts = np.bincount(drawn, minlength=n_episodes)
    # every window is repeated as often as its episode was drawn
    train_idx = np.repeat(np.arange(len(windows["episode"])), counts[windows["episode"]])
    oob_idx = np.flatnonzero(counts[windows["episode"]] == 0)

    obs = torch.from_numpy(windows["obs"]).to(device)
    act = torch.from_numpy(windows["act"]).to(device)
    train_idx_t = torch.from_numpy(train_idx).to(device)
    oob_idx_t = torch.from_numpy(oob_idx).to(device)

    model = ChunkPolicy(**arch_from_config(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup = max(1, min(500, cfg.train_steps // 10))

    def lr_at(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, cfg.train_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def oob_loss() -> float:
        if len(oob_idx) == 0:
            return float("nan")
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(oob_idx_t), 8192):
                j = oob_idx_t[s:s + 8192]
                tot += torch.nn.functional.l1_loss(model(obs[j]), act[j], reduction="sum").item()
                n += j.numel() * cfg.horizon * ACT_DIM
        model.train()
        return tot / max(n, 1)

    t0 = time.time()
    model.train()
    running, n_run = 0.0, 0
    history = []
    for step in range(cfg.train_steps):
        pick = torch.randint(0, len(train_idx_t), (cfg.batch_size,), generator=gen).to(device)
        j = train_idx_t[pick]
        loss = torch.nn.functional.l1_loss(model(obs[j]), act[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        n_run += 1
        if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.train_steps:
            val = oob_loss()
            history.append({"step": step + 1, "train_l1": running / n_run, "oob_l1": val})
            log(f"  member {member}: step {step + 1}/{cfg.train_steps}  train L1 {running / n_run:.4f}  "
                f"held-out L1 {val:.4f}  ({time.time() - t0:.0f}s)")
            running, n_run = 0.0, 0

    info = {
        "member": member,
        "seed": seed,
        "n_unique_train_episodes": int((counts > 0).sum()),
        "n_heldout_episodes": int((counts == 0).sum()),
        "n_train_windows": int(len(train_idx)),
        "final_train_l1": history[-1]["train_l1"],
        "final_heldout_l1": history[-1]["oob_l1"],
        "history": history,
        "train_seconds": time.time() - t0,
    }
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return state, info


def train_ensemble(windows: dict, n_episodes: int, cfg, device: torch.device, log=print) -> tuple[list[dict], list[dict]]:
    states, infos = [], []
    for m in range(cfg.ensemble_size):
        log(f"[train] ensemble member {m + 1}/{cfg.ensemble_size} on {device}")
        st, info = train_member(windows, n_episodes, cfg, m, device, log)
        states.append(st)
        infos.append(info)
    return states, infos


def save_ensemble(path, states: list[dict], arch: dict) -> None:
    torch.save({"arch": arch, "states": states}, path)


def load_ensemble(path, device="cpu") -> list[ChunkPolicy]:
    blob = torch.load(path, map_location=device, weights_only=True)
    models = []
    for st in blob["states"]:
        m = ChunkPolicy(**blob["arch"]).to(device)
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    return models


@torch.inference_mode()
def predict_chunks(models: list[ChunkPolicy], obs_flat: np.ndarray) -> np.ndarray:
    """All members' action chunks for one observation history.

    ``obs_flat``: (n_obs_steps*18,) normalised. Returns (K, horizon, 2) normalised.
    """
    x = torch.from_numpy(np.asarray(obs_flat, dtype=np.float32))[None]
    return np.stack([m(x)[0].numpy() for m in models])
