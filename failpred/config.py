"""Run configuration. Two presets: ``smoke`` (minutes, CPU) and ``full``."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Exact public data used. The revision is pinned so the run is repeatable.
DATASET_ID = "lerobot/pusht_keypoints"
DATASET_REVISION = "ace8c161a68bc025c21a5f29f85b86a9a2c5e64b"  # tag v3.0
DATASET_FILE = "data/chunk-000/file-000.parquet"

ENV_ID = "gym_pusht/PushT-v0"
WORKSPACE_PX = 512.0          # PushT coordinates are pixels in a 512 x 512 square
SUCCESS_COVERAGE = 0.95       # the task's own success criterion
MAX_EPISODE_STEPS = 300       # 30 s at 10 Hz, the registered limit of PushT-v0


@dataclass
class Config:
    mode: str = "full"
    seed: int = 0

    # ---- data ----
    max_demo_episodes: int | None = None   # None = all 206 human demonstrations

    # ---- policy (behaviour cloning with action chunking) ----
    n_obs_steps: int = 2       # how many recent observations the policy sees
    horizon: int = 16          # how many future actions it predicts at once
    n_exec: int = 8            # how many of them it executes before re-planning
    hidden: int = 512
    n_blocks: int = 4          # residual MLP blocks
    dropout: float = 0.1

    # ---- ensemble training ----
    ensemble_size: int = 5
    train_steps: int = 50_000
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    log_every: int = 5_000

    # ---- rollouts ----
    horizons_T: tuple = (20, 50)       # early windows the warning must come from
    n_id_per_actor: int = 2000         # in-distribution rollouts per ensemble member
    n_ood_per_actor: int = 400         # rollouts per member for every stress condition
    obs_noise_px: tuple = (4.0, 8.0, 16.0)        # std of noise added to what the policy sees
    start_shift_px: tuple = (20.0, 40.0, 60.0)    # how far outside the demo start box the block begins
    n_workers: int = 0                 # 0 = one per CPU core (capped at 32)

    # ---- evaluation ----
    knn_k: int = 5
    n_boot: int = 2000
    abstain_fracs: tuple = (0.2, 0.5)
    sensitivity_thresholds: tuple = (0.95, 0.9, 0.8, 0.7, 0.5, 0.3)

    out_dir: str = "out"
    data_dir: str = "data"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dataset_id"] = DATASET_ID
        d["dataset_revision"] = DATASET_REVISION
        d["dataset_file"] = DATASET_FILE
        d["env_id"] = ENV_ID
        d["max_episode_steps"] = MAX_EPISODE_STEPS
        d["success_coverage"] = SUCCESS_COVERAGE
        return d


def full_config() -> Config:
    return Config(mode="full")


def smoke_config() -> Config:
    """Tiny end-to-end pass that exercises every code path on a laptop CPU.

    Its numbers are NOT results: the policies are barely trained and there are
    far too few rollouts for any of the statistics to mean anything.
    """
    return Config(
        mode="smoke",
        max_demo_episodes=40,
        hidden=256,
        n_blocks=2,
        ensemble_size=2,
        train_steps=400,
        batch_size=128,
        log_every=100,
        n_id_per_actor=60,
        n_ood_per_actor=12,
        obs_noise_px=(8.0,),
        start_shift_px=(40.0,),
        n_workers=2,
        n_boot=200,
    )
