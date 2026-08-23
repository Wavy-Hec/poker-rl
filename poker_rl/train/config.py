"""Training hyperparameters / run settings.

Defaults target full 6-max self-play. The `smoke()` preset is a fast 2-player run
used to validate the pipeline (masks work, it beats random) before committing to a
long run. All values are plain fields so they can be overridden from the CLI.
"""

from dataclasses import dataclass, field, asdict


@dataclass
class TrainConfig:
    # --- game ---
    num_players: int = 6

    # --- run length / parallelism ---
    total_timesteps: int = 12_000_000
    n_envs: int = 16                # DummyVecEnv copies (in-process; shared opponent pool)
    seed: int = 0
    device: str = "auto"            # "cuda" on a GPU node, "cpu" otherwise

    # --- PPO ---
    n_steps: int = 512              # per env; rollout = n_envs * n_steps
    batch_size: int = 2048
    n_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01          # FINAL entropy bonus; annealed down from ent_coef_start
    ent_coef_start: float = 0.03    # high early entropy guards against fold-everything collapse
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: list = field(default_factory=lambda: [512, 512])

    # --- self-play opponent pool ---
    snapshot_every: int = 200_000   # timesteps between freezing a new snapshot
    pool_max_snapshots: int = 16    # keep a long memory so old styles aren't forgotten
    pool_latest_prob: float = 0.5   # P(opponent = newest snapshot) vs an older one
    pool_random_prob: float = 0.2   # P(seat plays random even with snapshots) — punishes passivity

    # --- evaluation ---
    eval_every: int = 100_000       # timesteps between eval rollouts
    eval_episodes: int = 2_000      # hands per vs-random eval (logged only, not model selection)
    baseline_eval_episodes: int = 2_000  # hands per vs-frozen-self eval (selects best_model)
    checkpoint_every: int = 1_000_000    # timesteps between on-disk checkpoints

    # --- io ---
    save_dir: str = "models"
    run_name: str = "nlhe_6max_v2"
    tensorboard_log: str = "models/tb"

    def asdict(self):
        return asdict(self)


def smoke() -> "TrainConfig":
    """Fast sanity-check preset: 2-player, short, frequent snapshots."""
    return TrainConfig(
        num_players=2,
        total_timesteps=60_000,
        n_envs=4,
        n_steps=256,
        batch_size=512,
        snapshot_every=15_000,
        eval_every=15_000,
        eval_episodes=1_000,
        baseline_eval_episodes=200,
        checkpoint_every=15_000,
        run_name="nlhe_smoke_2p",
    )
