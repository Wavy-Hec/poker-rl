"""Settings for a training run. The defaults are the full 6-max run."""

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    num_players: int = 6

    total_timesteps: int = 6_000_000  # in test runs these bots beat the ones with 3 million
    n_envs: int = 16                # tables played side by side in one process
    seed: int = 0
    device: str = "auto"            # GPU if there is one

    # PPO
    n_steps: int = 512              # decisions per table between updates
    batch_size: int = 2048
    n_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01          # entropy bonus at the end of the run
    ent_coef_start: float = 0.03    # and at the start, high so it does not settle on folding
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: list = field(default_factory=lambda: [512, 512])

    # Opponents
    snapshot_every: int = 200_000   # steps between freezing a copy of the learner
    pool_max_snapshots: int = 16    # copies to keep
    pool_latest_prob: float = 0.5   # chance to take the newest copy, otherwise any of them
    pool_random_prob: float = 0.2   # chance that a seat plays at random instead
    pool_simple_prob: float = 0.2   # chance that a careful player with fixed rules sits there instead

    # Evaluation
    eval_every: int = 100_000            # steps between evaluations
    eval_episodes: int = 2_000           # hands against random players
    baseline_eval_episodes: int = 2_000  # hands against a frozen early copy
    early_checkpoint_every: int = 100_000  # steps between saved versions in the first million
    checkpoint_every: int = 1_000_000      # and after that

    save_dir: str = "models"
    run_name: str = "nlhe_6max_v2"
    tensorboard_log: str = "models/tb"


def smoke() -> TrainConfig:
    """A two-player run of about a minute, to check that everything works."""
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
        early_checkpoint_every=15_000,
        run_name="nlhe_smoke_2p",
    )
