"""Train the bot by self-play with MaskablePPO.

    python -m poker_rl.train.train_ppo --smoke    # two players, about a minute
    python -m poker_rl.train.train_ppo            # the full 6-max run
    tensorboard --logdir models/tb
"""

import argparse
import json
import os
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ..agents.network import SmallChips
from ..env import NLHESelfPlayEnv, OpponentPool
from .callbacks import BaselineEvalCallback, EntropyAnnealCallback, SaveVersionsCallback, SnapshotCallback
from .config import TrainConfig, smoke


def _make_env_fn(opponent_pool, cfg, rank):
    def _init():
        env = NLHESelfPlayEnv(
            opponent_pool=opponent_pool,
            num_players=cfg.num_players,
            seed=cfg.seed + rank,
        )
        return Monitor(env)  # logs rollout/ep_rew_mean, the training reward in big blinds

    return _init


def build_model(cfg: TrainConfig):
    pool = OpponentPool(
        max_snapshots=cfg.pool_max_snapshots,
        latest_prob=cfg.pool_latest_prob,
        random_prob=cfg.pool_random_prob,
        seed=cfg.seed,
    )
    venv = DummyVecEnv([_make_env_fn(pool, cfg, i) for i in range(cfg.n_envs)])
    # One hand can win hundreds of big blinds, far too wide a range for the value network to
    # fit. Scale the rewards to about one. The observations stay as they are, because the web
    # table doesn't scale them either. The network divides the chips itself, see SmallChips.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=cfg.gamma, clip_reward=10.0)

    # An empty pool means random opponents. SB3 insists that this environment is wrapped like
    # the training one, but the scaling is off so that eval/mean_reward is in big blinds.
    eval_pool = OpponentPool(seed=cfg.seed + 9999)
    eval_env = DummyVecEnv([_make_env_fn(eval_pool, cfg, 7777)])
    eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False, training=False)

    model = MaskablePPO(
        "MlpPolicy",
        venv,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs={"net_arch": cfg.net_arch, "features_extractor_class": SmallChips},
        tensorboard_log=cfg.tensorboard_log,
        seed=cfg.seed,
        device=cfg.device,
        verbose=1,
    )
    return model, pool, eval_env


def free_name(folder, name):
    """The name itself, or name_2, name_3 and so on if earlier runs have it."""
    free, number = name, 1
    while os.path.exists(os.path.join(folder, free)):
        number += 1
        free = f"{name}_{number}"
    return free


def code_version():
    """The commit this code is from, followed by "-dirty" if files were changed since."""
    try:
        done = subprocess.run(
            ["git", "describe", "--always", "--dirty"], cwd=Path(__file__).parent, capture_output=True, text=True
        )
    except OSError:  # git isn't installed
        return None
    return done.stdout.strip() or None


def train(cfg: TrainConfig):
    # A folder of its own, so that the bots of two runs never mix, and in it what made them
    cfg = replace(cfg, run_name=free_name(cfg.save_dir, cfg.run_name))
    best_dir = os.path.join(cfg.save_dir, cfg.run_name)
    os.makedirs(best_dir)
    record = {"code": code_version(), "settings": asdict(cfg)}
    Path(best_dir, "run.json").write_text(json.dumps(record, indent=2))
    print(f"This run is saved in {best_dir}")

    model, pool, eval_env = build_model(cfg)

    # Callbacks run once per step of all tables together.
    eval_freq = max(cfg.eval_every // cfg.n_envs, 1)

    snapshot_cb = SnapshotCallback(pool, cfg.snapshot_every)
    # Only logged. Even calling every bet beats random players, so it must not pick the model.
    eval_cb = MaskableEvalCallback(
        eval_env,
        n_eval_episodes=cfg.eval_episodes,
        eval_freq=eval_freq,
        best_model_save_path=None,
        log_path=best_dir,
        deterministic=True,
        verbose=1,
    )

    # Win rate against a frozen earlier copy. This one picks best_model.zip.
    baseline_pool = OpponentPool(seed=cfg.seed + 4242)
    baseline_env = NLHESelfPlayEnv(
        opponent_pool=baseline_pool, num_players=cfg.num_players, seed=cfg.seed + 4242
    )
    baseline_cb = BaselineEvalCallback(
        baseline_env,
        baseline_pool,
        eval_freq=eval_freq,
        n_eval_episodes=cfg.baseline_eval_episodes,
        capture_at=cfg.snapshot_every,
        best_model_save_path=best_dir,
    )

    ent_cb = EntropyAnnealCallback(start=cfg.ent_coef_start, end=cfg.ent_coef)

    # Versions to compare afterwards, and to seat at the web table.
    versions_cb = SaveVersionsCallback(
        os.path.join(best_dir, "ckpts"), every=cfg.checkpoint_every, early_every=cfg.early_checkpoint_every
    )

    model.learn(
        total_timesteps=cfg.total_timesteps,
        callback=CallbackList([snapshot_cb, eval_cb, baseline_cb, versions_cb, ent_cb]),
        tb_log_name=cfg.run_name,
        progress_bar=False,
    )

    final_path = os.path.join(cfg.save_dir, f"{cfg.run_name}_final")
    model.save(final_path)
    # The reward scale is only needed to continue training.
    model.get_vec_normalize_env().save(os.path.join(cfg.save_dir, f"{cfg.run_name}_vecnorm.pkl"))
    print(f"Saved final model to {final_path}.zip")
    print(f"The version that did best against the frozen copy (none in a very short run): {best_dir}/best_model.zip")
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Train the bot by self-play")
    p.add_argument("--smoke", action="store_true", help="two players for about a minute, to check that everything works")
    p.add_argument("--num-players", type=int)
    p.add_argument("--total-timesteps", type=int)
    p.add_argument("--n-envs", type=int)
    p.add_argument("--n-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--snapshot-every", type=int)
    p.add_argument("--eval-every", type=int)
    p.add_argument("--eval-episodes", type=int)
    p.add_argument("--run-name", type=str)
    p.add_argument("--seed", type=int)
    return p.parse_args()


def main():
    options = vars(parse_args())
    cfg = smoke() if options.pop("smoke") else TrainConfig()
    # Every other option has the name of the setting it changes.
    cfg = replace(cfg, **{name: value for name, value in options.items() if value is not None})
    print("Training config:", cfg)
    train(cfg)


if __name__ == "__main__":
    main()
