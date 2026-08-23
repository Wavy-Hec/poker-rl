"""Train a 6-max NLHE agent with MaskablePPO self-play.

Run from the project root:
    python -m poker_rl.train.train_ppo --smoke          # fast 2-player sanity run
    python -m poker_rl.train.train_ppo                  # full 6-max run
    python -m poker_rl.train.train_ppo --total-timesteps 1000000 --n-envs 12

Monitor with: tensorboard --logdir models/tb
"""

import argparse
import os

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ..env import NLHESelfPlayEnv, OpponentPool
from .callbacks import BaselineEvalCallback, EntropyAnnealCallback, SnapshotCallback
from .config import TrainConfig, smoke


def _make_env_fn(opponent_pool, cfg, rank):
    def _init():
        env = NLHESelfPlayEnv(
            opponent_pool=opponent_pool,
            num_players=cfg.num_players,
            rotate_hero=True,
            seed=cfg.seed + rank,
        )
        # Monitor records per-episode reward/length so SB3 logs rollout/ep_rew_mean
        # (training reward, in big blinds) — the main "is it learning" curve.
        return Monitor(env)

    return _init


def build_model(cfg: TrainConfig):
    # One opponent pool shared across all training envs (in-process DummyVecEnv),
    # so snapshots added during training are seen by every rollout worker.
    pool = OpponentPool(
        max_snapshots=cfg.pool_max_snapshots,
        latest_prob=cfg.pool_latest_prob,
        random_prob=cfg.pool_random_prob,
        seed=cfg.seed,
    )
    venv = DummyVecEnv([_make_env_fn(pool, cfg, i) for i in range(cfg.n_envs)])
    # Poker rewards are huge and high-variance (a single all-in pot is tens to
    # hundreds of big blinds), which wrecks value-function fitting. Normalize the
    # RETURNS (not the obs) by a running std so value targets stay ~unit-scale.
    # norm_obs=False -> the policy still sees raw obs, so there's no train/serve skew.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=cfg.gamma, clip_reward=10.0)

    # Eval env: hero vs a pool with no snapshots == always random opponents.
    # SB3's EvalCallback syncs normalization stats between train and eval envs and
    # requires both to be wrapped the same way, so the eval env must also be a
    # VecNormalize. We disable reward normalization and freeze the stats
    # (training=False) so eval/mean_reward is reported in real big blinds/hand.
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
        policy_kwargs={"net_arch": cfg.net_arch},
        tensorboard_log=cfg.tensorboard_log,
        seed=cfg.seed,
        device=cfg.device,
        verbose=1,
    )
    return model, pool, eval_env


def train(cfg: TrainConfig):
    os.makedirs(cfg.save_dir, exist_ok=True)
    best_dir = os.path.join(cfg.save_dir, cfg.run_name)
    os.makedirs(best_dir, exist_ok=True)

    model, pool, eval_env = build_model(cfg)

    # Callback cadences are measured in callback steps (= timesteps / n_envs).
    eval_freq = max(cfg.eval_every // cfg.n_envs, 1)

    snapshot_cb = SnapshotCallback(pool, cfg.snapshot_every, verbose=1)
    # vs-random eval is logged for reference only — it saturates and favors
    # exploitative all-in styles, so it must NOT select the best model.
    eval_cb = MaskableEvalCallback(
        eval_env,
        n_eval_episodes=cfg.eval_episodes,
        eval_freq=eval_freq,
        best_model_save_path=None,
        log_path=best_dir,
        deterministic=True,
        verbose=1,
    )

    # Progress metric: win rate vs a frozen earlier self (non-saturating, unlike
    # vs-random). Uses its own raw env + a pool that holds only the frozen baseline.
    # This callback owns best_model.zip — "best" = strongest vs the frozen self.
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
        verbose=1,
    )

    ent_cb = EntropyAnnealCallback(start=cfg.ent_coef_start, end=cfg.ent_coef)

    # Periodic on-disk checkpoints for offline snapshot-vs-snapshot analysis.
    ckpt_cb = CheckpointCallback(
        save_freq=max(cfg.checkpoint_every // cfg.n_envs, 1),
        save_path=os.path.join(best_dir, "ckpts"),
        name_prefix="step",
        verbose=0,
    )

    model.learn(
        total_timesteps=cfg.total_timesteps,
        callback=CallbackList([snapshot_cb, eval_cb, baseline_cb, ckpt_cb, ent_cb]),
        tb_log_name=cfg.run_name,
        progress_bar=False,
    )

    final_path = os.path.join(cfg.save_dir, f"{cfg.run_name}_final")
    model.save(final_path)
    # Save the reward-normalization stats too (only needed to resume training; the
    # policy uses raw obs, so eval/serving don't need it).
    model.get_vec_normalize_env().save(os.path.join(cfg.save_dir, f"{cfg.run_name}_vecnorm.pkl"))
    print(f"Saved final model to {final_path}.zip")
    print(f"Best-by-eval model (if any) in {best_dir}/best_model.zip")
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Train NLHE MaskablePPO self-play agent")
    p.add_argument("--smoke", action="store_true", help="fast 2-player sanity preset")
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
    args = parse_args()
    cfg = smoke() if args.smoke else TrainConfig()
    # Apply any explicit CLI overrides on top of the chosen preset.
    overrides = {
        "num_players": args.num_players,
        "total_timesteps": args.total_timesteps,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "snapshot_every": args.snapshot_every,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "run_name": args.run_name,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)

    print("Training config:", cfg.asdict())
    train(cfg)


if __name__ == "__main__":
    main()
