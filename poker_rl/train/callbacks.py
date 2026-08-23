"""Self-play callbacks: periodically freeze the current policy into the opponent
pool so the agent keeps facing progressively stronger versions of itself, plus a
progress metric that measures the live policy against a frozen earlier self."""

import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ..agents import PolicyAgent


class SnapshotCallback(BaseCallback):
    """Every ``snapshot_every`` timesteps, copy the live policy into the shared
    opponent pool. Because the pool is shared in-memory with every training env,
    the new snapshot is immediately available as an opponent."""

    def __init__(self, opponent_pool, snapshot_every, verbose=0):
        super().__init__(verbose)
        self.opponent_pool = opponent_pool
        self.snapshot_every = snapshot_every
        self._last_snapshot = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_snapshot >= self.snapshot_every:
            self.opponent_pool.add_policy(self.model.policy)
            self._last_snapshot = self.num_timesteps
            if self.verbose:
                print(
                    f"[snapshot] t={self.num_timesteps} "
                    f"pool_size={self.opponent_pool.num_snapshots}"
                )
        self.logger.record("selfplay/pool_snapshots", self.opponent_pool.num_snapshots)
        return True


class BaselineEvalCallback(BaseCallback):
    """Measure self-play *progress* as win rate vs a frozen earlier self.

    vs-random saturates (once you beat random, playing better doesn't win more from
    a random caller). Instead we freeze the policy once at ``capture_at`` timesteps
    and, every ``eval_freq`` callback steps, play ``n_eval_episodes`` hands of the
    live policy (hero) against that frozen baseline filling the other seats. As the
    agent improves it should beat its past self by a growing margin — a non-saturating
    ``selfplay/vs_baseline_bb`` curve in TensorBoard.

    If ``best_model_save_path`` is set, the model is saved there as best_model.zip
    whenever it posts a new best vs-baseline score. This is the metric to select
    "best" by — vs-random saturates and favors exploitative all-in styles.
    """

    def __init__(self, eval_env, ref_pool, eval_freq, n_eval_episodes, capture_at,
                 best_model_save_path=None, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env          # a raw NLHESelfPlayEnv whose opponents == ref_pool
        self.ref_pool = ref_pool          # OpponentPool that will hold only the frozen baseline
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.capture_at = capture_at
        self.best_model_save_path = best_model_save_path
        self.best_mean_bb = -np.inf
        self._captured = False

    def _on_step(self) -> bool:
        if not self._captured and self.num_timesteps >= self.capture_at:
            self.ref_pool.add_policy(self.model.policy)  # freeze the baseline opponent
            self._captured = True
            if self.verbose:
                print(f"[baseline-eval] froze baseline self at t={self.num_timesteps}")

        if self._captured and self.n_calls % self.eval_freq == 0:
            mean_bb = self._evaluate()
            self.logger.record("selfplay/vs_baseline_bb", mean_bb)
            if self.verbose:
                print(f"[baseline-eval] t={self.num_timesteps} vs_baseline={mean_bb:+.2f} bb/hand")
            if self.best_model_save_path is not None and mean_bb > self.best_mean_bb:
                self.best_mean_bb = mean_bb
                os.makedirs(self.best_model_save_path, exist_ok=True)
                self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                if self.verbose:
                    print(f"[baseline-eval] new best ({mean_bb:+.2f} bb/hand) — saved best_model.zip")
        return True

    def _evaluate(self) -> float:
        hero = PolicyAgent(self.model.policy, deterministic=True)
        rewards = []
        obs, _ = self.eval_env.reset()
        while len(rewards) < self.n_eval_episodes:
            action = hero.act(obs, self.eval_env.action_masks())
            obs, reward, terminated, truncated, _ = self.eval_env.step(action)
            if terminated or truncated:
                rewards.append(reward)
                obs, _ = self.eval_env.reset()
        return float(np.mean(rewards))


class EntropyAnnealCallback(BaseCallback):
    """Linearly anneal PPO's entropy bonus from ``start`` to ``end`` over training.

    A high early ent_coef keeps the policy loose while the opponent pool is weak
    (guarding against the fold-everything collapse); annealing lets play sharpen
    once the pool is strong. SB3 reads ``model.ent_coef`` each update, so mutating
    it here takes effect immediately.
    """

    def __init__(self, start=0.03, end=0.01, verbose=0):
        super().__init__(verbose)
        self.start = start
        self.end = end

    def _on_step(self) -> bool:
        frac = min(self.num_timesteps / self.model._total_timesteps, 1.0)
        self.model.ent_coef = self.start + frac * (self.end - self.start)
        self.logger.record("train/ent_coef_annealed", self.model.ent_coef)
        return True
