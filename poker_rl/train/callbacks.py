"""What happens during training besides PPO: new opponents, progress checks, saving, entropy."""

import os
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ..agents import PolicyAgent
from ..eval.evaluate import play_hands


class SnapshotCallback(BaseCallback):
    """Every `snapshot_every` steps, add a frozen copy of the learner to the opponents."""

    def __init__(self, opponent_pool, snapshot_every):
        super().__init__()
        self.opponent_pool = opponent_pool
        self.snapshot_every = snapshot_every
        self._last_snapshot = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_snapshot >= self.snapshot_every:
            self.opponent_pool.add(PolicyAgent(self.model.policy))
            self._last_snapshot = self.num_timesteps
            print(f"[snapshot] t={self.num_timesteps} pool_size={self.opponent_pool.num_snapshots}")
        self.logger.record("selfplay/pool_snapshots", self.opponent_pool.num_snapshots)
        return True


class BaselineEvalCallback(BaseCallback):
    """Measure progress as the win rate against one frozen earlier copy.

    The win rate against random players says little: calling every bet already beats them by
    2 to 3 big blinds a hand. So the learner is copied once, at `capture_at` steps, and then
    plays `n_eval_episodes` hands with that copy in every other seat, every `eval_freq`
    calls. The best score so far decides which model is kept as best_model.zip.
    """

    def __init__(self, eval_env, ref_pool, eval_freq, n_eval_episodes, capture_at, best_model_save_path):
        super().__init__()
        self.eval_env = eval_env  # its opponents come from ref_pool
        self.ref_pool = ref_pool  # will hold the frozen copy and nothing else
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.capture_at = capture_at
        self.best_model_save_path = best_model_save_path
        self.best_mean_bb = -np.inf

    def _on_step(self) -> bool:
        if not self.ref_pool.num_snapshots and self.num_timesteps >= self.capture_at:
            self.ref_pool.add(PolicyAgent(self.model.policy))
            print(f"[baseline-eval] froze a copy at t={self.num_timesteps}")

        if self.ref_pool.num_snapshots and self.n_calls % self.eval_freq == 0:
            learner = PolicyAgent(self.model.policy, deterministic=True)
            mean_bb = float(np.mean(play_hands(self.eval_env, learner, self.n_eval_episodes)))
            self.logger.record("selfplay/vs_baseline_bb", mean_bb)
            print(f"[baseline-eval] t={self.num_timesteps} vs_baseline={mean_bb:+.2f} bb/hand")
            if mean_bb > self.best_mean_bb:
                self.best_mean_bb = mean_bb
                self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                print("[baseline-eval] the best so far, saved as best_model.zip")
        return True


class SaveVersionsCallback(BaseCallback):
    """Save the bot as it is now, every `early_every` steps in the first million and every `every`
    steps after that.

    Its play changes most in the first million steps, from random to something like poker. The
    versions from that time make the easier opponents at the web table.
    """

    def __init__(self, folder, every, early_every):
        super().__init__()
        self.folder = Path(folder)
        self.every = every
        self.early_every = early_every
        self._next = early_every

    def _on_training_start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self.model.save(self.folder / f"step_{self.num_timesteps}.zip")
            self._next += self.early_every if self._next < 1_000_000 else self.every
        return True


class EntropyAnnealCallback(BaseCallback):
    """Lower PPO's entropy bonus in a straight line from `start` to `end`.

    A high bonus early on keeps the policy from settling on folding everything while its
    opponents are still weak. SB3 reads `model.ent_coef` at every update.
    """

    def __init__(self, start, end):
        super().__init__()
        self.start = start
        self.end = end

    def _on_step(self) -> bool:
        frac = min(self.num_timesteps / self.model._total_timesteps, 1.0)
        self.model.ent_coef = self.start + frac * (self.end - self.start)
        self.logger.record("train/ent_coef_annealed", self.model.ent_coef)
        return True
