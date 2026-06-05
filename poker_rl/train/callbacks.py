"""Self-play callbacks: periodically freeze the current policy into the opponent
pool so the agent keeps facing progressively stronger versions of itself."""

from stable_baselines3.common.callbacks import BaseCallback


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
