"""The opponents in self-play: older copies of the learner, plus some random players.

Playing only the newest copy makes training chase its own tail, so each seat gets the newest
copy, an older one or a random player. All training environments run in one process and share
one pool, so a copy added during training is used from the next hand on.
"""

import copy

import numpy as np

from ..agents.random_agent import RandomAgent
from ..agents.policy_agent import PolicyAgent


class OpponentPool:
    def __init__(self, max_snapshots=5, latest_prob=0.5, random_prob=0.0,
                 deterministic=False, seed=None):
        self.max_snapshots = max_snapshots
        self.latest_prob = latest_prob
        # Chance of a random player even when copies exist. Loose players keep punishing a
        # learner that drifts into folding everything.
        self.random_prob = random_prob
        self.deterministic = deterministic
        self._rng = np.random.default_rng(seed)
        self._random = RandomAgent(self._rng)
        self._snapshots = []  # oldest first

    def add_policy(self, policy):
        """Freeze a copy of the learner and add it to the pool."""
        snap_policy = copy.deepcopy(policy)
        snap_policy.set_training_mode(False)
        self._snapshots.append(PolicyAgent(snap_policy, deterministic=self.deterministic))
        if len(self._snapshots) > self.max_snapshots:
            self._snapshots.pop(0)

    def sample(self):
        """Pick the opponent for one seat for one hand."""
        if not self._snapshots or self._rng.random() < self.random_prob:
            return self._random
        if self._rng.random() < self.latest_prob:
            return self._snapshots[-1]
        return self._snapshots[int(self._rng.integers(len(self._snapshots)))]

    @property
    def num_snapshots(self):
        return len(self._snapshots)
