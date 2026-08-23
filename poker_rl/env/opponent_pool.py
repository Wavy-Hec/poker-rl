"""Pool of frozen opponents for self-play.

Holds the latest few policy snapshots plus a random baseline. Each hand, the
environment samples one opponent per non-hero seat. Sampling mixes the *latest*
snapshot (to sharpen play against the current strategy) with *older* snapshots
(to avoid collapse/cycling onto a single exploitable strategy). Before any
snapshot exists, every opponent is the random baseline so there is a gradient to
climb.

The pool is a plain in-memory object shared by all (DummyVecEnv) training envs, so
a snapshot added mid-training by the SnapshotCallback is immediately visible to
every rollout worker.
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
        # Probability a seat plays the random baseline even when snapshots exist.
        # Keeping loose-random play in the mix punishes over-folding forever,
        # guarding against the passive self-play collapse.
        self.random_prob = random_prob
        self.deterministic = deterministic
        self._rng = np.random.default_rng(seed)
        self._random = RandomAgent(self._rng)
        self._snapshots = []  # list[PolicyAgent], oldest first

    def add_policy(self, policy):
        """Deep-copy the given (live, training) policy into a frozen snapshot."""
        snap_policy = copy.deepcopy(policy)
        snap_policy.set_training_mode(False)
        self._snapshots.append(PolicyAgent(snap_policy, deterministic=self.deterministic))
        if len(self._snapshots) > self.max_snapshots:
            self._snapshots.pop(0)

    def sample(self):
        """Return one opponent for a single seat for the duration of a hand."""
        if not self._snapshots or self._rng.random() < self.random_prob:
            return self._random
        if self._rng.random() < self.latest_prob:
            return self._snapshots[-1]
        return self._snapshots[int(self._rng.integers(len(self._snapshots)))]

    @property
    def num_snapshots(self):
        return len(self._snapshots)
