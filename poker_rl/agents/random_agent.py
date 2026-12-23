"""Picks any legal action with equal chance: the first opponent in training and the baseline."""

import numpy as np


class RandomAgent:
    name = "random"

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()

    def act(self, obs, mask, rng=None):
        rng = rng if rng is not None else self.rng
        return int(rng.choice(np.flatnonzero(mask)))

    def probabilities(self, obs, mask):
        return np.asarray(mask) / np.sum(mask)
