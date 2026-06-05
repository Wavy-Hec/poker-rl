"""Uniform-random agent over the currently legal actions.

Used as the bottom-of-the-ladder opponent at the start of self-play and as a
fixed evaluation baseline. Acts on the (obs, mask) interface shared by all agents.
"""

import numpy as np


class RandomAgent:
    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()

    def act(self, obs, mask, rng=None):
        r = rng if rng is not None else self.rng
        legal = np.flatnonzero(mask)
        return int(r.choice(legal))
