"""A trained network as a player. Opponents in training, evaluation and the table all use it."""

import numpy as np
from sb3_contrib import MaskablePPO

from .network import layers_of


class PolicyAgent:
    """Works out the moves of a network with NumPy instead of PyTorch.

    In training the other five players think one at a time, several times for each move of the
    learner. PyTorch needs far longer to get ready for a single question than to answer it.
    """

    def __init__(self, policy, deterministic=False, name="policy"):
        self.layers = layers_of(policy)  # a copy, so the agent stays the same if training goes on
        self.deterministic = deterministic
        self.name = name
        self._rng = np.random.default_rng()

    @classmethod
    def load(cls, path):
        model = MaskablePPO.load(path, device="cpu")
        return cls(model.policy, name=training_age(model.num_timesteps))

    def act(self, obs, mask, rng=None):
        chances = self.probabilities(obs, mask)
        if self.deterministic:
            return int(chances.argmax())
        return int((rng or self._rng).choice(len(chances), p=chances))

    def probabilities(self, obs, mask):
        """The chance the network gives each of the five actions. Illegal ones get zero."""
        inputs = self.layers[0][0].shape[1]  # the first bots were trained without the last number
        values = np.asarray(obs, dtype=np.float32)[:inputs]
        for weights, biases in self.layers[:-1]:
            values = np.tanh(weights @ values + biases)
        weights, biases = self.layers[-1]
        scores = np.where(mask, weights @ values + biases, -np.inf)
        shares = np.exp(scores - scores.max())
        return shares / shares.sum()


def training_age(steps):
    """Training steps as a short name: 3002368 becomes "3M"."""
    if steps >= 999_500:
        return f"{steps / 1_000_000:.2g}M"
    if steps >= 1_000:
        return f"{steps / 1_000:.0f}k"
    return str(steps)
