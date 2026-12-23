"""A trained network as a player. Opponents in training, evaluation and the table all use it."""

import numpy as np
import torch
from sb3_contrib import MaskablePPO


class PolicyAgent:
    def __init__(self, model_or_policy, deterministic=False, name="policy"):
        self.policy = getattr(model_or_policy, "policy", model_or_policy)
        self.deterministic = deterministic
        self.name = name

    @classmethod
    def load(cls, path, deterministic=False, device="cpu"):
        model = MaskablePPO.load(path, device=device)
        return cls(model, deterministic=deterministic, name=training_age(model.num_timesteps))

    def act(self, obs, mask, rng=None):
        action, _ = self.policy.predict(
            np.asarray(obs, dtype=np.float32)[None],
            deterministic=self.deterministic,
            action_masks=np.asarray(mask, dtype=bool)[None],
        )
        return int(action[0])

    def probabilities(self, obs, mask):
        """The chance the network gives each of the five actions. Illegal ones get zero."""
        with torch.no_grad():
            obs, _ = self.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32)[None])
            mask = np.asarray(mask, dtype=bool)[None]
            choice = self.policy.get_distribution(obs, action_masks=mask)
        return choice.distribution.probs[0].cpu().numpy()


def training_age(steps):
    """Training steps as a short name: 3002368 becomes "3M"."""
    steps = float(f"{steps:.2g}")
    if steps >= 1e6:
        return f"{steps / 1e6:g}M"
    if steps >= 1e3:
        return f"{steps / 1e3:g}k"
    return f"{steps:g}"
