"""Inference wrapper around a trained MaskablePPO policy.

Shared by self-play opponents, the evaluation harness, and the web server so the
exact same masked forward pass is used everywhere (no train/serve skew). Operates
on the (obs, mask) interface: given a 54-dim observation and a boolean legal-action
mask, return a single action id.
"""

import numpy as np


class PolicyAgent:
    def __init__(self, model_or_policy, deterministic=False):
        # Accept either a MaskablePPO model or its underlying policy module.
        self.policy = getattr(model_or_policy, "policy", model_or_policy)
        self.deterministic = deterministic

    @classmethod
    def load(cls, path, deterministic=False, device="cpu"):
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(path, device=device)
        return cls(model, deterministic=deterministic)

    def act(self, obs, mask, rng=None):
        obs = np.asarray(obs, dtype=np.float32)[None, :]
        mask = np.asarray(mask, dtype=bool)[None, :]
        action, _ = self.policy.predict(
            obs, deterministic=self.deterministic, action_masks=mask
        )
        return int(action[0])
