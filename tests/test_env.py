"""Sanity tests for the self-play env wrapper. Run: python -m pytest tests/ -q
(or just `python tests/test_env.py` for a quick check without pytest)."""

import numpy as np

from poker_rl.constants import NUM_ACTIONS, OBS_DIM
from poker_rl.env import NLHESelfPlayEnv, OpponentPool


def _make(num_players=6, seed=0):
    pool = OpponentPool(seed=seed)  # no snapshots -> random opponents
    return NLHESelfPlayEnv(opponent_pool=pool, num_players=num_players, seed=seed)


def test_reset_shapes():
    env = _make()
    obs, info = env.reset()
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert "hero_id" in info
    mask = env.action_masks()
    assert mask.shape == (NUM_ACTIONS,)
    assert mask.dtype == bool
    assert mask.any(), "at least one action must be legal at a decision point"


def test_mask_only_allows_legal_actions():
    """Stepping only legal actions must never raise and must terminate hands."""
    env = _make()
    obs, _ = env.reset()
    rng = np.random.default_rng(0)
    terminated_count = 0
    for _ in range(2000):
        mask = env.action_masks()
        legal = np.flatnonzero(mask)
        action = int(rng.choice(legal))
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (OBS_DIM,)
        if terminated or truncated:
            assert "hand_payoff_bb" in info
            terminated_count += 1
            obs, _ = env.reset()
    assert terminated_count > 0, "hands should be terminating"


def test_hero_rotates():
    env = _make()
    heroes = set()
    for _ in range(12):
        _, info = env.reset()
        heroes.add(info["hero_id"])
        # play the hand out
        done = False
        while not done:
            legal = np.flatnonzero(env.action_masks())
            _, _, terminated, truncated, _ = env.step(int(legal[0]))
            done = terminated or truncated
    assert len(heroes) > 1, "hero seat should rotate across hands"


def test_reward_in_big_blinds_is_bounded():
    """A single hand can win/lose at most the all-in stack (100 chips = 50 bb)."""
    env = _make()
    env.reset()
    for _ in range(500):
        legal = np.flatnonzero(env.action_masks())
        _, reward, terminated, truncated, _ = env.step(int(legal[-1]))  # bias to all-in
        if terminated or truncated:
            assert -60.0 <= reward <= 300.0  # generous bound (6-max pot up to ~250bb)
            env.reset()


if __name__ == "__main__":
    test_reset_shapes()
    test_mask_only_allows_legal_actions()
    test_hero_rotates()
    test_reward_in_big_blinds_is_bounded()
    print("All env sanity tests passed.")
