"""The game as the learner meets it, and the opponents it is given."""

import numpy as np

from poker_rl.constants import FOLD, NUM_ACTIONS, OBS_DIM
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


def test_the_learner_sits_in_every_seat():
    env = _make()
    assert {env.reset()[1]["hero_id"] for _ in range(60)} == set(range(6))


def test_folding_at_once_costs_the_blind_in_big_blinds():
    env = _make()
    rewards = set()
    for _ in range(60):
        env.reset()
        _, reward, terminated, _, _ = env.step(FOLD)
        assert terminated
        rewards.add(reward)
    assert rewards == {0, -0.5, -1}  # no blind, the small one and the big one


def test_a_full_pool_lets_the_oldest_copy_go():
    pool = OpponentPool(max_snapshots=2, seed=0)
    for copy in "first", "second", "third":
        pool.add(copy)
    assert {pool.sample() for _ in range(100)} == {"second", "third"}
