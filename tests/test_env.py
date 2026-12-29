"""The game as the learner meets it, and the opponents it is given."""

import numpy as np
import pytest

from poker_rl.agents import RandomAgent, SimplePlayer
from poker_rl.constants import ALL_IN, CHECK_CALL, FOLD, NUM_ACTIONS, OBS_DIM
from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from poker_rl.env.observation import best_kind, made_hand
from poker_rl.eval.evaluate import play_hands
from server import hand_names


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


def test_nobody_may_fold_if_checking_is_free():
    class Curious(RandomAgent):
        def act(self, obs, mask, rng=None):
            put_in, most = obs[52:54]
            seen.add((bool(put_in == most), bool(mask[FOLD])))
            return super().act(obs, mask, rng)

    seen, env = set(), _make()
    env.opponent_pool.sample = Curious
    play_hands(env, Curious(), 200)
    assert seen == {(True, False), (False, True)}  # free, so no folding, or a price, so folding is allowed


def test_only_a_hand_made_with_your_own_cards_counts():
    assert made_hand(["SA", "HA"], ["DK", "C7", "H2"]) == 0.25  # a pair
    assert made_hand(["C7", "H2"], ["SA", "HA", "DK"]) == 0  # the same five cards, but everyone has this pair
    assert made_hand(["S2", "S7"], ["S9", "SJ", "S4"]) == 1.25  # a flush


def some_cards(rng, least, most):
    """Random cards from two suits or from five ranks, so that rare hands come up as well."""
    suits, ranks = [("SD", "23456789TJQKA"), ("HC", "A2345TJQK"), ("SHDC", "TJQKA")][rng.integers(3)]
    deck = [suit + rank for suit in suits for rank in ranks]
    return rng.choice(deck, rng.integers(least, most + 1), replace=False).tolist()


def test_hands_are_ranked_as_at_the_table():
    rng = np.random.default_rng(0)
    hands = [some_cards(rng, 5, 7) for _ in range(3000)]
    assert [best_kind(cards) for cards in hands] == [hand_names._best(cards)[0] for cards in hands]
    assert {best_kind(cards) for cards in hands} == set(range(9))


def test_everyone_is_told_what_their_cards_make():
    class Curious(RandomAgent):
        def act(self, obs, mask, rng=None):
            told.add(float(obs[54]))
            return super().act(obs, mask, rng)

    told, env = set(), _make()
    env.opponent_pool.sample = Curious
    for _ in range(300):
        obs, info = env.reset()
        over = False
        while not over:
            cards = env._env.get_state(info["hero_id"])["raw_obs"]
            assert obs[54] == made_hand(cards["hand"], cards["public_cards"])
            obs, _, over, _, info = env.step(CHECK_CALL)
    assert {0, 0.25, 0.5} <= told


@pytest.mark.parametrize("move, expected", [
    # What a player is told who is first to act, second and so on up to the big blind: the pot, how many
    # opponents are still in the hand, and how many of those act after it on later streets
    (CHECK_CALL, [(3, 5, 3), (5, 5, 2), (7, 5, 1), (9, 5, 0), (11, 5, 5), (12, 5, 4)]),
    (ALL_IN, [(3, 5, 3), (103, 5, 2), (203, 5, 1), (303, 5, 0), (403, 5, 5), (502, 5, 4)]),
    (FOLD, [(3, 5, 3), (3, 4, 2), (3, 3, 1), (3, 2, 0), (3, 1, 1)]),  # then the big blind has already won
])
def test_everyone_is_told_the_pot_and_which_opponents_are_left(move, expected):
    class Stubborn(RandomAgent):
        def act(self, obs, mask, rng=None):
            told.add(tuple(obs[55:]))
            return move if mask[move] else CHECK_CALL

    told, env = set(), _make()
    env.opponent_pool.sample = Stubborn
    for _ in range(12):
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)
        told.add(tuple(obs[55:]))
    assert told == set(expected)


def test_the_learner_sits_in_every_seat():
    env = _make()
    assert {env.reset()[1]["hero_id"] for _ in range(60)} == set(range(6))


def test_folding_at_once_costs_the_blind_in_big_blinds():
    env = _make(3)
    rewards = set()
    for _ in range(200):
        env.reset()
        allowed = env.action_masks()[FOLD]
        _, reward, terminated, _, _ = env.step(FOLD)
        assert terminated == allowed  # if checking is free, a fold counts as a check
        rewards.add(reward)
    assert rewards == {0, -0.5, -1}  # no blind, the small one and the big one


def test_a_full_pool_lets_the_oldest_copy_go():
    pool = OpponentPool(max_snapshots=2, seed=0)
    for copy in "first", "second", "third":
        pool.add(copy)
    assert {pool.sample() for _ in range(100)} == {"second", "third"}


def test_random_and_careful_players_take_their_share_of_the_seats():
    pool = OpponentPool(random_prob=0.1, simple_prob=0.3, seed=0)
    assert isinstance(pool.sample(), RandomAgent)  # until there is a copy, everyone plays at random
    pool.add("copy")
    seated = [pool.sample() for _ in range(5000)]
    assert np.mean([isinstance(agent, RandomAgent) for agent in seated]) == pytest.approx(0.1, abs=0.02)
    assert np.mean([isinstance(agent, SimplePlayer) for agent in seated]) == pytest.approx(0.3, abs=0.02)
    assert np.mean([agent == "copy" for agent in seated]) == pytest.approx(0.6, abs=0.02)
