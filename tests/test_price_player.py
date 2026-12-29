"""The second player with fixed rules, who is never part of training."""

import numpy as np
import pytest

from poker_rl.agents import PricePlayer, RandomAgent
from poker_rl.constants import ALL_IN, CARDS, CHECK_CALL, FOLD, RAISE_HALF_POT, RAISE_POT
from poker_rl.env.observation import made_hand
from poker_rl.eval.evaluate import win_rate


def move(hand, board="", put_in=0, most=2, pot=3, mask=(True,) * 5):
    """What this player does with these cards, for example "SA HK"."""
    hand, board = hand.split(), board.split()
    flags = [card in hand + board for card in CARDS]
    return PricePlayer().act(np.array([*flags, put_in, most, made_hand(hand, board), pot, 3, 1]), np.array(mask))


@pytest.mark.parametrize("hand, expected", [
    ("SA HA", RAISE_HALF_POT), ("ST HT", RAISE_HALF_POT),  # tens or better
    ("S9 H9", CHECK_CALL), ("S6 H6", CHECK_CALL), ("SA HK", CHECK_CALL), ("SA SQ", CHECK_CALL),
    ("S5 H5", FOLD), ("SA HQ", FOLD), ("S7 H2", FOLD),
])
def test_before_the_flop_a_call_costs_two_fifths_of_the_pot(hand, expected):
    assert move(hand) == expected


def test_the_same_hand_calls_when_the_price_is_low_and_folds_when_it_is_high():
    assert move("SK HJ", put_in=1, most=2, pot=7) == CHECK_CALL  # 1 for a pot of 8
    assert move("SA HK", put_in=0, most=8, pot=12) == CHECK_CALL  # 8 for a pot of 20
    assert move("SA HK", put_in=0, most=100, pot=103) == FOLD  # 100 for a pot of 203


@pytest.mark.parametrize("hand, board, expected", [
    ("S7 H2", "D7 C2 HK", RAISE_HALF_POT),  # two pair
    ("SK H4", "DK C2 H7", CHECK_CALL),  # a pair of kings
    ("ST H4", "DT C2 HK", CHECK_CALL),  # a pair of tens
    ("S7 H4", "D7 C2 HK", FOLD),  # a pair of sevens
    ("SA HQ", "D7 C2 HK", FOLD),  # nothing
])
def test_after_the_flop_it_goes_by_the_hand_it_has_made(hand, board, expected):
    assert move(hand, board, put_in=10, most=30, pot=40) == expected  # 20 for a pot of 60


def test_it_never_folds_if_checking_is_free():
    assert move("S7 H2", put_in=2, most=2) == CHECK_CALL


def test_a_good_hand_takes_the_raise_that_is_left():
    assert move("SA HA", mask=(True, True, False, True, True)) == RAISE_POT
    assert move("SA HA", mask=(True, True, False, False, True)) == ALL_IN
    assert move("SA HA", mask=(True, True, False, False, False)) == CHECK_CALL


def test_it_beats_random_players():
    won, ci95 = win_rate(PricePlayer(), RandomAgent(), num_players=6, episodes=3000, seed=0)
    assert won > ci95
