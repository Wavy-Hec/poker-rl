"""The player with a few fixed rules that every bot can be measured against."""

import numpy as np
import pytest

from poker_rl.agents import RandomAgent, SimplePlayer
from poker_rl.constants import ALL_IN, CARDS, CHECK_CALL, FOLD, RAISE_HALF_POT, RAISE_POT
from poker_rl.env.observation import made_hand
from poker_rl.eval.evaluate import win_rate


def move(hand, board="", put_in=0, most=2, mask=(True,) * 5, newer=(3, 5, 3)):
    """What the simple player does with these cards, for example "SA HK"."""
    hand, board = hand.split(), board.split()
    flags = [card in hand + board for card in CARDS]
    return SimplePlayer().act(np.array([*flags, put_in, most, made_hand(hand, board), *newer]), np.array(mask))


@pytest.mark.parametrize("hand, expected", [
    ("S9 H9", RAISE_POT), ("SA HQ", RAISE_POT),  # nines or better, ace-king and ace-queen
    ("S8 H8", CHECK_CALL), ("SA HJ", CHECK_CALL), ("SK HQ", CHECK_CALL), ("ST HJ", CHECK_CALL),
    ("SA S5", CHECK_CALL), ("SA H5", FOLD), ("S7 S2", FOLD), ("S9 HT", FOLD),
])
def test_before_the_flop_it_goes_by_its_two_cards(hand, expected):
    assert move(hand) == expected


@pytest.mark.parametrize("hand, board, expected", [
    ("S7 H2", "D7 C2 HK", RAISE_POT),  # two pair
    ("ST H4", "DT C2 HK", CHECK_CALL),  # a pair of tens or better
    ("S9 H4", "D9 C2 HK", FOLD),  # a smaller one, for 50 chips
    ("SA HQ", "D7 C2 HK", FOLD),  # nothing
])
def test_after_the_flop_it_goes_by_the_hand_it_has_made(hand, board, expected):
    assert move(hand, board, put_in=10, most=60) == expected


def test_fair_hands_pay_up_to_ten_chips():
    assert move("ST HJ", put_in=2, most=12) == CHECK_CALL
    assert move("ST HJ", put_in=2, most=13) == FOLD
    assert move("S7 H4", "D7 C2 HK", put_in=10, most=20) == CHECK_CALL
    assert move("SA HQ", "D7 C2 HK", put_in=10, most=15) == FOLD  # nothing isn't worth 5 either


def test_it_never_folds_if_checking_is_free():
    assert move("S7 H2", put_in=2, most=2) == CHECK_CALL
    assert move("SA HQ", "D7 C2 HK", put_in=2, most=2) == CHECK_CALL


def test_a_good_hand_takes_the_raise_that_is_left():
    assert move("SA HA", mask=(True, True, True, False, True)) == RAISE_HALF_POT
    assert move("SA HA", mask=(True, True, False, False, True)) == ALL_IN
    assert move("SA HA", mask=(True, True, False, False, False)) == CHECK_CALL


@pytest.mark.parametrize("newer", [(), (3, 5, 0), (550, 1, 1)])
def test_it_plays_as_it_did_before_there_were_more_numbers(newer):
    assert move("SA HA", newer=newer) == RAISE_POT
    assert move("ST HJ", put_in=2, most=12, newer=newer) == CHECK_CALL
    assert move("ST HJ", put_in=2, most=13, newer=newer) == FOLD


def test_it_beats_random_players():
    won, ci95 = win_rate(SimplePlayer(), RandomAgent(), num_players=6, episodes=3000, seed=0)
    assert won > ci95
