"""What a player at the table is told before a move, and which moves they may make."""

import numpy as np

from ..constants import FOLD, NUM_ACTIONS

STRAIGHTS = [set("A23456789TJQKA"[low : low + 5]) for low in range(10)]


def observe(state):
    """RLCard's 54 numbers for a player, and one more for the hand that their own two cards make."""
    cards = state["raw_obs"]
    return np.append(state["obs"], made_hand(cards["hand"], cards["public_cards"])).astype(np.float32)


def allowed_moves(state):
    """RLCard's rules, but nobody may fold if checking is free.

    Whoever checks can still fold to the next bet, so folding is never better there. Even so, after
    3 million steps the bots that were allowed to do it still folded most of the big blinds that
    nobody had raised.
    """
    put_in, most = state["obs"][52:]
    allowed = np.array([move in state["legal_actions"] for move in range(NUM_ACTIONS)])
    allowed[FOLD] = put_in < most
    return allowed


def made_hand(hand, board):
    """0.25 for a pair, 0.5 for two pair, up to 2 for a straight flush, but 0 if the board alone makes
    the same kind of hand.

    RLCard's flags for the cards don't say which are the player's own, so aces on K-7-2 look like
    7-2 on A-A-K. This is one number and not a flag for each kind of hand, because what the network
    learns from the many pairs then also holds for flushes, which it hardly ever sees.
    """
    kind = best_kind(hand + board)
    return kind / 4 if kind > best_kind(board) else 0


def best_kind(cards):
    """The best hand among some cards such as "SA": 0 for nothing, 1 for a pair, up to 8 for a straight flush."""
    ranks = [rank for _, rank in cards]
    most, second, *_ = sorted((ranks.count(rank) for rank in set(ranks)), reverse=True) + [0, 0]
    suited = ([rank for own, rank in cards if own == suit] for suit in "SHDC")
    flush = next((ranks for ranks in suited if len(ranks) >= 5), [])
    kinds = [
        most == 2,
        second == 2,
        most == 3,
        has_straight(ranks),
        len(flush) >= 5,
        most == 3 and second >= 2,
        most == 4,
        has_straight(flush),
    ]
    return max((kind for kind, made in enumerate(kinds, 1) if made), default=0)


def has_straight(ranks):
    return any(straight.issubset(ranks) for straight in STRAIGHTS)
