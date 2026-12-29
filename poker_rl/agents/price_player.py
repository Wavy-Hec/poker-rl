"""A second player with fixed rules, for a test that no bot has trained for."""

from ..constants import ALL_IN, CARDS, CHECK_CALL, FOLD, RAISE_HALF_POT, RAISE_POT
from .simple_player import RANKS


class PricePlayer:
    """Calls if its chance to win is at least the share of the pot that the call costs, as poker books advise.

    Bots train with SimplePlayers. They could learn the habits of that one player and still lose to
    others who play carefully. This one goes by other rules and is never used in training, so it shows
    whether they did.
    """

    def act(self, obs, mask, rng=None):
        cards = [card for card, flag in zip(CARDS, obs) if flag]
        put_in, most, made, pot = obs[52:56]
        price = most - put_in
        chance = chance_to_win(cards, made)
        if chance >= 0.6:
            return next(action for action in (RAISE_HALF_POT, RAISE_POT, ALL_IN, CHECK_CALL) if mask[action])
        return CHECK_CALL if price == 0 or chance >= price / (pot + price) else FOLD


def chance_to_win(cards, made):
    """A cautious guess. Before the flop it goes from 0.15 for seven-deuce to 0.81 for aces. After it, it is
    0.05 with nothing, 0.1 to 0.46 with a pair, and at least 0.65 with two pair or better.

    With these numbers the player does about as well as SimplePlayer.
    """
    ranks = sorted(RANKS.index(rank) for _, rank in cards)
    if len(cards) == 2:
        low, high = ranks
        if low == high:
            return 0.21 + 0.05 * high
        suited, neighbors = cards[0][0] == cards[1][0], high - low == 1
        return 0.08 + 0.015 * high + 0.012 * low + 0.04 * suited + 0.03 * neighbors
    if made >= 0.5:
        return 0.6 + 0.1 * made
    if made == 0.25:
        return 0.1 + 0.03 * max(ranks, key=ranks.count)  # the rank of the pair
    return 0.05
