"""A player with a few fixed rules, to measure the bots against."""

from ..constants import ALL_IN, CARDS, CHECK_CALL, FOLD, RAISE_HALF_POT, RAISE_POT

RANKS = "23456789TJQKA"
NINE, TEN, QUEEN, ACE = (RANKS.index(rank) for rank in "9TQA")
CHEAP = 10  # chips


class SimplePlayer:
    """Raises good hands, calls with fair ones and folds the rest, like a careful beginner.

    It never learns, and of what a bot is told it uses only the first 55 numbers, as it did before
    there were more. So what a bot wins or loses against it can be compared from one training run to
    the next.
    """

    def act(self, obs, mask, rng=None):
        cards = [card for card, flag in zip(CARDS, obs) if flag]
        put_in, most, made = obs[52:55]
        price = most - put_in
        ranks = sorted(RANKS.index(rank) for _, rank in cards)
        if len(cards) == 2:  # before the flop
            low, high = ranks
            suited = cards[0][0] == cards[1][0]
            good = (low == high and low >= NINE) or (low >= QUEEN and high == ACE)
            fair = low == high or low >= TEN or (high == ACE and suited)
            limit = CHEAP
        else:
            good = made >= 0.5  # two pair or better, even if the board has one of the pairs
            fair = made == 0.25  # a pair
            limit = CHEAP if max(ranks, key=ranks.count) < TEN else price  # a high pair pays any price
        if good:
            return next(action for action in (RAISE_POT, RAISE_HALF_POT, ALL_IN, CHECK_CALL) if mask[action])
        return CHECK_CALL if price == 0 or (fair and price <= limit) else FOLD
