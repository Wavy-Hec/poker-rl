"""Name a poker hand the way people say it: "two pair, kings and fives"."""

from collections import Counter
from itertools import combinations

RANKS = "23456789TJQKA"
WORDS = "two three four five six seven eight nine ten jack queen king ace".split()


def name_hand(cards):
    """Name the best five of the given cards. A card is suit then rank, for example "SA"."""
    kind, ranks = _best(cards)
    one = [WORDS[rank] for rank in ranks]
    many = [word + ("es" if word == "six" else "s") for word in one]
    if kind == 8 and one[0] == "ace":
        return "a royal flush"
    return {
        8: f"a straight flush to the {one[0]}",
        7: f"four {many[0]}",
        6: f"a full house, {many[0]} over {many[1]}",
        5: f"a flush, {one[0]} high",
        4: f"a straight to the {one[0]}",
        3: f"three {many[0]}",
        2: f"two pair, {many[0]} and {many[1]}",
        1: f"a pair of {many[0]}",
        0: f"{one[0]} high",
    }[kind]


def kicker(winner, losers):
    """The card that beat the best of the losers, or None if their hands have different names."""
    closest = max(losers, key=_best)
    if name_hand(closest) != name_hand(winner):
        return None
    for ours, theirs in zip(_best(winner)[1], _best(closest)[1]):
        if ours != theirs:
            return WORDS[ours]
    return None


def _best(cards):
    return max(_strength(five) for five in combinations(cards, 5))


def _strength(five):
    """Return (kind, ranks), where a better hand always compares higher."""
    counts = Counter(RANKS.index(card[1]) for card in five)
    # Most repeated rank first, then highest: K K 5 5 9 becomes [king, five, nine].
    ranks = sorted(counts, key=lambda rank: (counts[rank], rank), reverse=True)
    shape = sorted(counts.values(), reverse=True)
    if ranks == [12, 3, 2, 1, 0]:
        ranks = [3, 2, 1, 0, -1]  # in A 2 3 4 5 the ace is low
    flush = len({card[0] for card in five}) == 1
    straight = len(ranks) == 5 and ranks[0] - ranks[4] == 4
    if straight:
        return (8 if flush else 4), ranks
    if flush:
        return 5, ranks
    kinds = {(4, 1): 7, (3, 2): 6, (3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1}
    return kinds.get(tuple(shape), 0), ranks
