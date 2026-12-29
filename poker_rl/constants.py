"""Facts about RLCard's no-limit hold'em that the rest of the code relies on (rlcard 1.2.0)."""

ENV_ID = "no-limit-holdem"

# The five actions, numbered as in RLCard's Action enum. A "pot" raise puts in chips equal
# to the pot, and that includes the call, so it is smaller than what players call a pot raise.
FOLD, CHECK_CALL, RAISE_HALF_POT, RAISE_POT, ALL_IN = range(5)
NUM_ACTIONS = 5

CARDS = [suit + rank for suit in "SHDC" for rank in "A23456789TJQK"]  # in the order of the flags

# What a network is told: 52 card flags (a player's own cards and the board share them), chips the
# player has put in, the most any player has put in, what the player's own cards make, the pot, how
# many opponents are still in the hand, and how many of those act after the player on later streets.
# New numbers have to go at the end, because older bots read only the first 54 or 55.
OBS_DIM = 58

INIT_CHIPS = 100
BIG_BLIND = 2  # the small blind is 1
