"""Shared constants for the RLCard no-limit-holdem action/space conventions.

RLCard's NLHE uses a fixed, discretized action set (verified against rlcard 1.2.0):
    0 FOLD, 1 CHECK_CALL, 2 RAISE_HALF_POT, 3 RAISE_POT, 4 ALL_IN
Observation is a 54-dim float vector; default stacks are 100 chips with blinds 1/2.
"""

ENV_ID = "no-limit-holdem"

NUM_ACTIONS = 5
OBS_DIM = 54

# Action id -> internal name (matches rlcard's Action enum)
ACTION_NAMES = {
    0: "FOLD",
    1: "CHECK_CALL",
    2: "RAISE_HALF_POT",
    3: "RAISE_POT",
    4: "ALL_IN",
}

# Action id -> human-friendly label for the web UI / CLI
ACTION_LABELS = {
    0: "Fold",
    1: "Check / Call",
    2: "Raise ½ Pot",
    3: "Raise Pot",
    4: "All-in",
}

DEFAULT_NUM_PLAYERS = 6
INIT_CHIPS = 100
SMALL_BLIND = 1
BIG_BLIND = 2  # reward is normalized to big blinds by dividing chip payoffs by this
