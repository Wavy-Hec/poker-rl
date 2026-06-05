"""Live 6-max table for one web client.

Wraps the SAME RLCard NLHE engine used in training. A human occupies one seat; the
trained policy plays the other seats. The session is driven *externally* one step at
a time (``step_ai`` / ``human_action``) so the server can pace AI actions and stream
each one to the browser for a real-time feel.
"""

import numpy as np

import rlcard
from rlcard.games.limitholdem.utils import Hand

from poker_rl.constants import ACTION_LABELS, BIG_BLIND, ENV_ID, INIT_CHIPS, NUM_ACTIONS

SUIT_SYMBOL = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
RANK_DISPLAY = {"T": "10"}

HAND_CATEGORY = {
    1: "High Card", 2: "Pair", 3: "Two Pair", 4: "Three of a Kind", 5: "Straight",
    6: "Flush", 7: "Full House", 8: "Four of a Kind", 9: "Straight Flush",
}
# Compact labels for the per-seat "last action" bubble.
SHORT_ACTION = {0: "Fold", 2: "Raise ½", 3: "Raise pot", 4: "All-in"}


def hand_category_name(hole_codes, board_codes):
    """Name the best 5-card hand from 2 hole + 5 board cards (get_index codes)."""
    cards = list(hole_codes) + list(board_codes)
    if len(cards) != 7:
        return None  # no showdown (hand ended before the river ran out)
    h = Hand(cards)
    h.evaluateHand()
    if h.category == 9 and {c[1] for c in h.best_five} == {"T", "J", "Q", "K", "A"}:
        return "Royal Flush"
    return HAND_CATEGORY.get(h.category, "")


def card_to_dict(code):
    """RLCard get_index() codes are suit-first (e.g. 'S9', 'CT'); be order-robust."""
    if code[0] in "SHDC":
        suit, rank = code[0], code[1]
    else:
        suit, rank = code[1], code[0]
    return {
        "code": code,
        "rank": RANK_DISPLAY.get(rank, rank),
        "suit": suit,
        "symbol": SUIT_SYMBOL[suit],
        "red": suit in ("H", "D"),
    }


def _stage_name(num_board):
    return {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}.get(num_board, "")


class GameSession:
    def __init__(self, agent=None, num_players=6, human_seat=0, seed=None):
        self.num_players = num_players
        self.human_seat = human_seat
        self.agent = agent  # PolicyAgent, or None -> AI plays random
        self.env = rlcard.make(ENV_ID, config={"game_num_players": num_players, "seed": seed})
        self.game = self.env.game
        self.rng = np.random.default_rng(seed)

        self.hand_no = 0
        self.bankroll_bb = 0.0
        self._hand_over = True
        self._mask = np.zeros(NUM_ACTIONS, dtype=bool)
        self.last_result = None
        self.last_actions = {}  # seat -> last action label this hand

    # ---------------------------------------------------------------- internals
    def _obs_mask_for(self, pid):
        s = self.env.get_state(pid)
        obs = np.asarray(s["obs"], dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        for a in s["legal_actions"].keys():
            mask[int(a)] = True
        return obs, mask

    def _current(self):
        return None if (self._hand_over or self.env.is_over()) else self.env.get_player_id()

    @property
    def awaiting_human(self):
        return self._current() == self.human_seat

    def is_hand_over(self):
        return self._hand_over

    def _record_action(self, pid, action_id):
        """Store a human-readable last-action label for a seat (call before stepping,
        so the chips still reflect the pre-action state for check-vs-call)."""
        if action_id == 1:
            max_bet = max(p.in_chips for p in self.game.players)
            label = "Call" if self.game.players[pid].in_chips < max_bet else "Check"
        else:
            label = SHORT_ACTION.get(action_id, "")
        self.last_actions[pid] = label

    def _finish_hand(self):
        self._hand_over = True
        payoffs = self.env.get_payoffs()
        self.bankroll_bb += float(payoffs[self.human_seat]) / BIG_BLIND
        board = [c.get_index() for c in self.game.public_cards]
        revealed, hand_names = {}, {}
        for i, p in enumerate(self.game.players):
            if "FOLDED" not in str(p.status):  # showdown: reveal non-folded hands
                hole = [c.get_index() for c in p.hand]
                revealed[i] = [card_to_dict(c) for c in hole]
                name = hand_category_name(hole, board)  # None unless 5 board cards
                if name:
                    hand_names[i] = name
        self.last_result = {
            "payoffs_bb": [round(float(p) / BIG_BLIND, 1) for p in payoffs],
            "winners": [i for i, p in enumerate(payoffs) if p > 0],
            "revealed": revealed,
            "hand_names": hand_names,
        }

    # ------------------------------------------------------------------ driving
    def new_hand(self):
        self.env.reset()
        self.game = self.env.game
        self.hand_no += 1
        self._hand_over = False
        self.last_result = None
        self.last_actions = {}
        if self.awaiting_human:
            _, self._mask = self._obs_mask_for(self.human_seat)
        return self.view()

    def step_ai(self):
        """Perform exactly one AI action if it's an AI seat's turn."""
        if self._hand_over or self.env.is_over():
            self._finish_hand() if not self._hand_over else None
            return self.view()
        pid = self.env.get_player_id()
        if pid == self.human_seat:
            _, self._mask = self._obs_mask_for(pid)
            return self.view()
        obs, mask = self._obs_mask_for(pid)
        if self.agent is None:
            action = int(self.rng.choice(np.flatnonzero(mask)))
        else:
            action = self.agent.act(obs, mask, self.rng)
        self._record_action(pid, action)
        self.env.step(action)
        if self.env.is_over():
            self._finish_hand()
        elif self.awaiting_human:
            _, self._mask = self._obs_mask_for(self.human_seat)
        return self.view()

    def human_action(self, action_id):
        if self._hand_over or not self.awaiting_human:
            return self.view()
        action_id = int(action_id)
        if not self._mask[action_id]:
            return self.view()  # ignore illegal clicks defensively
        self._record_action(self.human_seat, action_id)
        self.env.step(action_id)
        if self.env.is_over():
            self._finish_hand()
        elif self.awaiting_human:
            _, self._mask = self._obs_mask_for(self.human_seat)
        return self.view()

    # -------------------------------------------------------------------- views
    def view(self):
        g = self.game
        current = self._current()
        players = []
        for i, p in enumerate(g.players):
            players.append(
                {
                    "seat": i,
                    "is_human": i == self.human_seat,
                    "stack": int(p.remained_chips),
                    "bet": int(p.in_chips),
                    "folded": "FOLDED" in str(p.status),
                    "is_button": i == g.dealer_id,
                    "is_current": i == current,
                    "last_action": self.last_actions.get(i),
                }
            )
        pot = sum(INIT_CHIPS - p.remained_chips for p in g.players)
        legal = []
        if self.awaiting_human:
            legal = [
                {"id": int(a), "label": ACTION_LABELS[int(a)]}
                for a in np.flatnonzero(self._mask)
            ]
        return {
            "type": "state",
            "hand_no": self.hand_no,
            "num_players": self.num_players,
            "human_seat": self.human_seat,
            "button": g.dealer_id,
            "stage": _stage_name(len(g.public_cards)),
            "pot": int(pot),
            "board": [card_to_dict(c.get_index()) for c in g.public_cards],
            "human_cards": [card_to_dict(c.get_index()) for c in g.players[self.human_seat].hand],
            "players": players,
            "current": current,
            "awaiting_human": self.awaiting_human,
            "legal_actions": legal,
            "hand_over": self._hand_over,
            "result": self.last_result,
            "bankroll_bb": round(self.bankroll_bb, 1),
        }
