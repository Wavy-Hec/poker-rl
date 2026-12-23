"""One poker table for one browser: a person in one seat and bots in the others.

RLCard deals and runs the betting, the same engine the bots trained in. The table only
moves when it is told to, one action or one street at a time, so the server can pause in
between and the page can show each step.
"""

import numpy as np
import rlcard
from rlcard.games.limitholdem import PlayerStatus

from poker_rl.agents import RandomAgent
from poker_rl.constants import (
    ALL_IN, CHECK_CALL, ENV_ID, FOLD, NUM_ACTIONS, RAISE_HALF_POT, RAISE_POT,
)
from .hand_names import name_hand

STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


class GameSession:
    def __init__(self, bots=None, num_players=6, human_seat=0, seed=None):
        self.num_players = num_players
        self.human_seat = human_seat
        self.rng = np.random.default_rng(seed)
        self.env = rlcard.make(ENV_ID, config={"game_num_players": num_players, "seed": seed})
        self.game = self.env.game

        # Bots sit in the order given, and the last one takes every seat that is left.
        bots = bots or [RandomAgent(self.rng)]
        others = [seat for seat in range(num_players) if seat != human_seat]
        self.bots = {seat: bots[min(i, len(bots) - 1)] for i, seat in enumerate(others)}

        self.button = int(self.rng.integers(num_players))
        self.decision = 0  # counts what the person was asked, so a late click cannot answer twice
        self.start_over()

    def start_over(self):
        self.hand_no = 0
        self.bankroll = 0  # chips won or lost since then

    def new_hand(self):
        self.hand_no += 1
        self.decision += 1
        # RLCard keeps the same dealer for ever unless it is told who is next.
        self.button = (self.button + 1) % self.num_players
        self.game.dealer_id = self.button
        self.env.reset()

        self.board_shown = 0  # RLCard deals ahead when everyone is all in; the page catches up
        self.cards_up = False
        self.street_start = [0] * self.num_players  # chips in the pot when the street began
        small, big = (self.button + 1) % self.num_players, (self.button + 2) % self.num_players
        self.said = {small: "small blind", big: "big blind"}  # seat -> its last word this street
        self.log = []
        self.result = None

    # What happens next

    @property
    def waiting_for(self):
        """ "deal", "bot", "you", "showdown", or None once the hand is over."""
        if self.result:
            return None
        if self.board_shown < len(self.game.public_cards):
            return "deal"
        if self.env.is_over():
            return "showdown"
        return "you" if self.env.get_player_id() == self.human_seat else "bot"

    def advance(self):
        """Do the next thing that does not need the person."""
        step = self.waiting_for
        if step == "deal":
            self._deal_street()
        elif step == "bot":
            self._bot_acts()
        elif step == "showdown":
            self._settle()

    def act(self, action):
        """The person's decision. Out of turn or illegal, it is ignored."""
        if self.waiting_for == "you" and action in self._legal_actions():
            self.decision += 1
            self._play(self.human_seat, action)

    def _deal_street(self):
        self.board_shown = max(3, self.board_shown + 1)
        self.street_start = self._paid()
        self.said = {seat: words for seat, words in self.said.items() if self.folded(seat)}

    def _bot_acts(self):
        seat = self.env.get_player_id()
        state = self.env.get_state(seat)
        mask = np.isin(np.arange(NUM_ACTIONS), list(state["legal_actions"]))
        odds = np.asarray(self.bots[seat].probabilities(state["obs"], mask), dtype=np.float64)
        action = int(self.rng.choice(NUM_ACTIONS, p=odds / odds.sum()))
        self._play(seat, action, odds)

    def _play(self, seat, action, odds=None):
        street_open = max(self._bets()) > 0
        before = self._paid()[seat]
        self.env.step(action)
        paid = self._paid()[seat] - before

        words = self._describe(seat, action, paid, street_open)
        self.said[seat] = words
        entry = {"street": self._street(), "seat": seat, "said": words, "action": action}
        if odds is not None:
            entry["odds"] = [round(float(p), 3) for p in odds]
        self.log.append(entry)

        if self.env.is_over() and self.board_shown < 5 and len(self._still_in()) > 1:
            self.cards_up = True  # all in and called: nothing left to hide

    def _settle(self):
        net = [int(chips) for chips in self.env.get_payoffs()]
        # Chips that come back out of the pot. In a split nobody may gain anything, so
        # looking for a positive net result would miss the winners.
        won = [chips + paid for chips, paid in zip(net, self._paid())]
        winners = [seat for seat, chips in enumerate(won) if chips > 0]
        still_in = self._still_in()
        hands = {}
        if len(still_in) > 1:
            hands = {seat: name_hand(self._cards(seat) + self._board()) for seat in still_in}

        self.bankroll += net[self.human_seat]
        self.said.update(hands)
        for seat in winners:
            self.said[seat] = f"{self._verb(seat, 'win')} {won[seat]}"
        self.result = {
            "winners": winners,
            "won": won,
            "net": net,
            "hands": {str(seat): hand for seat, hand in hands.items()},
            "text": self._tell_result(winners, won, net, hands),
        }

    # Putting it into words

    def name(self, seat):
        return "You" if seat == self.human_seat else self.bots[seat].name

    def _verb(self, seat, verb):
        """ "raise" for the person, "raises" for a bot."""
        return verb if seat == self.human_seat else verb + "s"

    def _describe(self, seat, action, paid, street_open):
        if action == FOLD:
            return self._verb(seat, "fold")
        if action == CHECK_CALL and paid == 0:
            return self._verb(seat, "check")
        all_in = ", all in" if self._stack(seat) == 0 else ""
        if action == CHECK_CALL:
            return f"{self._verb(seat, 'call')} {paid}{all_in}"
        if not street_open:
            return f"{self._verb(seat, 'bet')} {paid}{all_in}"
        return f"{self._verb(seat, 'raise')} to {self._bets()[seat]}{all_in}"

    def _tell_result(self, winners, won, net, hands):
        first = winners[0]
        with_hand = f" with {hands[first]}" if hands else ", everyone else folded"
        if len(winners) == 1:
            text = f"{self.name(first)} {self._verb(first, 'win')} the pot of {won[first]}{with_hand}."
        else:
            names = " and ".join(self.name(seat) for seat in winners)
            each = f", {won[first]} each" if len({won[seat] for seat in winners}) == 1 else ""
            text = f"{names} split {sum(won)}{with_hand}{each}."
        if self.human_seat not in winners and net[self.human_seat] < 0:
            text += f" You lose {-net[self.human_seat]}."
        return text

    def standing(self):
        """How the person is doing, for example "After 14 hands you are 120 chips down"."""
        hands = self.hand_no if self.result else self.hand_no - 1
        if hands < 1:
            return ""
        direction = "up" if self.bankroll > 0 else "down"
        noun = "chip" if abs(self.bankroll) == 1 else "chips"
        chips = f"{abs(self.bankroll)} {noun} {direction}" if self.bankroll else "even"
        return f"After {hands} hand{'s' if hands > 1 else ''} you are {chips}."

    # What the page is told

    def view(self):
        over = self.result is not None
        won = self.result["won"] if over else [0] * self.num_players
        bets = [0] * self.num_players if over else self._bets()
        pot = 0 if over else sum(self._paid())  # the winner has it by then
        turn = self.env.get_player_id() if self.waiting_for in ("bot", "you") else None
        return {
            "type": "state",
            "hand": self.hand_no,
            "street": self._street(),
            "board": self._board(),
            "pot": pot,
            "collected": pot - sum(bets),
            "decision": self.decision,
            "to_call": self._to_call() if self.waiting_for == "you" else 0,
            "button": self.button,
            "you": self.human_seat,
            "seats": [
                {
                    "name": self.name(seat),
                    "stack": self._stack(seat) + won[seat],
                    "bet": bets[seat],
                    "folded": self.folded(seat),
                    "all_in": player.status == PlayerStatus.ALLIN,
                    "turn": seat == turn,
                    "said": self.said.get(seat),
                    "cards": self._cards(seat) if self._can_see(seat) else None,
                }
                for seat, player in enumerate(self.game.players)
            ],
            "choices": self._choices(),
            "log": self.log if over else [_without_odds(entry) for entry in self.log],
            "result": self.result,
            "bankroll": self.bankroll,
            "standing": self.standing(),
        }

    def _choices(self):
        """The person's options, each with the chips it takes from their stack."""
        if self.waiting_for != "you":
            return []
        legal = self._legal_actions()
        stack = self._stack(self.human_seat)
        bet = self._bets()[self.human_seat]
        pot = sum(self._paid())
        to_call = self._to_call()

        if not to_call:
            choices = [_choice(CHECK_CALL, "Check")]
        elif to_call < stack:
            choices = [_choice(FOLD, "Fold"), _choice(CHECK_CALL, "Call", to_call, to_call)]
        else:
            call = _choice(CHECK_CALL, "Call, all in", stack, stack, label=f"Call {stack}, all in")
            choices = [_choice(FOLD, "Fold"), call]
        verb = "Raise to" if max(self._bets()) else "Bet"
        for action, chips in ((RAISE_HALF_POT, pot // 2), (RAISE_POT, pot)):
            if action in legal and chips < stack:
                choices.append(_choice(action, verb, bet + chips, chips))
        if ALL_IN in legal:
            choices.append(_choice(ALL_IN, "All in", stack, stack, label=f"All in for {stack}"))
        return choices

    # Small facts about the hand

    def _street(self):
        return STREETS[self.board_shown]

    def _board(self):
        return [card.get_index() for card in self.game.public_cards[: self.board_shown]]

    def _cards(self, seat):
        return [card.get_index() for card in self.game.players[seat].hand]

    def _can_see(self, seat):
        """Your own cards, those of players who are all in and called, and all of them afterwards."""
        shown = self.cards_up and not self.folded(seat)
        return seat == self.human_seat or shown or self.result is not None

    def folded(self, seat):
        return self.game.players[seat].status == PlayerStatus.FOLDED

    def _still_in(self):
        return [seat for seat in range(self.num_players) if not self.folded(seat)]

    def _stack(self, seat):
        return int(self.game.players[seat].remained_chips)

    def _paid(self):
        """Chips each seat has put in during the whole hand."""
        return [int(player.in_chips) for player in self.game.players]

    def _bets(self):
        """Chips each seat has put in on this street."""
        return [paid - start for paid, start in zip(self._paid(), self.street_start)]

    def _to_call(self):
        bets = self._bets()
        return min(max(bets) - bets[self.human_seat], self._stack(self.human_seat))

    def _legal_actions(self):
        return [action.value for action in self.game.get_legal_actions()]


def _choice(action, verb, amount=None, chips=0, label=None):
    """One option: `amount` is what the button shows, `chips` is what leaves the stack."""
    label = label or (verb if amount is None else f"{verb} {amount}")
    return {"id": action, "verb": verb, "amount": amount, "label": label, "chips": chips}


def _without_odds(entry):
    return {key: value for key, value in entry.items() if key != "odds"}
