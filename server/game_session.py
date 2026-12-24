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
from poker_rl.env.observation import observe

from .hand_names import kicker, name_hand

STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
YOU = 0  # the person's seat


class GameSession:
    def __init__(self, bots=None, num_players=6, seed=None):
        self.num_players = num_players
        self.rng = np.random.default_rng(seed)
        self.env = rlcard.make(ENV_ID, config={"game_num_players": num_players, "seed": seed})
        self.game = self.env.game

        # Bots sit in the order given, and the last one takes every seat that is left.
        bots = bots or [RandomAgent(self.rng)]
        self.bots = {seat: bots[min(seat, len(bots)) - 1] for seat in range(1, num_players)}
        self.adviser = self.bots[num_players - 1]  # the most trained one, asked about your moves as well

        self.button = int(self.rng.integers(num_players))
        self.decision = 0  # counts what the person was asked, so a late click cannot answer twice
        self.start_over()

    def start_over(self):
        self.hand_no = 0
        self.bankroll = 0  # chips won or lost since then

    def new_hand(self):
        self.hand_no += 1
        self.decision += 1
        self.result = None
        # RLCard keeps the same dealer for ever unless it is told who is next. It posts the blinds
        # in the two seats after the dealer, but with two players the button has the small one.
        self.button = (self.button + 1) % self.num_players
        self.game.dealer_id = (self.button + 1) % 2 if self.num_players == 2 else self.button
        self.env.reset()
        self.game.dealer_id = self.button

        self.board_shown = 0  # RLCard deals ahead when everyone is all in; the page catches up
        self.cards_up = False
        self.paid_before = [0] * self.num_players  # chips each seat had put in before this street
        blinds = self._paid()
        # seat -> the last thing it did on this street
        self.said = {blinds.index(1): "small blind", blinds.index(2): "big blind"}
        self.log = []

    # What happens next

    @property
    def waiting_for(self):
        """ "deal", "bot", "you", "settle", or None once the hand is over."""
        if self.result:
            return None
        # RLCard also deals the rest of the board when everyone else has folded. Nobody wants to see it.
        if self.board_shown < len(self.game.public_cards) and len(self._still_in()) > 1:
            return "deal"
        if self.env.is_over():
            return "settle"
        return "you" if self.env.get_player_id() == YOU else "bot"

    def advance(self):
        """Do the next thing that does not need the person."""
        step = self.waiting_for
        if step == "deal":
            self._deal_street()
        elif step == "bot":
            self._bot_acts()
        elif step == "settle":
            self._settle()

    def act(self, action):
        """The person's decision. Out of turn or illegal, it is ignored."""
        if self.waiting_for == "you" and action in self._legal_actions():
            self.decision += 1
            # What the best bot would do with your cards. A random player has nothing to say about them.
            advice = None if self.adviser.name == "random" else self._chances(self.adviser, YOU)
            self._play(YOU, action, advice)

    def _deal_street(self):
        self.board_shown = max(3, self.board_shown + 1)
        self.paid_before = self._paid()
        self.said = {seat: words for seat, words in self.said.items() if self.folded(seat)}

    def _bot_acts(self):
        seat = self.env.get_player_id()
        chances = self._chances(self.bots[seat], seat)
        action = int(self.rng.choice(NUM_ACTIONS, p=chances))
        self._play(seat, action, chances)

    def _chances(self, bot, seat):
        """How likely this bot is to make each of the five moves in this seat."""
        state = self.env.get_state(seat)
        mask = [action in state["legal_actions"] for action in range(NUM_ACTIONS)]
        return bot.probabilities(observe(state), mask)

    def _play(self, seat, action, chances=None):
        someone_bet = max(self._bets()) > 0
        to_call = self._to_call(seat)
        before = self._paid()[seat]
        self.env.step(action)
        paid = self._paid()[seat] - before

        words = self._describe(seat, action, paid, someone_bet)
        self.said[seat] = words
        entry = {
            "street": self._street(), "seat": seat, "said": words, "action": action, "to_call": to_call,
        }
        if chances is not None:
            entry["chances"] = [round(float(p), 3) for p in chances]
        self.log.append(entry)

        if self.env.is_over() and self.board_shown < 5 and len(self._still_in()) > 1:
            self.cards_up = True  # all in and called: nothing left to hide

    def _settle(self):
        """Pay out the pot. Everyone starts a hand with the same stack, so there is only one."""
        paid = self._paid()
        # Whoever gets chips back is a winner. In a split nobody may gain anything.
        winners = [seat for seat, net in enumerate(self.env.get_payoffs()) if net + paid[seat] > 0]
        # What nobody matched returns to whoever bet it and was never part of the pot.
        unmatched = max(paid) - sorted(paid)[-2]
        pot = sum(paid) - unmatched

        # RLCard can split an even pot unevenly, so the sharing is done here. Chips that are left
        # over go to the first winners after the button.
        share, left_over = divmod(pot, len(winners))
        won = [0] * self.num_players
        for i, seat in enumerate(sorted(winners, key=self._after_button)):
            won[seat] = share + (i < left_over)
        net = [won[seat] - paid[seat] for seat in range(self.num_players)]
        net[winners[0]] += unmatched  # only a sole winner has chips that nobody matched

        still_in = self._still_in()
        hands = {seat: self._cards(seat) + self._board() for seat in still_in} if len(still_in) > 1 else {}
        for seat, cards in hands.items():
            # Next to the cards "two pair" or "straight" is enough.
            self.said[seat] = name_hand(cards).split(",")[0].split(" to the")[0].removeprefix("a ")
        for seat in winners:
            self.said[seat] = f"won {won[seat]}"
        self.bankroll += net[YOU]
        self.result = {
            "winners": winners,
            "won": won,
            "net": net,
            "text": self._tell_result(winners, won, net, hands),
        }

    # Putting it into words

    def name(self, seat):
        return "You" if seat == YOU else f"Seat {seat}"

    def _describe(self, seat, action, paid, someone_bet):
        if action == FOLD:
            return "folded"
        if action == CHECK_CALL and paid == 0:
            return "checked"
        all_in = self._stack(seat) == 0
        if action == CHECK_CALL:
            return f"called {paid}" + (", all in" if all_in else "")
        if all_in:
            return "went all in"
        bet = self._bets()[seat]
        return f"raised to {bet}" if someone_bet else f"bet {bet}"

    def _tell_result(self, winners, won, net, hands):
        first = winners[0]
        names = _listed([self.name(seat) for seat in winners])
        if not hands:
            text = f"{names} won a pot of {sum(won)} because everyone else folded."
        elif len(winners) == 1:
            losers = [cards for seat, cards in hands.items() if seat != first]
            card = kicker(hands[first], losers)
            text = f"{names} won a pot of {sum(won)} with {name_hand(hands[first])}"
            text += f", {card} kicker." if card else "."
        else:
            each = f", {won[first]} each" if len({won[seat] for seat in winners}) == 1 else ""
            text = f"{names} split a pot of {sum(won)} with {name_hand(hands[first])}{each}."
        gain = net[YOU]
        if gain:
            text += f" You gained {gain}." if gain > 0 else f" You lost {-gain}."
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
        bets = [0] * self.num_players if over else self._bets()
        pot = 0 if over else sum(self._paid())  # the winner has it by then
        turn = self.env.get_player_id() if self.waiting_for in ("bot", "you") else None
        return {
            "hand": self.hand_no,
            "street": self._street(),
            "board": self._board(),
            "pot": pot,
            "collected": pot - sum(bets),
            "decision": self.decision,
            "to_call": self._to_call(YOU) if self.waiting_for == "you" else 0,
            "button": self.button,
            "you": YOU,
            "seats": [
                {
                    "name": self.name(seat),
                    "trained": None if seat == YOU else self.bots[seat].name,
                    "stack": self._stack(seat),
                    "bet": bets[seat],
                    "folded": self.folded(seat),
                    "turn": seat == turn,
                    "said": self.said.get(seat),
                    "cards": self._cards(seat) if self._can_see(seat) else None,
                }
                for seat in range(self.num_players)
            ],
            "choices": self._choices(),
            "log": self.log if over else [_without_chances(entry) for entry in self.log],
            "result": self.result,
            "standing": self.standing(),
        }

    def _choices(self):
        """The person's options, each with the chips it takes from their stack."""
        if self.waiting_for != "you":
            return []
        legal = self._legal_actions()
        stack = self._stack(YOU)
        bet = self._bets()[YOU]
        pot = sum(self._paid())
        to_call = self._to_call(YOU)

        if not to_call:
            choices = [_choice(CHECK_CALL, "Check", "", 0, "Check")]
        else:
            all_in = ", all in" if to_call == stack else ""
            choices = [
                _choice(FOLD, "Fold", "", 0, "Fold"),
                _choice(CHECK_CALL, f"Call{all_in}", f"{to_call}", to_call, f"Call {to_call}{all_in}"),
            ]
        sizes = [(RAISE_HALF_POT, "Small ", pot // 2), (RAISE_POT, "Big ", pot)]
        sizes = [(action, size, chips) for action, size, chips in sizes if action in legal and chips < stack]
        for action, size, chips in sizes:
            size = size if len(sizes) == 2 else ""  # a single raise is neither small nor big
            if max(self._bets()):
                verb, amount = f"{size}raise".capitalize(), f"to {bet + chips}"
                choices.append(_choice(action, verb, amount, chips, f"{verb} {amount}"))
            else:
                verb = f"{size}bet".capitalize()
                choices.append(_choice(action, verb, f"{chips}", chips, f"{verb} of {chips}"))
        if ALL_IN in legal:
            total = bet + stack
            choices.append(_choice(ALL_IN, "All in", f"{total}", stack, f"All in, {total}"))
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
        return seat == YOU or shown or self.result is not None

    def folded(self, seat):
        return self.game.players[seat].status == PlayerStatus.FOLDED

    def _after_button(self, seat):
        """0 for the first seat after the button, 1 for the next, and so on."""
        return (seat - self.button - 1) % self.num_players

    def _still_in(self):
        return [seat for seat in range(self.num_players) if not self.folded(seat)]

    def _stack(self, seat):
        if self.result:  # RLCard does not push the pot to the winner
            return self.game.init_chips[seat] + self.result["net"][seat]
        return int(self.game.players[seat].remained_chips)

    def _paid(self):
        """Chips each seat has put in during the whole hand."""
        return [int(player.in_chips) for player in self.game.players]

    def _bets(self):
        """Chips each seat has put in on this street."""
        return [paid - before for paid, before in zip(self._paid(), self.paid_before)]

    def _to_call(self, seat):
        """What a call costs this seat. All stacks start equal, so it is never more than it has."""
        bets = self._bets()
        return max(bets) - bets[seat]

    def _legal_actions(self):
        return [action.value for action in self.game.get_legal_actions()]


def _choice(action, verb, amount, chips, label):
    """One option. A button shows `verb` above `amount`; `chips` is what leaves the stack."""
    return {"id": action, "verb": verb, "amount": amount, "chips": chips, "label": label}


def _without_chances(entry):
    return {key: value for key, value in entry.items() if key != "chances"}


def _listed(names):
    """ "You, Seat 2 and Seat 3" """
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
