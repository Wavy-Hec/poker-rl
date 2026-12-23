"""What the person at the table sees and is asked, checked hand by hand.

The bots here play a fixed list of actions and the cards are fixed too, so every
expected number below was worked out by hand.
"""

import numpy as np
import pytest
from rlcard.games.base import Card

from server.game_session import GameSession
from server.hand_names import name_hand

FOLD, CALL, HALF, POT, ALL_IN = range(5)


class Scripted:
    """Plays the listed actions in order, then checks or calls."""

    def __init__(self, *actions, name="scripted"):
        self.actions = list(actions)
        self.name = name

    def probabilities(self, obs, mask):
        action = self.actions.pop(0) if self.actions else CALL
        assert mask[action], f"script wants illegal action {action}"
        return np.eye(5)[action]


def table(bots, button, hands=None, board=None, players=None):
    """Seat 0 is the person. `hands` maps a seat to its two cards, for example "SA HA"."""
    session = GameSession(bots=bots, num_players=players or len(bots) + 1, seed=0)
    session.button = button - 1
    session.new_hand()
    for seat, cards in (hands or {}).items():
        session.game.players[seat].hand = [Card(*code) for code in cards.split()]
    if board:
        session.game.dealer.deck = [Card(*code) for code in reversed(board.split())]
    return session


def run_until(session, *stops):
    """Let the bots act and the cards be dealt until it is one of `stops`; return every view."""
    views = [session.view()]
    while session.waiting_for not in stops:
        session.advance()
        views.append(session.view())
    return views


def labels(view):
    return [choice["label"] for choice in view["choices"]]


# Three players, button on seat 0: seat 1 posts the small blind and seat 2 the big blind,
# so the person acts first before the flop and last after it.


def test_button_moves_one_seat_every_hand():
    session = GameSession(bots=[Scripted(), Scripted()], num_players=3, seed=0)
    buttons = []
    for _ in range(6):
        session.new_hand()
        buttons.append(session.view()["button"])
        while session.waiting_for:
            session.act(CALL) if session.waiting_for == "you" else session.advance()
    first = buttons[0]
    assert buttons == [(first + i) % 3 for i in range(6)]


def test_last_bot_takes_every_seat_that_is_left():
    session = GameSession(bots=[Scripted(name="150k"), Scripted(name="3M")], num_players=6, seed=0)
    session.new_hand()
    names = [seat["name"] for seat in session.view()["seats"]]
    assert names == ["You", "150k", "3M", "3M", "3M", "3M"]


def test_buttons_say_what_each_choice_costs():
    # Everyone limps for 2, pot 6. Seat 1 bets the pot (6), seat 2 calls 6: pot 18.
    session = table([Scripted(CALL, POT), Scripted(CALL, CALL)], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert view["street"] == "flop"
    assert view["to_call"] == 6
    assert labels(view) == ["Fold", "Call 6", "Raise to 9", "Raise to 18", "All in for 98"]
    assert [(c["verb"], c["amount"]) for c in view["choices"]] == [
        ("Fold", None), ("Call", 6), ("Raise to", 9), ("Raise to", 18), ("All in", 98)
    ]


def test_a_call_that_takes_the_whole_stack_says_so():
    session = table([Scripted(ALL_IN), Scripted(FOLD)], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert labels(view) == ["Fold", "Call 98, all in"]
    assert (view["choices"][1]["verb"], view["choices"][1]["amount"]) == ("Call, all in", 98)


def test_folding_is_not_offered_when_checking_is_free():
    session = table([Scripted(), Scripted()], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert view["to_call"] == 0
    assert labels(view) == ["Check", "Bet 3", "Bet 6", "All in for 98"]


def test_every_choice_takes_exactly_the_chips_it_shows():
    rng = np.random.default_rng(0)
    session = GameSession(num_players=6, seed=0)
    checked = 0
    for _ in range(150):
        session.new_hand()
        while session.waiting_for:
            if session.waiting_for != "you":
                session.advance()
                continue
            choice = rng.choice(session.view()["choices"])
            before = session.view()["seats"][0]["stack"]
            session.act(choice["id"])
            assert before - session.view()["seats"][0]["stack"] == choice["chips"], choice
            checked += 1
    assert checked > 100


def test_last_call_stays_on_screen_until_the_next_street_is_dealt():
    session = table([Scripted(CALL), Scripted(CALL)], button=0)
    session.act(CALL)
    session.advance()
    session.advance()
    view = session.view()
    assert (view["street"], view["board"]) == ("preflop", [])
    assert [seat["bet"] for seat in view["seats"]] == [2, 2, 2]
    assert view["collected"] == 0
    assert session.waiting_for == "deal"

    session.advance()
    view = session.view()
    assert view["street"] == "flop" and len(view["board"]) == 3
    assert [seat["bet"] for seat in view["seats"]] == [0, 0, 0]
    assert (view["pot"], view["collected"]) == (6, 6)


def test_each_seat_says_only_what_it_did_on_this_street():
    session = table([Scripted(FOLD), Scripted(CALL, POT)], button=0)
    session.act(POT)  # first in, the engine's pot raise makes it 3
    said = [seat["said"] for seat in session.view()["seats"]]
    assert said == ["raise to 3", "small blind", "big blind"]

    view = run_until(session, "you")[-1]
    assert view["street"] == "flop"
    assert [seat["said"] for seat in view["seats"]] == [None, "folds", "bets 7"]


def test_cards_of_the_bots_stay_hidden_during_the_hand():
    session = table([Scripted(CALL), Scripted(CALL)], button=0)
    session.act(CALL)
    for view in run_until(session, "you"):
        assert [seat["cards"] for seat in view["seats"][1:]] == [None, None]


def test_a_pot_nobody_contests_goes_to_the_last_one_in():
    session = table([Scripted(CALL, POT), Scripted(FOLD)], button=0)
    session.act(CALL)
    run_until(session, "you")
    session.act(FOLD)
    view = run_until(session, None)[-1]
    assert view["result"]["winners"] == [1]
    assert view["result"]["won"] == [0, 12, 0]
    assert view["result"]["hands"] == {}  # no showdown, so nobody had to name a hand
    assert view["result"]["text"] == (
        "scripted wins the pot of 12, everyone else folded. You lose 2."
    )


def test_every_card_is_turned_over_once_the_hand_is_finished():
    session = table([Scripted(CALL, POT), Scripted(FOLD)], button=0, hands={2: "SJ HJ"})
    session.act(CALL)
    run_until(session, "you")
    assert session.view()["seats"][2]["cards"] is None
    session.act(FOLD)
    run_until(session, None)
    assert session.view()["seats"][2]["cards"] == ["SJ", "HJ"]


def test_showdown_turns_the_cards_over_and_names_the_winning_hand():
    session = table(
        [Scripted(), Scripted()],
        button=0,
        hands={0: "CK SK", 1: "SA C5", 2: "S8 S6"},
        board="SQ D5 H4 SJ D9",
    )
    while session.waiting_for:
        session.act(CALL) if session.waiting_for == "you" else session.advance()
    view = session.view()
    assert view["seats"][1]["cards"] == ["SA", "C5"]
    assert [seat["said"] for seat in view["seats"]] == ["win 6", "a pair of fives", "queen high"]
    assert view["result"]["text"] == "You win the pot of 6 with a pair of kings."
    assert view["result"]["winners"] == [0]
    assert view["result"]["won"] == [6, 0, 0]
    assert view["result"]["net"] == [4, -2, -2]
    assert view["result"]["hands"] == {
        "0": "a pair of kings",
        "1": "a pair of fives",
        "2": "queen high",
    }


def test_the_pot_is_pushed_to_the_winner():
    session = table(
        [Scripted(), Scripted()],
        button=0,
        hands={0: "C2 D7", 1: "SA HA", 2: "S8 S6"},
        board="SQ D5 H4 SJ D9",
    )
    while session.waiting_for:
        session.act(CALL) if session.waiting_for == "you" else session.advance()
    view = session.view()
    assert [seat["stack"] for seat in view["seats"]] == [98, 104, 98]
    assert (view["pot"], view["collected"]) == (0, 0)


def test_split_pot_names_everyone_who_shares_it():
    # The board plays for both, so nobody gains a chip. That used to leave no winner at all.
    session = table(
        [Scripted()], button=1, hands={0: "C2 D3", 1: "H2 S3"}, board="SA HK DQ CJ ST"
    )
    while session.waiting_for:
        session.act(CALL) if session.waiting_for == "you" else session.advance()
    result = session.view()["result"]
    assert result["winners"] == [0, 1]
    assert result["won"] == [2, 2]
    assert result["net"] == [0, 0]
    assert result["text"] == "You and scripted split 4 with a straight to the ace, 2 each."


def test_the_table_keeps_count_of_how_you_are_doing():
    session = table([Scripted()], button=1, hands={0: "SA HA", 1: "C7 D2"}, board="SK HQ D9 C4 S3")
    assert session.view()["standing"] == ""
    while session.waiting_for:
        session.act(CALL) if session.waiting_for == "you" else session.advance()
    assert session.view()["standing"] == "After 1 hand you are 2 chips up."
    session.bankroll = -1
    assert session.view()["standing"] == "After 1 hand you are 1 chip down."
    session.bankroll, session.hand_no = -120, 14
    assert session.view()["standing"] == "After 14 hands you are 120 chips down."
    session.bankroll = 0
    assert session.view()["standing"] == "After 14 hands you are even."
    session.start_over()
    session.new_hand()
    assert (session.view()["hand"], session.bankroll) == (1, 0)


def test_all_in_board_is_dealt_one_street_at_a_time_with_the_cards_face_up():
    session = table([Scripted(ALL_IN), Scripted(CALL)], button=0, hands={1: "SA HA", 2: "C7 D2"})
    session.act(FOLD)
    views = run_until(session, None)
    boards = [len(view["board"]) for view in views]
    assert [n for i, n in enumerate(boards) if n not in boards[:i]] == [0, 3, 4, 5]
    called = next(v for v in views if v["seats"][2]["all_in"])
    assert called["result"] is None and called["board"] == []
    assert called["seats"][1]["cards"] == ["SA", "HA"]
    assert called["seats"][2]["cards"] == ["C7", "D2"]


def test_what_a_bot_was_thinking_is_sent_only_after_the_hand():
    class Half(Scripted):
        def probabilities(self, obs, mask):
            return np.array([0.25, 0.75, 0, 0, 0])

    session = table([Half(), Half()], button=0)
    session.act(CALL)
    while session.waiting_for:
        assert all("odds" not in entry for entry in session.view()["log"])
        session.act(CALL) if session.waiting_for == "you" else session.advance()
    log = session.view()["log"]
    assert [e["odds"] for e in log if e["seat"] != 0] == [[0.25, 0.75, 0, 0, 0]] * len(
        [e for e in log if e["seat"] != 0]
    )
    assert all("odds" not in e for e in log if e["seat"] == 0)


def test_illegal_or_early_actions_change_nothing():
    session = table([Scripted(CALL), Scripted(CALL)], button=0)
    before = session.view()
    for action in (HALF, 7, -1):  # half the pot is not a legal opening raise in this engine
        session.act(action)
        assert session.view() == before
    session.act(CALL)
    waiting = session.view()
    session.act(CALL)  # a second click while the bots are acting
    assert session.view() == waiting


@pytest.mark.parametrize(
    "cards, name",
    [
        ("SA HK D9 C7 S5 H3 D2", "ace high"),
        ("SA HA D9 C7 S5 H3 D2", "a pair of aces"),
        ("S6 H6 D9 C7 SK H3 D2", "a pair of sixes"),
        ("SA HA D9 C9 S5 H5 D2", "two pair, aces and nines"),
        ("S8 H8 D8 CA S5 H3 D2", "three eights"),
        ("SA H2 D3 C4 S5 H9 DK", "a straight to the five"),
        ("ST HJ DQ CK SA H9 D2", "a straight to the ace"),
        ("S2 S5 S9 SJ SK H9 DK", "a flush, king high"),
        ("S9 H9 D9 C4 S4 H4 DK", "a full house, nines over fours"),
        ("S9 H9 D9 C9 S4 H4 DK", "four nines"),
        ("S5 S6 S7 S8 S9 H9 DK", "a straight flush to the nine"),
        ("ST SJ SQ SK SA H9 DK", "a royal flush"),
    ],
)
def test_hands_are_named_the_way_people_say_them(cards, name):
    assert name_hand(cards.split()) == name


def test_hand_names_agree_with_the_engine_that_picks_the_winner():
    from rlcard.games.limitholdem.utils import Hand

    category = {
        "high": 1, "a pair": 2, "two pair": 3, "three": 4, "a straight to": 5, "a flush": 6,
        "a full house": 7, "four": 8, "a straight flush": 9, "a royal flush": 9,
    }
    deck = [suit + rank for suit in "SHDC" for rank in "23456789TJQKA"]
    rng = np.random.default_rng(1)
    for _ in range(1500):
        cards = [str(c) for c in rng.choice(deck, 7, replace=False)]
        hand = Hand(cards)
        hand.evaluateHand()
        name = name_hand(cards)
        ours = 1 if name.endswith("high") and "flush" not in name else next(
            number for words, number in category.items() if name.startswith(words)
        )
        assert ours == hand.category, (cards, name)
