"""What the person at the table sees and is asked, checked hand by hand.

The bots here play a fixed list of actions and the cards are fixed too, so every
expected number below was worked out by hand.
"""

import re

import numpy as np
import pytest
from rlcard.games.base import Card

from server.game_session import GameSession
from server.hand_names import kicker, name_hand

ROYAL_BOARD = "SA SK SQ SJ ST"  # the best hand is on the table, so nobody can beat anybody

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
    session.adviser = Scripted()  # or the last bot would use up its list on your moves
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


def call_to_the_end(session):
    """Check or call whenever it is your turn, until the hand is over."""
    while session.waiting_for:
        if session.waiting_for == "you":
            session.act(CALL)
        else:
            session.advance()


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
        call_to_the_end(session)
    first = buttons[0]
    assert buttons == [(first + i) % 3 for i in range(6)]


def test_with_two_players_the_button_has_the_small_blind_and_acts_last_after_the_flop():
    session = table([Scripted()], button=0)
    assert [seat["said"] for seat in session.view()["seats"]] == ["small blind", "big blind"]
    assert [seat["bet"] for seat in session.view()["seats"]] == [1, 2]
    assert session.waiting_for == "you"
    session.act(CALL)
    session.advance()  # the big blind checks
    session.advance()  # the flop
    assert session.waiting_for == "bot"


def test_last_bot_takes_every_seat_that_is_left():
    session = GameSession(bots=[Scripted(name="150k"), Scripted(name="3M")], num_players=6, seed=0)
    session.new_hand()
    seats = session.view()["seats"]
    assert [seat["trained"] for seat in seats] == [None, "150k", "3M", "3M", "3M", "3M"]
    assert [seat["name"] for seat in seats] == ["You", "Seat 1", "Seat 2", "Seat 3", "Seat 4", "Seat 5"]


def test_buttons_say_what_each_choice_costs():
    # Everyone limps for 2, pot 6. Seat 1 bets the pot (6), seat 2 calls 6: pot 18.
    session = table([Scripted(CALL, POT), Scripted(CALL, CALL)], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert view["street"] == "flop"
    assert view["to_call"] == 6
    assert labels(view) == ["Fold", "Call 6", "Small raise to 9", "Big raise to 18", "All in, 98"]
    assert [(c["verb"], c["amount"]) for c in view["choices"]] == [
        ("Fold", ""), ("Call", "6"), ("Small raise", "to 9"), ("Big raise", "to 18"), ("All in", "98")
    ]


def test_a_size_is_only_named_when_there_are_two():
    # First in, half the pot would not be more than the call, so there is one raise.
    session = table([Scripted(), Scripted()], button=0)
    view = session.view()
    assert labels(view) == ["Fold", "Call 2", "Raise to 3", "All in, 100"]
    assert (view["choices"][2]["verb"], view["choices"][2]["amount"]) == ("Raise", "to 3")


def test_a_call_that_takes_the_whole_stack_says_so():
    session = table([Scripted(ALL_IN), Scripted(FOLD)], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert labels(view) == ["Fold", "Call 98, all in"]
    assert (view["choices"][1]["verb"], view["choices"][1]["amount"]) == ("Call, all in", "98")


def test_folding_is_not_offered_when_checking_is_free():
    session = table([Scripted(), Scripted()], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert view["to_call"] == 0
    assert labels(view) == ["Check", "Small bet of 3", "Big bet of 6", "All in, 98"]
    assert (view["choices"][1]["verb"], view["choices"][1]["amount"]) == ("Small bet", "3")
    session.act(FOLD)
    assert session.view() == view


def test_a_bot_cannot_fold_when_checking_is_free_either():
    class Timid(Scripted):
        def probabilities(self, obs, mask):
            return np.eye(5)[FOLD if mask[FOLD] else CALL]

    session = table([Timid(), Timid()], button=0)
    session.act(CALL)
    run_until(session, "you", None)
    assert [entry["said"] for entry in session.log] == ["called 2", "folded", "checked", "checked"]


def test_all_in_counts_what_is_already_in_like_a_raise_does():
    # The person is in for 2 and seat 2 makes it 8. All in means the other 98 too, so 100.
    session = table([Scripted(CALL), Scripted(POT)], button=0)
    session.act(CALL)
    view = run_until(session, "you")[-1]
    assert view["to_call"] == 6
    assert view["choices"][-1]["label"] == "All in, 100"
    assert view["choices"][-1]["chips"] == 98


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
    assert said == ["raised to 3", "small blind", "big blind"]

    view = run_until(session, "you")[-1]
    assert view["street"] == "flop"
    assert [seat["said"] for seat in view["seats"]] == [None, "folded", "bet 7"]


def test_cards_of_the_bots_stay_hidden_during_the_hand():
    session = table([Scripted(CALL), Scripted(CALL)], button=0)
    session.act(CALL)
    for view in run_until(session, "you"):
        assert [seat["cards"] for seat in view["seats"][1:]] == [None, None]


def test_a_pot_nobody_contests_goes_to_the_last_one_in():
    session = table([Scripted(CALL, POT), Scripted(CALL, FOLD)], button=0)
    session.act(CALL)
    run_until(session, "you")
    session.act(FOLD)
    view = run_until(session, None)[-1]
    assert view["result"]["winners"] == [1]
    assert view["result"]["won"] == [0, 6, 0]
    assert view["result"]["text"] == (
        "Seat 1 won a pot of 6 because everyone else folded. You lost 2."
    )


def test_no_more_cards_are_dealt_once_everyone_else_has_folded():
    session = table([Scripted(FOLD), Scripted(FOLD)], button=0)
    session.act(ALL_IN)
    assert all(view["board"] == [] for view in run_until(session, None))


def test_chips_nobody_matched_go_back_and_are_not_winnings():
    # All in for 100 against blinds of 1 and 2: the pot is those 3 and the 2 that match them.
    session = table([Scripted(FOLD), Scripted(FOLD)], button=0)
    session.act(ALL_IN)
    view = run_until(session, None)[-1]
    assert view["result"]["won"] == [5, 0, 0]
    assert view["result"]["text"] == (
        "You won a pot of 5 because everyone else folded. You gained 3."
    )
    assert [seat["stack"] for seat in view["seats"]] == [103, 99, 98]


def test_the_big_blind_wins_the_small_one_when_everyone_folds():
    session = table([Scripted(FOLD), Scripted()], button=0)
    session.act(FOLD)
    view = run_until(session, None)[-1]
    assert view["result"]["text"] == "Seat 2 won a pot of 2 because everyone else folded."
    assert [seat["stack"] for seat in view["seats"]] == [100, 99, 101]


def test_every_card_is_turned_over_once_the_hand_is_finished():
    session = table([Scripted(CALL, POT), Scripted(CALL, FOLD)], button=0, hands={2: "SJ HJ"})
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
    call_to_the_end(session)
    view = session.view()
    assert view["seats"][1]["cards"] == ["SA", "C5"]
    assert [seat["said"] for seat in view["seats"]] == ["won 6", "pair of fives", "queen high"]
    assert view["result"]["text"] == "You won a pot of 6 with a pair of kings. You gained 4."
    assert view["result"]["winners"] == [0]
    assert view["result"]["won"] == [6, 0, 0]
    assert view["result"]["net"] == [4, -2, -2]


def test_the_pot_is_pushed_to_the_winner():
    session = table(
        [Scripted(), Scripted()],
        button=0,
        hands={0: "C2 D7", 1: "SA HA", 2: "S8 S6"},
        board="SQ D5 H4 SJ D9",
    )
    call_to_the_end(session)
    view = session.view()
    assert [seat["stack"] for seat in view["seats"]] == [98, 104, 98]
    assert (view["pot"], view["collected"]) == (0, 0)


def test_split_pot_names_everyone_who_shares_it():
    # The board plays for both, so nobody gains a chip. That used to leave no winner at all.
    session = table(
        [Scripted()], button=1, hands={0: "C2 D3", 1: "H2 S3"}, board="SA HK DQ CJ ST"
    )
    call_to_the_end(session)
    result = session.view()["result"]
    assert result["winners"] == [0, 1]
    assert result["won"] == [2, 2]
    assert result["net"] == [0, 0]
    assert result["text"] == (
        "You and Seat 1 split a pot of 4 with a straight to the ace, 2 each."
    )


def test_an_even_pot_is_split_evenly():
    # Both blinds fold, the other three are all in: 303 chips for three winners.
    bots = [Scripted(FOLD), Scripted(FOLD), Scripted(ALL_IN), Scripted(CALL)]
    session = table(bots, button=0, hands={0: "C2 D3", 3: "H2 C3", 4: "C4 D5"}, board=ROYAL_BOARD)
    run_until(session, "you")
    session.act(CALL)
    result = run_until(session, None)[-1]["result"]
    assert result["won"] == [101, 0, 0, 101, 101]
    assert result["net"] == [1, -1, -2, 1, 1]
    assert result["text"] == (
        "You, Seat 3 and Seat 4 split a pot of 303 with a royal flush, 101 each. You gained 1."
    )


def test_the_odd_chip_goes_to_the_first_winner_after_the_button():
    bots = [Scripted(FOLD), Scripted(CALL), Scripted(ALL_IN)]
    session = table(bots, button=0, hands={0: "C2 D3", 2: "H2 C3", 3: "C4 D5"}, board=ROYAL_BOARD)
    run_until(session, "you")
    session.act(CALL)
    result = run_until(session, None)[-1]["result"]
    assert result["won"] == [100, 0, 101, 100]
    assert result["text"] == "You, Seat 2 and Seat 3 split a pot of 301 with a royal flush."


def test_all_in_is_said_in_words_that_fit_a_sentence():
    session = table([Scripted(POT), Scripted(ALL_IN)], button=0)
    session.act(CALL)
    session.advance()  # the small blind puts in the pot of 5 on top of its 1
    session.advance()
    assert [seat["said"] for seat in session.view()["seats"]] == ["called 2", "raised to 6", "went all in"]


def test_the_kicker_is_named_when_it_decides():
    session = table(
        [Scripted(), Scripted()],
        button=0,
        hands={0: "DA CK", 1: "DJ CQ", 2: "C2 D3"},
        board="H4 S8 CT DT C4",
    )
    call_to_the_end(session)
    assert session.view()["result"]["text"] == (
        "You won a pot of 6 with two pair, tens and fours, ace kicker. You gained 4."
    )
    assert [seat["said"] for seat in session.view()["seats"]] == ["won 6", "two pair", "two pair"]


def test_the_kicker_is_the_card_that_beat_the_best_of_the_others():
    # Seat 2 has a king as well, so it is the queen that wins.
    session = table(
        [Scripted(), Scripted()],
        button=0,
        hands={0: "DK CQ", 1: "DJ CT", 2: "HK C9"},
        board="SA HA D7 C4 S2",
    )
    call_to_the_end(session)
    assert session.view()["result"]["text"] == (
        "You won a pot of 6 with a pair of aces, queen kicker. You gained 4."
    )


def test_the_table_keeps_count_of_how_you_are_doing():
    session = table([Scripted()], button=1, hands={0: "SA HA", 1: "C7 D2"}, board="SK HQ D9 C4 S3")
    assert session.view()["standing"] == ""
    call_to_the_end(session)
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
    called = next(v for v in views if v["seats"][1]["cards"])
    assert called["result"] is None and called["board"] == []
    assert called["seats"][1]["cards"] == ["SA", "HA"]
    assert called["seats"][2]["cards"] == ["C7", "D2"]


def test_cards_of_a_folded_bot_stay_hidden_while_the_others_are_all_in():
    session = table([Scripted(FOLD), Scripted(CALL), Scripted(ALL_IN)], button=0)
    run_until(session, "you")
    session.act(FOLD)
    views = [view for view in run_until(session, None) if not view["result"]]
    assert any(view["seats"][2]["cards"] for view in views)
    assert all(view["seats"][1]["cards"] is None for view in views)


def test_what_a_bot_was_thinking_is_sent_only_after_the_hand():
    class Half(Scripted):
        def probabilities(self, obs, mask):
            return np.array([0.25, 0.75, 0, 0, 0])

    session = table([Half(), Half()], button=0)
    session.act(CALL)
    while session.waiting_for:
        assert all("chances" not in entry for entry in session.view()["log"])
        if session.waiting_for == "you":
            session.act(CALL)
        else:
            session.advance()
    log = session.view()["log"]
    assert all(e["chances"] == [0.25, 0.75, 0, 0, 0] for e in log if e["seat"] != 0)


def test_after_the_hand_you_learn_what_the_adviser_would_have_done_with_your_cards():
    class Adviser(Scripted):
        def probabilities(self, obs, mask):
            asked.append((np.flatnonzero(obs[:52]).tolist(), list(obs[52:]), list(mask)))
            return np.array([0.9, 0.1, 0, 0, 0])

    asked = []
    session = table([Scripted(), Scripted()], button=0, hands={0: "SA S3"})
    session.adviser = Adviser()
    session.act(CALL)
    # The ace and the three of spades, 0 chips from you, 2 from the big blind, no pair, 3 chips in the
    # pot, and two opponents, but none of them after you, because you are on the button
    assert asked == [([0, 2], [0, 2, 0, 3, 2, 0], [True, True, False, True, True])]
    assert "chances" not in session.view()["log"][0]
    call_to_the_end(session)
    assert session.view()["log"][0]["chances"] == [0.9, 0.1, 0, 0, 0]


@pytest.mark.parametrize("scripts, expected", [
    ([[FOLD], [CALL], [FOLD], [FOLD], [ALL_IN]], [
        (3, 5, 3),  # seat 3 is first and has seats 4 and 5 and you behind it
        (3, 4, 2),  # seat 4, after a fold
        (3, 3, 1),  # seat 5, after two
        (103, 3, 0),  # you, on the button; seat 5 is all in but still in the hand
        (203, 3, 3),  # seat 1, right after the button
        (203, 2, 2),  # seat 2
    ]),
    ([[CALL, ALL_IN]], [
        (3, 1, 0),  # you, on the button, which has the small blind if there are only two players
        (4, 1, 1),  # the big blind
        (4, 1, 1),  # the big blind again, on the flop
        (102, 1, 0),  # you again
    ]),
])
def test_everyone_is_told_the_pot_and_which_opponents_are_left(scripts, expected):
    class Curious(Scripted):
        def probabilities(self, obs, mask):
            told.append(tuple(obs[55:]))  # the pot, the opponents still in the hand, and those who act later
            return super().probabilities(obs, mask)

    told = []
    session = table([Curious(*actions) for actions in scripts], button=0)
    session.adviser = Curious()
    call_to_the_end(session)
    assert told == expected


def test_the_most_trained_bot_is_the_adviser_but_a_random_player_is_not_asked():
    young, old = Scripted(name="150k"), Scripted(name="3M")
    assert GameSession(bots=[young, old], num_players=6, seed=0).adviser is old
    session = GameSession(num_players=2, seed=0)
    session.new_hand()
    call_to_the_end(session)
    assert all("chances" not in entry for entry in session.view()["log"] if entry["seat"] == 0)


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


@pytest.mark.parametrize(
    "winner, loser, card",
    [
        ("SA HA D9 C7 S5 H3 D2", "SA HA D8 C7 S5 H3 D2", "nine"),
        ("SA HK D9 C7 S5 H3 D2", "SA HQ D9 C7 S5 H3 D2", "king"),
        ("SA HA D9 C9 S5 H4 D2", "SA HA D9 C9 S5 H4 D2", None),  # the same hand
        ("SA HA D9 C9 S5 H4 D2", "SK HK D9 C9 S5 H4 D2", None),  # the names differ already
    ],
)
def test_kicker_is_the_first_card_that_differs(winner, loser, card):
    assert kicker(winner.split(), [loser.split()]) == card


def test_hand_names_agree_with_the_engine_that_picks_the_winner():
    from rlcard.games.limitholdem.utils import Hand

    category = {
        r"\w+ high$": 1, "a pair": 2, "two pair": 3, "three": 4, "a straight to": 5, "a flush": 6,
        "a full house": 7, "four": 8, "a straight flush": 9, "a royal flush": 9,
    }
    deck = [suit + rank for suit in "SHDC" for rank in "23456789TJQKA"]
    rng = np.random.default_rng(1)
    for _ in range(1500):
        cards = [str(c) for c in rng.choice(deck, 7, replace=False)]
        hand = Hand(cards)
        hand.evaluateHand()
        name = name_hand(cards)
        ours = next(number for words, number in category.items() if re.match(words, name))
        assert ours == hand.category, (cards, name)
