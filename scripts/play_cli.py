"""Play in the terminal.

    python scripts/play_cli.py                         # the longest run found in models/
    python scripts/play_cli.py --model a.zip b.zip     # these checkpoints instead
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poker_rl.agents import PolicyAgent  # noqa: E402
from server.game_session import GameSession  # noqa: E402
from server.lineup import find_checkpoints  # noqa: E402

SUITS = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def show(cards):
    return " ".join(card[1].replace("T", "10") + SUITS[card[0]] for card in cards)


def who(seat):
    return f"{seat['name']} ({seat['trained']})" if seat["trained"] else seat["name"]


def ask(choices):
    menu = "   ".join(f"{number} {choice['label']}" for number, choice in enumerate(choices, 1))
    while True:
        answer = input(f"  {menu}\n  > ").strip()
        for number, choice in enumerate(choices, 1):
            if answer == str(number):
                return choice["id"]
        print(f"  Type a number from 1 to {len(choices)}.")


def play_hand(session):
    session.new_hand()
    printed, street = 0, None
    while session.waiting_for:
        state = session.view()
        if state["street"] != street:
            street = state["street"]
            print(f"\n{street.capitalize()}  {show(state['board'])}".rstrip())
        for entry in state["log"][printed:]:
            print(f"  {who(state['seats'][entry['seat']])} {entry['said']}")
        printed = len(state["log"])
        if session.waiting_for == "you":
            print(f"  You have {show(state['seats'][state['you']]['cards'])}. Pot {state['pot']}.")
            session.act(ask(state["choices"]))
        else:
            session.advance()

    print(f"\n  {session.result['text']}\n  {session.standing()}")


def main():
    parser = argparse.ArgumentParser(description="Play against the bots in the terminal")
    parser.add_argument("--model", nargs="+", help="checkpoints to play against")
    parser.add_argument("--players", type=int, default=6, choices=range(2, 7), help="seats, including yours")
    parser.add_argument("--hands", type=int, default=5, help="hands to play before it stops (default 5)")
    args = parser.parse_args()

    paths = args.model or find_checkpoints(ROOT / "models", args.players - 1)
    print("At the table:", ", ".join(map(str, paths)) or "random players, no model found")
    session = GameSession(bots=[PolicyAgent.load(p) for p in paths], num_players=args.players)
    try:
        for _ in range(args.hands):
            play_hand(session)
    except (EOFError, KeyboardInterrupt):  # Ctrl-D and Ctrl-C
        print("\nYou left the table.")


if __name__ == "__main__":
    main()
