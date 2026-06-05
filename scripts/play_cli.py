"""Play a few hands against a checkpoint in the terminal (quick sanity of an agent).

    scripts/with_env.sh python scripts/play_cli.py --model models/nlhe_6max_final.zip
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poker_rl.agents import PolicyAgent
from poker_rl.constants import ACTION_LABELS
from server.game_session import GameSession, card_to_dict  # noqa: E402


def fmt_cards(cards):
    return " ".join(f"{c['rank']}{c['symbol']}" for c in cards)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="checkpoint .zip (default: random AI)")
    p.add_argument("--players", type=int, default=6)
    p.add_argument("--hands", type=int, default=5)
    args = p.parse_args()

    agent = PolicyAgent.load(args.model) if args.model else None
    session = GameSession(agent=agent, num_players=args.players, human_seat=0)

    for _ in range(args.hands):
        session.new_hand()
        while not session.is_hand_over():
            while not session.awaiting_human and not session.is_hand_over():
                session.step_ai()
            if session.is_hand_over():
                break
            v = session.view()
            print(f"\n--- Hand {v['hand_no']} | {v['stage']} | Pot {v['pot']} ---")
            print(f"Board: {fmt_cards(v['board']) or '(none)'}")
            print(f"Your cards: {fmt_cards(v['human_cards'])}")
            print("Stacks:", {pl['seat']: pl['stack'] for pl in v['players']})
            legal = v["legal_actions"]
            menu = "  ".join(f"[{a['id']}] {a['label']}" for a in legal)
            choice = input(f"Action  {menu}\n> ").strip()
            try:
                action = int(choice)
            except ValueError:
                action = legal[0]["id"]
            session.human_action(action)
        r = session.view()["result"]
        print(f"\n=== Hand over. Payoffs (bb): {r['payoffs_bb']} | Bankroll: {session.bankroll_bb:.1f} bb ===")

    print("\nDone.")


if __name__ == "__main__":
    main()
