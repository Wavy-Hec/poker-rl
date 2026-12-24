"""The table that runs in the browser (web/) has to play exactly like the one on the server.

Hands are played here with random moves and repeated in JavaScript with the same cards and the
same moves. After every step both have to tell the page the same thing.
"""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sb3_contrib import MaskablePPO

from poker_rl.agents import PolicyAgent
from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from server.game_session import GameSession

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")

spec = importlib.util.spec_from_file_location("export_bots", ROOT / "scripts" / "export_bots.py")
export_bots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_bots)


class Whimsical:
    """Gives every legal move a different random chance and remembers what it saw."""

    name = "whimsical"

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.asked = []

    def probabilities(self, obs, mask):
        chances = self.rng.random(5) ** 3 * np.asarray(mask)
        chances[1] += 0.05  # calling is always legal
        chances /= chances.sum()
        self.asked.append({"sees": np.asarray(obs).tolist(), "legal": list(mask), "chances": chances.tolist()})
        return chances


def node(script, data):
    """Run a script from this folder and return what it prints."""
    done = subprocess.run(
        ["node", str(ROOT / "tests" / script)], input=json.dumps(data), capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def play_a_hand(session, bot, rng):
    """Play one hand and return everything that is needed to repeat it."""
    bot.asked = []
    session.new_hand()
    players, deck = session.game.players, session.game.dealer.deck
    dealt = [player.hand[card].get_index() for card in (0, 1) for player in players]
    views, moves = [session.view()], []
    while session.waiting_for:
        if session.waiting_for == "you":
            moves.append(int(rng.choice([choice["id"] for choice in session.view()["choices"]])))
            session.act(moves[-1])
        else:
            session.advance()
        views.append(session.view())
    # The board has left the deck by now, so it goes back between the hands and the rest.
    board = [card.get_index() for card in session.game.public_cards]
    rest = [card.get_index() for card in reversed(deck)]
    return {
        "deck": dealt + board + rest,
        "moves": moves,
        "bots": [
            {**asked, "move": entry["action"]}
            for asked, entry in zip(bot.asked, [entry for entry in session.log if entry["seat"]])
        ],
        "views": views,
    }


@pytest.mark.parametrize("players", [2, 3, 4, 5, 6])
def test_both_tables_say_the_same_after_every_step(players):
    bot, rng = Whimsical(players), np.random.default_rng(players)
    session = GameSession([bot], num_players=players, seed=players)
    first_button = (session.button + 1) % players
    hands = [play_a_hand(session, bot, rng) for _ in range(120)]
    told = node("replay_hands.mjs", {"players": players, "button": first_button, "hands": hands})
    assert told["differences"] == []
    assert told["views"] == sum(len(hand["views"]) for hand in hands)


def test_the_network_gives_the_same_chances_in_the_browser():
    env = NLHESelfPlayEnv(OpponentPool(seed=0), num_players=6, seed=0)
    model = MaskablePPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs={"net_arch": [16, 8]})
    agent = PolicyAgent(model.policy)
    layers, numbers = export_bots.numbers_of(model.policy)
    assert layers == [54, 16, 8, 5]

    rng = np.random.default_rng(0)
    cases = []
    for _ in range(200):
        obs = np.append((rng.random(52) < 0.1).astype(float), rng.integers(0, 101, 2))
        mask = [True, True, *(rng.random(3) < 0.6).tolist()]
        cases.append({"sees": obs.tolist(), "legal": mask})
    told = node("ask_network.mjs", {"layers": layers, "numbers": numbers.tolist(), "cases": cases})
    ours = [agent.probabilities(np.array(case["sees"]), case["legal"]).tolist() for case in cases]
    assert np.abs(np.array(told) - np.array(ours)).max() < 1e-5


def test_the_bots_on_the_site_are_complete():
    for bot in json.loads((ROOT / "web" / "bots" / "bots.json").read_text()):
        sizes = zip(bot["layers"], bot["layers"][1:])
        numbers = sum(before * after + after for before, after in sizes)
        assert (ROOT / "web" / "bots" / bot["file"]).stat().st_size == 4 * numbers
