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
from poker_rl.agents.network import SmallChips
from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from poker_rl.env.observation import made_hand
from server.game_session import GameSession

from test_agents import some_input
from test_env import some_cards

ROOT = Path(__file__).parent.parent
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")

spec = importlib.util.spec_from_file_location("export_bots", ROOT / "scripts" / "export_bots.py")
export_bots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_bots)


class Whimsical:
    """Gives every legal move a different random chance and notes down what it was asked."""

    def __init__(self, name, seed, notes):
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.notes = notes  # all bots write into the same ones

    def probabilities(self, obs, mask):
        chances = self.rng.random(5) ** 3 * np.asarray(mask)
        chances[1] += 0.05  # calling is always legal
        chances /= chances.sum()
        spot = {"bot": self.name, "sees": np.asarray(obs).tolist(), "legal": np.asarray(mask).tolist()}
        self.notes.append({**spot, "chances": chances.tolist()})
        return chances


def node(script, data):
    """Run a script from this folder and return what it prints."""
    done = subprocess.run(
        ["node", str(ROOT / "tests" / script)], input=json.dumps(data), capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def play_a_hand(session, notes, rng):
    """Play one hand and return everything that is needed to repeat it."""
    notes.clear()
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
        "asked": [{**spot, "move": entry["action"]} for spot, entry in zip(notes, session.log, strict=True)],
        "views": views,
    }


@needs_node
@pytest.mark.parametrize("players", [2, 3, 4, 5, 6])
def test_both_tables_say_the_same_after_every_step(players):
    notes, rng = [], np.random.default_rng(players)
    bots = [Whimsical("young", players, notes), Whimsical("old", players + 1, notes)]
    session = GameSession(bots, num_players=players, seed=players)
    first_button = (session.button + 1) % players
    hands = [play_a_hand(session, notes, rng) for _ in range(120)]
    told = node("replay_hands.mjs", {"players": players, "button": first_button, "hands": hands})
    assert told["differences"] == []
    assert told["views"] == sum(len(hand["views"]) for hand in hands)
    # The hands are varied enough: someone goes all in, and bots are asked with any number of opponents
    # left and any number of them behind.
    seen = np.array([spot["sees"] for hand in hands for spot in hand["asked"]])
    assert seen[:, 53].max() == 100
    assert set(seen[:, 56]) == set(range(1, players))
    assert set(seen[:, 57]) == set(range(players))


@pytest.fixture
def exported(tmp_path, monkeypatch):
    """Two small untrained networks, exported as if both had 3 million steps behind them."""
    monkeypatch.setattr(export_bots, "FOLDER", tmp_path)
    (tmp_path / "old.bin").write_bytes(b"from an earlier export")
    env = NLHESelfPlayEnv(OpponentPool(seed=0), num_players=6, seed=0)
    paths = []
    for seed, network in (1, {"net_arch": [16, 8]}), (2, {"net_arch": [8], "features_extractor_class": SmallChips}):
        model = MaskablePPO("MlpPolicy", env, seed=seed, device="cpu", policy_kwargs=network)
        model.num_timesteps = 3_000_000 + seed
        paths.append(tmp_path / f"{seed}.zip")
        model.save(paths[-1])
    export_bots.export(paths)
    agents = [PolicyAgent.load(path) for path in paths]
    for agent in agents:  # rounded like the exported numbers
        agent.layers = [[part.astype("f2").astype("f4") for part in layer] for layer in agent.layers]
    return tmp_path, agents


def test_both_are_exported_even_if_they_are_the_same_age(exported):
    folder, _ = exported
    bots = json.loads((folder / "bots.json").read_text())
    assert [(bot["name"], bot["layers"]) for bot in bots] == [("3M", [58, 16, 8, 5]), ("3M", [58, 8, 5])]
    assert sorted(bot["file"] for bot in bots) == sorted(path.name for path in folder.glob("*.bin"))


@needs_node
def test_the_networks_give_the_same_chances_in_the_browser(exported):
    folder, agents = exported
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(200):
        obs, mask = some_input(rng)
        cases.append({"sees": obs.tolist(), "legal": mask.tolist()})
    told = node("ask_network.mjs", {"folder": str(folder), "cases": cases})
    ours = [[agent.probabilities(np.array(case["sees"]), case["legal"]) for case in cases] for agent in agents]
    assert np.abs(np.array(told) - np.array(ours)).max() < 1e-5


@needs_node
def test_a_made_hand_counts_the_same_in_the_browser():
    rng = np.random.default_rng(1)
    cards = [some_cards(rng, 2, 7) for _ in range(3000)]
    cases = [(cards[:2], cards[2:]) for cards in cards]
    ours = [made_hand(*case) for case in cases]
    assert node("made_hands.mjs", cases) == ours
    assert set(ours) == {kind / 4 for kind in range(9)}


@needs_node
@pytest.mark.parametrize("inputs", [54, 55])
def test_an_older_bot_does_not_read_the_numbers_that_were_added_later(exported, inputs):
    folder, (bot, _) = exported
    weights, biases = bot.layers[0]
    bot.layers[0] = weights[:, :inputs], biases
    layers, numbers = export_bots.numbers_of(bot)
    numbers.tofile(folder / "old.bin")
    (folder / "bots.json").write_text(json.dumps([{"name": "old", "file": "old.bin", "layers": layers}]))
    two_aces = [*np.eye(52)[[0, 13]].sum(axis=0), 2, 100, 0.25, 103, 1, 1]
    others = two_aces[:inputs] + [0.5] * (58 - inputs)
    cases = [{"sees": sees, "legal": [True] * 5} for sees in (two_aces, others)]
    [(chances, same)] = node("ask_network.mjs", {"folder": str(folder), "cases": cases})
    assert chances == same == pytest.approx(bot.probabilities(two_aces, [True] * 5), abs=1e-5)


@needs_node
def test_moves_and_cards_are_drawn_fairly():
    chances = [0.05, 0.4, 0, 0.35, 0.2]
    told = node("draw.mjs", {"chances": chances, "times": 50_000})
    assert told["moves"][2] == 0
    assert np.abs(np.array(told["moves"]) - chances).max() < 0.01
    # How often each of the 52 cards is the first one you get: 1 in 52, give or take a fifth
    assert len(told["cards"]) == 52
    assert max(abs(share * 52 - 1) for share in told["cards"]) < 0.2


@pytest.mark.skipif(not shutil.which("cp"), reason="the command is written for Linux, which Vercel uses")
def test_vercel_puts_the_website_together(tmp_path):
    for folder in "server", "web":
        shutil.copytree(ROOT / folder, tmp_path / folder)
    settings = json.loads((ROOT / "vercel.json").read_text())
    subprocess.run(settings["buildCommand"], shell=True, cwd=tmp_path, check=True)
    site = tmp_path / settings["outputDirectory"]
    assert (site / "index.html").read_text() == (ROOT / "server" / "static" / "index.html").read_text()
    for file in "connection.js", "game.js", "bots/bots.json":
        assert (site / "static" / file).read_text() == (ROOT / "web" / file).read_text()


def test_the_bots_on_the_site_are_complete():
    bots = json.loads((ROOT / "web" / "bots" / "bots.json").read_text())
    assert 1 <= len(bots) <= 5
    for bot in bots:
        sizes = zip(bot["layers"], bot["layers"][1:])
        numbers = sum(before * after + after for before, after in sizes)
        assert (ROOT / "web" / "bots" / bot["file"]).stat().st_size == 2 * numbers


@pytest.mark.parametrize("count", [0, 6])
def test_nothing_is_written_if_the_bots_do_not_fit_the_table(tmp_path, monkeypatch, count):
    monkeypatch.setattr(export_bots, "FOLDER", tmp_path)
    with pytest.raises(SystemExit, match="one to five"):
        export_bots.export(["bot.zip"] * count)
    assert not list(tmp_path.iterdir())


def test_the_old_bots_stay_if_a_new_one_cannot_be_read(tmp_path, monkeypatch):
    monkeypatch.setattr(export_bots, "FOLDER", tmp_path)
    (tmp_path / "bot-1.bin").write_bytes(b"old")
    with pytest.raises(FileNotFoundError):
        export_bots.export([tmp_path / "typo.zip"])
    assert (tmp_path / "bot-1.bin").read_bytes() == b"old"
