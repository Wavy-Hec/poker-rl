"""The terminal game, played by typing numbers."""

import importlib.util
from pathlib import Path

from server.game_session import GameSession

path = Path(__file__).parent.parent / "scripts" / "play_cli.py"
spec = importlib.util.spec_from_file_location("play_cli", path)
play_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play_cli)


def test_a_hand_can_be_played_by_typing_numbers(monkeypatch, capsys):
    asked = []

    def answer(prompt):
        asked.append(prompt)
        return "2" if len(asked) % 2 == 0 else "nonsense"

    monkeypatch.setattr("builtins.input", answer)
    session = GameSession(seed=4)
    play_cli.play_hand(session)

    printed = capsys.readouterr().out
    assert session.result
    assert "Type a number from 1 to" in printed
    assert session.result["text"] in printed
    assert session.standing() in printed
