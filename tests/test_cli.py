"""The terminal game, played by typing numbers."""

import importlib.util
from pathlib import Path

import pytest

from server.game_session import GameSession

path = Path(__file__).parent.parent / "scripts" / "play_cli.py"
spec = importlib.util.spec_from_file_location("play_cli", path)
play_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play_cli)


def test_a_hand_can_be_played_by_typing_numbers(monkeypatch, capsys):
    asked = []

    def answer(prompt):
        asked.append(prompt)
        return "2" if len(asked) % 2 == 0 else "²"  # a digit, but not a number

    monkeypatch.setattr("builtins.input", answer)
    session = GameSession(seed=4)
    play_cli.play_hand(session)

    printed = capsys.readouterr().out
    assert session.result
    assert "Type a number from 1 to" in printed
    assert session.result["text"] in printed
    assert session.standing() in printed


@pytest.mark.parametrize("key", [EOFError, KeyboardInterrupt])  # Ctrl-D and Ctrl-C
def test_you_can_leave_in_the_middle_of_a_hand(monkeypatch, capsys, key):
    def leave(prompt):
        raise key

    monkeypatch.setattr("builtins.input", leave)
    monkeypatch.setattr(play_cli, "find_checkpoints", lambda models, seats: [])
    monkeypatch.setattr("sys.argv", ["play_cli.py"])
    play_cli.main()
    assert capsys.readouterr().out.endswith("You left the table.\n")
