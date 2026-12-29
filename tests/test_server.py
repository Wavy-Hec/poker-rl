"""Play over the WebSocket, in-process, so no server has to run."""

import importlib
import mimetypes
import os

os.environ["POKER_AI_PACE"] = "0"  # read when the app is imported

import pytest
from fastapi.testclient import TestClient

import server.app
from poker_rl.agents import RandomAgent

FOLD, CALL = 0, 1


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server.app, "BOTS", [])  # random players, whatever is in models/
    return TestClient(server.app.app)


def until_my_turn(ws):
    """The next state in which something is up to me, or the hand is over."""
    while True:
        state = ws.receive_json()
        if state["choices"] or state["result"]:
            return state


def until_asked(ws):
    """The next question, in another hand if everyone folds before it is my turn."""
    state = until_my_turn(ws)
    while state["result"]:
        ws.send_json({"cmd": "new_hand"})
        state = until_my_turn(ws)
    return state


def choose(ws, state, action=None):
    action = state["choices"][0]["id"] if action is None else action
    ws.send_json({"action": action, "decision": state["decision"]})


def test_the_browser_checks_for_a_newer_page_every_time(client):
    for path in ("/", "/static/table.js"):
        assert client.get(path).headers["cache-control"] == "no-cache"


def test_the_scripts_are_sent_as_javascript_whatever_the_computer_calls_them():
    mimetypes.add_type("text/plain", ".js")  # what some programs tell Windows
    page = TestClient(importlib.reload(server.app).app)
    assert page.get("/static/table.js").headers["content-type"].startswith("text/javascript")


def test_hands_play_to_the_end(client):
    with client.websocket_connect("/ws?table=a") as ws:
        for hand in range(1, 6):
            state = until_my_turn(ws)
            while not state["result"]:
                choose(ws, state, state["choices"][-1]["id"])
                state = until_my_turn(ws)
            assert state["hand"] == hand
            assert sum(state["result"]["net"]) == 0
            ws.send_json({"cmd": "new_hand"})


@pytest.mark.parametrize(
    "message",
    ["not json", "[]", "3", "{}", '{"action": "x"}', '{"action": 99}', '{"cmd": "nonsense"}'],
)
def test_a_bad_message_does_not_end_the_game(client, message):
    with client.websocket_connect("/ws?table=bad") as ws:
        state = until_my_turn(ws)
        ws.send_text(message)
        assert ws.receive_json() == state


def test_a_late_click_does_not_answer_the_next_question(client):
    with client.websocket_connect("/ws?table=double") as ws:
        first = until_asked(ws)
        choose(ws, first, CALL)
        state = until_asked(ws)
        choose(ws, first, CALL)
        assert ws.receive_json() == state


def test_skip_runs_the_rest_of_the_hand_at_once(client, monkeypatch):
    with client.websocket_connect("/ws?table=skip") as ws:
        state = until_asked(ws)
        while state["choices"][0]["id"] != FOLD:  # nobody may fold a big blind that wasn't raised
            choose(ws, state)
            state = until_asked(ws)
        monkeypatch.setattr(server.app, "PACE", 60)  # without skip this test would hang
        choose(ws, state, FOLD)
        assert not ws.receive_json()["result"]
        ws.send_json({"cmd": "skip"})
        assert ws.receive_json()["result"]


def test_next_hand_is_refused_while_a_hand_is_running(client):
    with client.websocket_connect("/ws?table=early") as ws:
        state = until_asked(ws)
        ws.send_json({"cmd": "new_hand"})
        assert ws.receive_json() == state


def test_refreshing_the_page_keeps_the_hand_and_the_bankroll(client):
    with client.websocket_connect("/ws?table=refresh") as ws:
        state = until_my_turn(ws)
        while not state["result"]:
            choose(ws, state)
            state = until_my_turn(ws)
        ws.send_json({"cmd": "new_hand"})
        before = until_my_turn(ws)
    with client.websocket_connect("/ws?table=refresh") as ws:
        after = ws.receive_json()
    assert after == before
    assert after["hand"] == 2


def test_a_stray_comma_in_the_list_of_models_does_no_harm(monkeypatch):
    loaded = []
    monkeypatch.setenv("POKER_MODEL", "a.zip, b.zip,")
    monkeypatch.setattr(server.app.PolicyAgent, "load", lambda path: loaded.append(path) or RandomAgent())
    server.app.load_bots()
    assert loaded == ["a.zip", "b.zip"]


def test_two_tabs_get_two_tables(client):
    with client.websocket_connect("/ws?table=one") as one:
        with client.websocket_connect("/ws?table=two") as two:
            assert until_my_turn(one)["seats"][0]["cards"] != until_my_turn(two)["seats"][0]["cards"]


def test_starting_over_clears_the_count(client):
    with client.websocket_connect("/ws?table=money") as ws:
        state = until_my_turn(ws)
        while not state["result"] or "even" in state["standing"]:
            if state["result"]:
                ws.send_json({"cmd": "new_hand"})
            else:
                choose(ws, state, state["choices"][-1]["id"])
            state = until_my_turn(ws)
        ws.send_json({"cmd": "start_over"})
        state = until_my_turn(ws)
        assert (state["hand"], state["standing"]) == (1, "")


@pytest.mark.parametrize("seats", ["1", "7"])
def test_a_table_the_cloth_has_no_room_for_is_refused(monkeypatch, seats):
    monkeypatch.setenv("POKER_PLAYERS", seats)
    with pytest.raises(SystemExit, match="between 2 and 6"):
        server.app.seats_wanted()
