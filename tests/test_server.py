"""End-to-end WebSocket test: connect, play a few hands to completion, and check
the state messages are well-formed. Uses Starlette's in-process TestClient so no
real server or `websockets` package is required. Run:

    python -m pytest tests/ -q
    (or POKER_AI_PACE=0 python tests/test_server.py without pytest)
"""

import os

os.environ.setdefault("POKER_AI_PACE", "0")  # no pacing delay during the test

from fastapi.testclient import TestClient

from server.app import app


def _recv_until_decision(ws):
    """Read streamed states until it's the human's turn or the hand is over."""
    while True:
        s = ws.receive_json()
        assert s["type"] == "state"
        assert len(s["players"]) == s["num_players"]
        assert len(s["human_cards"]) == 2
        if s["awaiting_human"] or s["hand_over"]:
            return s


def test_websocket_plays_full_hands():
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        hands_played = 0
        s = _recv_until_decision(ws)
        for _ in range(2000):
            if s["hand_over"]:
                hands_played += 1
                assert s["result"] is not None
                assert "payoffs_bb" in s["result"]
                if hands_played >= 5:
                    break
                ws.send_json({"cmd": "new_hand"})
                s = _recv_until_decision(ws)
            elif s["awaiting_human"]:
                assert len(s["legal_actions"]) >= 1
                action = s["legal_actions"][0]["id"]  # just pick the first legal action
                ws.send_json({"action": action})
                s = _recv_until_decision(ws)
        assert hands_played >= 5, f"only completed {hands_played} hands"
        print(f"OK: played {hands_played} full hands over WebSocket; states well-formed.")


if __name__ == "__main__":
    test_websocket_plays_full_hands()
