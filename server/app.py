"""FastAPI server for playing against the trained NLHE agent in real time.

Run from the project root:
    scripts/with_env.sh uvicorn server.app:app --host 0.0.0.0 --port 8000
then open http://localhost:8000

The browser talks to the server over a WebSocket. The server drives a GameSession:
it streams each AI action with a short pace delay, then waits for the human's action.
Set POKER_MODEL to point at a specific checkpoint, and POKER_PLAYERS for table size.
"""

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from poker_rl.agents import PolicyAgent
from .game_session import GameSession

STATIC_DIR = Path(__file__).parent / "static"
AI_PACE_SECONDS = float(os.environ.get("POKER_AI_PACE", "0.55"))
NUM_PLAYERS = int(os.environ.get("POKER_PLAYERS", "6"))

# Candidate checkpoints, best first. The site still works (AI plays random) if none
# exist yet, so you can open it before training finishes.
_MODEL_CANDIDATES = [
    os.environ.get("POKER_MODEL"),
    "models/nlhe_6max/best_model.zip",
    "models/nlhe_6max_final.zip",
    "models/nlhe_smoke_2p/best_model.zip",
    "models/nlhe_smoke_2p_final.zip",
]


def _load_agent():
    for path in _MODEL_CANDIDATES:
        if path and Path(path).exists():
            print(f"[server] loading policy from {path}")
            return PolicyAgent.load(path, deterministic=False), path
    print("[server] no checkpoint found - AI will play random until you train one")
    return None, None


app = FastAPI(title="Poker RL Table")
AGENT, MODEL_PATH = _load_agent()


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def info():
    return {
        "model": MODEL_PATH,
        "num_players": NUM_PLAYERS,
        "ai": "policy" if AGENT is not None else "random",
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


async def _advance_ai(ws: WebSocket, session: GameSession):
    """Stream AI actions one at a time until the human must act or the hand ends."""
    while not session.is_hand_over() and not session.awaiting_human:
        await asyncio.sleep(AI_PACE_SECONDS)
        view = session.step_ai()
        await ws.send_json(view)


@app.websocket("/ws")
async def ws_play(ws: WebSocket):
    await ws.accept()
    session = GameSession(agent=AGENT, num_players=NUM_PLAYERS, human_seat=0)
    await ws.send_json(session.new_hand())
    await _advance_ai(ws, session)
    try:
        while True:
            msg = await ws.receive_json()
            cmd = msg.get("cmd")
            if cmd == "new_hand":
                await ws.send_json(session.new_hand())
                await _advance_ai(ws, session)
            elif cmd == "reset_bankroll":
                session.bankroll_bb = 0.0
                await ws.send_json(session.view())
            elif "action" in msg:
                await ws.send_json(session.human_action(int(msg["action"])))
                await _advance_ai(ws, session)
    except WebSocketDisconnect:
        return
