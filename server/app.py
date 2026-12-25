"""The web server: one table per browser tab, played over a WebSocket.

    uvicorn server.app:app --port 8000

POKER_MODEL     checkpoints to play against, separated by commas (default: see lineup.py)
POKER_PLAYERS   seats at the table, including you, from 2 to 6 (default 6)
POKER_AI_PACE   seconds a bot takes to act (default 0.55)
"""

import asyncio
import json
import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from poker_rl.agents import PolicyAgent
from .game_session import YOU, GameSession
from .lineup import find_checkpoints

STATIC = Path(__file__).parent / "static"
MODELS = Path("models")
PACE = float(os.environ.get("POKER_AI_PACE", "0.55"))
MAX_TABLES = 50

# Some programs for Windows register .js files as plain text, and then browsers refuse to run them.
mimetypes.add_type("text/javascript", ".js")


def seats_wanted():
    seats = int(os.environ.get("POKER_PLAYERS", "6"))
    if not 2 <= seats <= 6:
        raise SystemExit("POKER_PLAYERS has to be between 2 and 6.")
    return seats


def load_bots():
    chosen = [path.strip() for path in os.environ.get("POKER_MODEL", "").split(",") if path.strip()]
    paths = chosen[: PLAYERS - 1] or find_checkpoints(MODELS, PLAYERS - 1)
    bots = [PolicyAgent.load(path) for path in paths]
    print("At the table:", ", ".join(map(str, paths)) or "random players, no model found")
    return bots


app = FastAPI(title="Poker RL")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
PLAYERS = seats_wanted()
BOTS = load_bots()
TABLES = {}  # table id -> GameSession, so that a refresh finds its hand again


@app.middleware("http")
async def no_stale_pages(request, call_next):
    """Let browsers ask for a newer file every time, or an update would be mixed with old files."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.websocket("/ws")
async def play(ws: WebSocket, table: str = ""):
    await ws.accept()
    session = find_table(table)
    try:
        await ws.send_json(session.view())
        while True:
            try:
                message = await asyncio.wait_for(ws.receive_text(), pause(session))
                handle(session, message)
            except asyncio.TimeoutError:  # the pause is over and the table moves on
                session.advance()
            await ws.send_json(session.view())
    except WebSocketDisconnect:
        pass


def find_table(table):
    if table not in TABLES:
        if len(TABLES) >= MAX_TABLES:
            TABLES.pop(next(iter(TABLES)))  # the oldest
        TABLES[table] = GameSession(bots=BOTS, num_players=PLAYERS)
        TABLES[table].new_hand()
    return TABLES[table]


def pause(session):
    """Seconds until the table moves on by itself, or None if it waits for the person."""
    if session.waiting_for in ("you", None):
        return None
    if session.cards_up:
        return 2 * PACE  # all in and called: time to watch the board
    if session.folded(YOU):
        return PACE / 3
    return PACE


def handle(session, text):
    """Apply one message from the page. Whatever makes no sense right now is ignored."""
    try:
        message = json.loads(text)
    except ValueError:
        return
    if not isinstance(message, dict):
        return
    command = message.get("cmd")
    if command == "new_hand" and session.result:
        session.new_hand()
    elif command == "skip":
        while session.waiting_for not in ("you", None):
            session.advance()
    elif command == "start_over" and session.result:
        session.start_over()
        session.new_hand()
    elif message.get("decision") == session.decision:
        session.act(message.get("action"))
