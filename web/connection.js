// The website has no server, so this file takes the place of static/connection.js there
// and runs the table in the browser, bots included. The page can't tell the difference.

import { Game } from "./game.js";
import { loadBots } from "./network.js";

const PACE = 550; // milliseconds a bot takes to act, as in server/app.py
let game, tell, timer;

export async function connect(onState, onLost) {
  tell = onState;
  let bots;
  try {
    bots = await loadBots();
  } catch {
    onLost("The bots didn’t load. Trying again.");
    setTimeout(() => connect(onState, onLost), 1500);
    return;
  }
  game = recall(new Game(bots));
  if (!game) {
    game = new Game(bots);
    game.newHand();
  }
  next();
}

// The same messages that server/app.py understands
export function send({ cmd, action, decision }) {
  if (cmd === "new_hand" && game.result) game.newHand();
  if (cmd === "skip") while (!["you", null].includes(game.waitingFor)) game.advance();
  if (cmd === "start_over" && game.result) {
    game.startOver();
    game.newHand();
  }
  if (!cmd && decision === game.decision) game.act(action);
  next();
}

// Tell the page how things stand and move on after a pause, unless it is up to you.
function next() {
  remember();
  tell(game.view());
  clearTimeout(timer);
  const wait = pause();
  if (wait === null) return;
  timer = setTimeout(() => {
    game.advance();
    next();
  }, wait);
}

// Milliseconds until the table moves on by itself, or null if it waits for you
function pause() {
  if (["you", null].includes(game.waitingFor)) return null;
  if (game.cardsUp) return 2 * PACE; // all in and called: time to watch the board
  if (game.folded[0]) return PACE / 3;
  return PACE;
}

// A refresh of the page finds its hand again, unless the browser forbids the page to store
// anything or what was stored can't be used. Then a new game starts.
function remember() {
  try {
    sessionStorage["poker-rl"] = JSON.stringify(game);
  } catch {}
}

function recall(game) {
  try {
    Object.assign(game, JSON.parse(sessionStorage["poker-rl"]));
    game.view();
    return game;
  } catch {
    return null;
  }
}
