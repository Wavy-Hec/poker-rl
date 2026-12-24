// On GitHub Pages there is no server, so this file takes the place of static/connection.js there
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
  if (["you", null].includes(game.waitingFor)) return;
  let pause = PACE;
  if (game.folded[0]) pause = PACE / 3;
  if (game.cardsUp) pause = 2 * PACE; // time to watch the board
  timer = setTimeout(() => {
    game.advance();
    next();
  }, pause);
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
