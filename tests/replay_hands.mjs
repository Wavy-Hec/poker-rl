// Repeats hands that were played at the Python table and reports where this one differs.
// Used by test_web.py.

import { isDeepStrictEqual } from "node:util";
import { Game } from "../web/game.js";

const { players, button, hands } = JSON.parse(await new Response(process.stdin).text());
const differences = [];
let views = 0, hand, asked;

const bot = {
  name: "whimsical",
  chances(sees, legal) {
    asked = hand.asked.shift();
    if (!isDeepStrictEqual([sees, legal], [asked.sees, asked.legal])) differences.push({ sees, legal, asked });
    return asked.chances;
  },
};

class Replay extends Game {
  pick() {
    return asked.move;
  }
}

const game = new Replay([bot], players);
game.button = (button + players - 1) % players;
for (hand of hands) {
  game.newHand(hand.deck);
  for (const [step, expected] of hand.views.entries()) {
    if (step && game.waitingFor === "you") game.act(hand.moves.shift());
    else if (step) game.advance();
    const view = JSON.parse(JSON.stringify(game.view()));
    if (!isDeepStrictEqual(view, expected)) differences.push({ step, view, expected });
    views += 1;
  }
}
console.log(JSON.stringify({ views, differences: differences.slice(0, 3) }));
