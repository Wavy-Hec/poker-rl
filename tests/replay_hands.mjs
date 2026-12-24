// Repeats hands that were played at the Python table and reports where this one differs.
// Used by test_web.py.

import { isDeepStrictEqual } from "node:util";
import { Game } from "../web/game.js";

const { players, button, hands } = JSON.parse(await new Response(process.stdin).text());
const differences = [];
let views = 0, hand, asked;

const bot = (name) => ({
  name,
  chances(sees, legal) {
    asked = hand.asked.shift();
    const same = isDeepStrictEqual([name, sees, legal], [asked.bot, asked.sees, asked.legal]);
    if (!same) differences.push({ name, sees, legal, asked });
    return asked.chances;
  },
});

class Replay extends Game {
  pick() {
    return asked.move;
  }
}

const game = new Replay([bot("young"), bot("old")], players);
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
