// How often each move and each card comes up. Used by test_web.py.

import { Game } from "../web/game.js";

const { chances, times } = JSON.parse(await new Response(process.stdin).text());
const game = new Game([{ name: "nobody" }], 6);
const moves = chances.map(() => 0), cards = {};
for (let i = 0; i < times; i++) {
  moves[game.pick(chances)] += 1 / times;
  game.newHand();
  const [first] = game.cards[0];
  cards[first] = (cards[first] ?? 0) + 1 / times;
}
console.log(JSON.stringify({ moves, cards: Object.values(cards) }));
