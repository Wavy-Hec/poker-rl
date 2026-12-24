// Tells what the website makes of a list of hands and boards. Used by test_web.py.

import { madeHand } from "../web/hands.js";

const cases = JSON.parse(await new Response(process.stdin).text());
console.log(JSON.stringify(cases.map(([hand, board]) => madeHand(hand, board))));
