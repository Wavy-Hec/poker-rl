// Runs the browser's copy of a network on the given inputs. Used by test_web.py.

import { think } from "../web/network.js";

const { layers, numbers, cases } = JSON.parse(await new Response(process.stdin).text());
console.log(JSON.stringify(cases.map(({ sees, legal }) => think(new Float32Array(numbers), layers, sees, legal))));
