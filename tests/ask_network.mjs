// Loads exported bots like the website does and tells what they would do. Used by test_web.py.

import { readFile } from "node:fs/promises";
import { basename } from "node:path";
import { loadBots } from "../web/network.js";

const { folder, cases } = JSON.parse(await new Response(process.stdin).text());
globalThis.fetch = async (url) => new Response(await readFile(`${folder}/${basename(url.pathname)}`));
const bots = await loadBots();
console.log(JSON.stringify(bots.map(({ chances }) => cases.map(({ sees, legal }) => chances(sees, legal)))));
