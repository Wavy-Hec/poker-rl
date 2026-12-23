// Chips, drawn as piles seen slightly from the side. A red chip is 5 and a white one is 1.

// A player's stack has twenty red chips to a column, so a full column is 100 and the height of
// the stack is the amount.
export const stack = (amount) => pile(amount, 20, bodyNumber("--abreast"));

// Bets and the pot lie in lower heaps.
export const bet = (amount) => pile(amount, 10, bodyNumber("--abreast"));
export const pot = (amount) => pile(amount, 8, 5);

function pile(amount, high, abreast) {
  // In whole pixels, because the seams between chips blur otherwise.
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const across = Math.round(rem * bodyNumber("--chip"));
  const thick = Math.max(2, Math.round(across / 11));
  const step = across + 1;
  const lift = Math.round(across * 0.28); // how far a row peeks out behind the one before it

  // The short columns stand in front, so the tall ones cannot hide them.
  const columns = split(amount, high).reverse().map((column, i) => {
    const row = Math.floor(i / abreast);
    return { ...column, x: (i % abreast) * step + (row % 2) * step / 2, up: row * lift };
  });
  if (!columns.length) return "";
  // Few columns read better from tall to short.
  if (columns.length <= abreast) columns.forEach((c, i) => (c.x = (columns.length - 1 - i) * step));

  const width = Math.max(...columns.map((c) => c.x)) + across;
  const height = Math.max(...columns.map((c) => c.up + (c.count - 1) * thick)) + across;
  const drawn = columns.reverse().map((c) => column(c, height - c.up, across, thick)).join("");
  return `<svg class="chips" width="${width}" height="${height}" aria-hidden="true">${drawn}</svg>`;
}

const bodyNumber = (name) => parseFloat(getComputedStyle(document.body).getPropertyValue(name));

// 98 is a column of nineteen fives and a column of three ones.
function split(amount, high) {
  const columns = [];
  for (let fives = Math.floor(amount / 5); fives > 0; fives -= high) {
    columns.push({ value: 5, count: Math.min(fives, high) });
  }
  if (amount % 5) columns.push({ value: 1, count: amount % 5 });
  return columns;
}

// One disc drawn again and again, each a chip's thickness higher than the last.
function column({ value, count, x }, floor, across, thick) {
  const box = (y) => `x="${x}" y="${y}" width="${across}" height="${across}"`;
  let svg = "";
  for (let i = 0; i < count; i++) {
    const y = floor - across - thick * i;
    const turn = (i * i * 17 + i * 31 + count * 7) % 45; // nobody lines up the spots
    svg += `<use href="#chip-${value}" ${box(y)} transform="rotate(${turn} ${x + across / 2} ${y + across / 2})"/>`;
  }
  return `${svg}<use href="#face-${value}" ${box(floor - across - thick * (count - 1))}/>`;
}

const chip = (value) => `
  <symbol id="chip-${value}" class="chip-${value}" viewBox="0 0 44 44">
    <circle class="body" cx="22" cy="22" r="21.5"/><circle class="spots" cx="22" cy="22" r="18.5"/>
  </symbol>
  <symbol id="face-${value}" class="chip-${value}" viewBox="0 0 44 44">
    <circle class="inlay" cx="22" cy="22" r="12.5"/><text x="22" y="28">${value}</text>
  </symbol>`;

// Every pile refers to these, so they have to be on the page once.
export const chipDefs = chip(1) + chip(5);
