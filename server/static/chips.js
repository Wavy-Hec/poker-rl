// Chips, drawn as piles seen slightly from the side. A red chip is 5 and a white one is 1.

// A player's stack has twenty red chips to a column, so a full column is 100. Bets and the pot
// lie in lower heaps.
export const stack = (amount, seat, onesLeft) => pile(amount, 20, 2, seat, onesLeft);
export const bet = (amount, seat) => pile(amount, 8, 2, seat);
export const pot = (amount) => pile(amount, 8, 5, 0);

// `high` is the number of chips in a full column and `abreast` the number of columns in front.
// The others stand behind those, every second row moved by half a chip so that it shows between
// them. `seat` only varies how the chips are turned.
function pile(amount, high, abreast, seat, onesLeft) {
  const { across, thick } = chipSize();
  const lift = Math.round(across * 0.12); // how far a row stands behind the one before it

  // The ones and the short columns come first, so the tall ones cannot hide them.
  const columns = split(amount, high).reverse().map((column, i) => {
    const nth = i % (2 * abreast - 1); // that many columns make two rows
    const behind = nth >= abreast;
    const row = 2 * Math.floor(i / (2 * abreast - 1)) + (behind ? 1 : 0);
    return { ...column, place: behind ? nth - abreast + 0.5 : nth, up: row * lift };
  });
  if (!columns.length) return "";

  const last = Math.max(...columns.map((c) => c.place));
  for (const c of columns) c.x = Math.round((onesLeft ? c.place : last - c.place) * (across + 1));
  const width = Math.max(...columns.map((c) => c.x)) + across;
  const height = Math.max(...columns.map((c) => c.up + (c.count - 1) * thick)) + across;
  const drawn = columns.reverse().map((c) => column(c, height - c.up, across, thick, seat)).join("");
  return `<svg class="chips" width="${width}" height="${height}" aria-hidden="true">${drawn}</svg>`;
}

// 98 is a column of nineteen fives and a column of three ones.
function split(amount, high) {
  const columns = [];
  for (let fives = Math.floor(amount / 5); fives > 0; fives -= high) {
    columns.push({ value: 5, count: Math.min(fives, high) });
  }
  if (amount % 5) columns.push({ value: 1, count: amount % 5 });
  return columns;
}

// In whole pixels, because the seams between chips blur otherwise.
function chipSize() {
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const across = Math.round(rem * parseFloat(getComputedStyle(document.body).getPropertyValue("--chip")));
  return { across, thick: Math.max(2, Math.round(across / 11)) };
}

// One disc drawn again and again, each a chip's thickness higher than the last.
function column({ value, count, x }, floor, across, thick, seat) {
  const box = (y) => `x="${x}" y="${y}" width="${across}" height="${across}"`;
  let svg = "";
  for (let i = 0; i < count; i++) {
    const y = floor - across - thick * i;
    const turn = seat * 20 + i * 17; // every chip lies a little differently from the one below it
    const look = i === count - 1 ? "chip" : "under";
    svg += `<use href="#${look}-${value}" ${box(y)} transform="rotate(${turn} ${x + across / 2} ${y + across / 2})"/>`;
  }
  return `${svg}<use href="#face-${value}" ${box(floor - across - thick * (count - 1))}/>`;
}

const disc = (look, value) => `
  <symbol id="${look}-${value}" class="${look} chip-${value}" viewBox="0 0 44 44">
    <circle class="body" cx="22" cy="22" r="21.5"/><circle class="spots" cx="22" cy="22" r="18.5"/>
  </symbol>`;
const face = (value) => `
  <symbol id="face-${value}" class="chip-${value}" viewBox="0 0 44 44">
    <circle class="inlay" cx="22" cy="22" r="12.5"/><text x="22" y="28">${value}</text>
  </symbol>`;

// Every pile refers to these, so they have to be on the page once.
export const chipDefs = [1, 5].map((value) => disc("chip", value) + disc("under", value) + face(value)).join("");
