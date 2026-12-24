// Playing cards, drawn as SVG in a box of 100 by 140. A card code is suit then rank: "SA", "HT".

const SUITS = {
  S: { name: "spades", path: "M50 1C53 14 62 24 75 36C88 48 96 56 96 69C96 80 88 88 77 88C67 88 59 83 54 75C55 85 59 93 68 98L32 98C41 93 45 85 46 75C41 83 33 88 23 88C12 88 4 80 4 69C4 56 12 48 25 36C38 24 47 14 50 1Z" },
  H: { name: "hearts", path: "M50 98C47 86 38 76 26 64C13 51 4 42 4 28C4 14 14 5 27 5C38 5 46 11 50 23C54 11 62 5 73 5C86 5 96 14 96 28C96 42 87 51 74 64C62 76 53 86 50 98Z" },
  D: { name: "diamonds", path: "M50 0C58 18 70 34 88 50C70 66 58 82 50 100C42 82 30 66 12 50C30 34 42 18 50 0Z" },
  C: { name: "clubs", path: "M50 2A23 23 0 0 1 66 42A23 23 0 1 1 54 69C55 83 59 93 68 98L32 98C41 93 45 83 46 69A23 23 0 1 1 34 42A23 23 0 0 1 50 2Z" },
};
const RANKS = { T: "10", J: "jack", Q: "queen", K: "king", A: "ace" };

// Where the pips go: columns 0, 1, 2 from the left, rows from 0 (top) to 1 (bottom).
const PIPS = {
  2: [[1, 0], [1, 1]],
  3: [[1, 0], [1, 1 / 2], [1, 1]],
  4: [[0, 0], [2, 0], [0, 1], [2, 1]],
  5: [[0, 0], [2, 0], [1, 1 / 2], [0, 1], [2, 1]],
  6: [[0, 0], [2, 0], [0, 1 / 2], [2, 1 / 2], [0, 1], [2, 1]],
  7: [[0, 0], [2, 0], [1, 1 / 4], [0, 1 / 2], [2, 1 / 2], [0, 1], [2, 1]],
  8: [[0, 0], [2, 0], [1, 1 / 4], [0, 1 / 2], [2, 1 / 2], [1, 3 / 4], [0, 1], [2, 1]],
  9: [[0, 0], [2, 0], [0, 1 / 3], [2, 1 / 3], [1, 1 / 2], [0, 2 / 3], [2, 2 / 3], [0, 1], [2, 1]],
  T: [[0, 0], [2, 0], [1, 1 / 6], [0, 1 / 3], [2, 1 / 3], [0, 2 / 3], [2, 2 / 3], [1, 5 / 6], [0, 1], [2, 1]],
};

// The upper half of each court card. The lower half is the same drawing turned round, and
// the belt covers the seam.
const COURTS = {
  K: `<path class="wash" d="M34 70V58C39 52 47 48 54 47H74C81 48 89 52 94 58V70Z"/>
    <path class="line thin" d="M39 66V56M44 66V53M84 66V53M89 66V56"/><path class="line" d="M34 58C39 52 47 48 54 47M74 47C81 48 89 52 94 58"/>
    <path class="ink" d="M48 28C41 31 40 41 44 48C48 48 51 45 51 41V28ZM80 28C87 31 88 41 84 48C80 48 77 45 77 41V28Z"/>
    <path class="paper" d="M50 27H78V42C78 51 71 57 64 59C57 57 50 51 50 42Z"/><path class="wash" d="M64 27H78V42C78 51 71 57 64 59Z"/>
    <path class="ink" d="M50 42.5C55 45.5 60 44.5 64 42.5C68 44.5 73 45.5 78 42.5C79 55 72 63 64 67C56 63 49 55 50 42.5Z"/><path class="gapline" d="M57 50.5C58 55 60 58 62 60M71 50.5C70 55 68 58 66 60M64 51V61"/>
    <path class="line" d="M54 34H60M68 34H74"/><path class="line thin" d="M64 33V40.5H61.5"/>
    <path class="wash" d="M47 26C42 20 43 13 50 13C55 13 59 15 64 20C69 15 73 13 78 13C85 13 86 20 81 26Z"/><path class="line thin" d="M47 25C42 20 43 13 50 13C55 13 59 15 64 20C69 15 73 13 78 13C85 13 86 20 81 25M54.5 23C53.5 19 54 17 56 16M73.5 23C74.5 19 74 17 72 16M64 20V23"/>
    <path class="ink" d="M46 24H82V29H46Z"/><path class="ink" d="M62.8 17V13.4H59.6V11H62.8V8H65.2V11H68.4V13.4H65.2V17Z"/>`,
  Q: `<path class="wash" d="M34 70V62C39 56 48 54 55 53L64 62L73 53C80 54 89 56 94 62V70Z"/>
    <path class="line thin" d="M49 56L62 69M79 56L66 69"/><path class="line" d="M34 62C39 56 48 54 55 53L64 62L73 53C80 54 89 56 94 62"/>
    <path class="ink" d="M64 20C49 20 44 30 45 40C46 48 42 52 40 57C48 58 54 54 55 48H73C74 54 80 58 88 57C86 52 82 48 83 40C84 30 79 20 64 20Z"/><path class="gapline" d="M49 33C48 42 48 48 45.5 53M79 33C80 42 80 48 82.5 53"/>
    <path class="paper" d="M53 30C57 29 61 27 64 24C67 27 71 29 75 30V39C75 48 69 53 64 55C59 53 53 48 53 39Z"/><path class="wash" d="M64 24C67 27 71 29 75 30V39C75 48 69 53 64 55Z"/>
    <path class="line" d="M56 36H61M67 36H72"/><path class="line thin" d="M64 35V43H62M61.5 48.5H66.5"/>
    <path class="wash" d="M48 23L45 12L53 16.5L56 9L64 16L72 9L75 16.5L83 12L80 23Z"/><path class="line thin" d="M48 23L45 12L53 16.5L56 9L64 16L72 9L75 16.5L83 12L80 23"/><path class="ink" d="M47 21H81V26H47Z"/>
    <circle class="ink" cx="45" cy="11.5" r="2.2"/><circle class="ink" cx="56" cy="9" r="2.2"/><circle class="ink" cx="72" cy="9" r="2.2"/><circle class="ink" cx="83" cy="11.5" r="2.2"/>`,
  J: `<path class="wash" d="M34 70V62C40 55 48 52 55 52H73C80 52 88 55 94 62V70Z"/>
    <path class="line thin" d="M41 66V57.5M87 66V57.5"/><path class="line" d="M34 62C40 55 48 52 55 52M73 52C80 52 88 55 94 62"/>
    <path class="paper" d="M50 51H78L82 60L73 59L64 66L55 59L46 60Z"/><path class="line thin" d="M50 52L46 60L55 59L64 66L73 59L82 60L78 52"/>
    <path class="ink" d="M52 24C44 27 43 37 45 44C43 47 45 52 50 51C55 50 54 45 52 43ZM76 24C84 27 85 37 83 44C85 47 83 52 78 51C73 50 74 45 76 43Z"/>
    <path class="paper" d="M52 26H76V39C76 48 70 54 64 56C58 54 52 48 52 39Z"/><path class="wash" d="M64 26H76V39C76 48 70 54 64 56Z"/><path class="line thin" d="M54 47.5C56.5 52 60 54.7 64 56C68 54.7 71.5 52 74 47.5"/>
    <path class="line" d="M55 34H60.5M67.5 34H73"/><path class="line thin" d="M64 33V42H61.5M61 48H67"/>
    <path class="ink" d="M44 27C44 17 54 14 64 14C74 14 84 17 84 27Z"/><path class="gapline" d="M46.5 23H81.5"/>
    <path class="paper" d="M73 20C78 11 87 7 93 10C92 18 85 23 76 23Z"/><path class="wash" d="M73 20C78 11 87 7 93 10L76 23Z"/><path class="line thin" d="M73 20C78 11 87 7 93 10C92 18 85 23 76 23M75 22C80 17 86 13 92 11"/>`,
};
const BELTS = {
  K: `<path class="paper" d="M42 70l4-3.2l4 3.2l-4 3.2zM60 70l4-3.2l4 3.2l-4 3.2zM78 70l4-3.2l4 3.2l-4 3.2z"/>`,
  Q: [42, 51, 60, 68, 77, 86].map((x) => `<circle class="paper" cx="${x}" cy="70" r="2"/>`).join(""),
  J: `<path class="paper" d="M34 68.6H94V71.4H34Z"/>`,
};

export const cardName = ([suit, rank]) => `${RANKS[rank] || rank} of ${SUITS[suit].name}`;

// A card with pips or a figure, for the board and your own hand.
export const card = (code) => draw(code, corners(code) + middle(code));

// Only rank and suit, as large as they fit, for the small cards in front of the bots.
export function smallCard(code) {
  const [suit, rank] = code;
  const wide = rank === "T" ? `x="6" textLength="66" lengthAdjust="spacingAndGlyphs"` : `x="8"`;
  return draw(code, `<text class="ink" ${wide} y="62" font-size="72">${rank === "T" ? 10 : rank}</text>${pip(suit, 66, 103, 54)}`);
}

export const cardBack = `<svg class="card face-down" viewBox="0 0 100 140" role="img" aria-label="face-down card">
  <rect class="paper" width="100" height="140" rx="7"/><rect fill="url(#lattice)" x="9" y="10" width="82" height="120"/></svg>`;

// The pattern on every card back. The backs refer to it, so it has to be on the page once.
export const cardDefs = `<pattern id="lattice" width="13.67" height="17.14" patternUnits="userSpaceOnUse" x="9" y="10">
  <rect class="back" width="14" height="18"/><path class="paper" d="M6.8 2.6L11.4 8.6L6.8 14.6L2.2 8.6Z"/></pattern>`;

function draw(code, face) {
  const red = "HD".includes(code[0]) ? "red" : "";
  return `<svg class="card ${red}" viewBox="0 0 100 140" role="img" aria-label="${cardName(code)}">
    <rect class="paper" width="100" height="140" rx="7"/>${face}</svg>`;
}

function pip(suit, x, y, size, upsideDown) {
  const turn = upsideDown ? "rotate(180)" : "";
  return `<path class="ink" d="${SUITS[suit].path}" transform="translate(${x} ${y}) ${turn} scale(${size / 100}) translate(-50 -50)"/>`;
}

// Rank and suit in two corners, the second time upside down.
function corners([suit, rank]) {
  // Wide ranks are drawn narrower, and the 10 bolder as well because that thins its strokes.
  const squeeze = "TKQA".includes(rank) ? `textLength="19" lengthAdjust="spacingAndGlyphs"` : "";
  const weight = rank === "T" ? `style="font-weight: 900"` : "";
  const one = `<text class="ink" x="12.5" y="26" font-size="27" text-anchor="middle" ${squeeze} ${weight}>${rank === "T" ? 10 : rank}</text>`
    + pip(suit, 12.5, 39, 15);
  return `${one}<g transform="rotate(180 50 70)">${one}</g>`;
}

function middle([suit, rank]) {
  if (rank === "A") return ace(suit);
  if (COURTS[rank]) return court(rank);
  return PIPS[rank].map(([column, row]) => pip(suit, 35 + 15 * column, 24 + 92 * row, 17.5, row > 0.5)).join("");
}

// The figures are drawn around x = 64 and a little too wide, so they are moved and narrowed.
function court(rank) {
  const half = COURTS[rank];
  return `<g transform="translate(50 0) scale(.82 1) translate(-64 0)">${half}<g transform="rotate(180 64 70)">${half}</g>
    <path class="ink" d="M34 65.5H94V74.5H34Z"/>${BELTS[rank]}<rect class="line" x="33.5" y="5.5" width="61" height="129" rx="2"/></g>`;
}

function ace(suit) {
  // The maker's name goes on the ace of spades.
  const maker = `<text class="paper" x="32" y="75" font-size="9" textLength="36" lengthAdjust="spacingAndGlyphs">Poker RL</text>`;
  return suit === "S" ? pip(suit, 50, 70, 62) + maker : pip(suit, 50, 70, 50);
}
