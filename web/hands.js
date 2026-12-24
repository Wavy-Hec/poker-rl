// The best five of seven cards and what people call them, as in server/hand_names.py.

const RANKS = "23456789TJQKA";
const STRAIGHTS = Array.from({ length: 10 }, (_, low) => [..."A23456789TJQKA".slice(low, low + 5)]);
const WORDS = "two three four five six seven eight nine ten jack queen king ace".split(" ");

// The strength of a hand as a list, such as [2, 11, 3, 7] for two pair, kings and fives with a
// nine: first the kind of hand, then its ranks. Of two lists the better one is bigger where they
// first differ.
export function best(cards) {
  return fives(cards).map(strength).reduce((a, b) => (compare(a, b) >= 0 ? a : b));
}

export function compare(a, b) {
  const i = a.findIndex((number, i) => number !== b[i]);
  return i < 0 ? 0 : a[i] - b[i];
}

export function nameHand(cards) {
  const [kind, ...ranks] = best(cards);
  const one = ranks.map((rank) => WORDS[rank]);
  const many = one.map((word) => word + (word === "six" ? "es" : "s"));
  if (kind === 8 && one[0] === "ace") return "a royal flush";
  return [
    `${one[0]} high`,
    `a pair of ${many[0]}`,
    `two pair, ${many[0]} and ${many[1]}`,
    `three ${many[0]}`,
    `a straight to the ${one[0]}`,
    `a flush, ${one[0]} high`,
    `a full house, ${many[0]} over ${many[1]}`,
    `four ${many[0]}`,
    `a straight flush to the ${one[0]}`,
  ][kind];
}

// The card that beat the best of the losers, or nothing if their hands have different names.
export function kicker(winner, losers) {
  const closest = losers.reduce((a, b) => (compare(best(a), best(b)) >= 0 ? a : b));
  if (nameHand(closest) !== nameHand(winner)) return null;
  const theirs = best(closest);
  return WORDS[best(winner).find((rank, i) => rank !== theirs[i])];
}

// The hand that a player's own two cards make, as poker_rl/env/observation.py tells the bots: 0.25 for
// a pair, 0.5 for two pair, up to 2 for a straight flush, but 0 if the board alone makes the same kind.
export function madeHand(hand, board) {
  const kind = bestKind([...hand, ...board]);
  return kind > bestKind(board) ? kind / 4 : 0;
}

// 0 for nothing, 1 for a pair, up to 8 for a straight flush
function bestKind(cards) {
  const ranks = cards.map((card) => card[1]);
  const counts = [...new Set(ranks)].map((rank) => ranks.filter((other) => other === rank).length);
  const [most, second] = [...counts, 0, 0].sort((a, b) => b - a);
  const suited = [..."SHDC"].map((suit) => cards.filter((card) => card[0] === suit).map((card) => card[1]));
  const flush = suited.find((ranks) => ranks.length >= 5) ?? [];
  const kinds = [
    most === 2,
    second === 2,
    most === 3,
    hasStraight(ranks),
    flush.length >= 5,
    most === 3 && second >= 2,
    most === 4,
    hasStraight(flush),
  ];
  return kinds.lastIndexOf(true) + 1;
}

function hasStraight(ranks) {
  return STRAIGHTS.some((straight) => straight.every((rank) => ranks.includes(rank)));
}

// Every way to leave two of seven cards out
function fives(cards) {
  return cards.flatMap((one, i) => cards.slice(i + 1).map((other) =>
    cards.filter((card) => card !== one && card !== other)));
}

function strength(five) {
  const counts = new Map();
  for (const card of five) {
    const rank = RANKS.indexOf(card[1]);
    counts.set(rank, (counts.get(rank) ?? 0) + 1);
  }
  // The most repeated rank first, then the highest: K K 5 5 9 becomes king, five, nine.
  let ranks = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a) || b - a);
  if (ranks.join() === "12,3,2,1,0") ranks = [3, 2, 1, 0, -1]; // in A 2 3 4 5 the ace is low
  const flush = five.every((card) => card[0] === five[0][0]);
  const straight = ranks.length === 5 && ranks[0] - ranks[4] === 4;
  if (straight) return [flush ? 8 : 4, ...ranks];
  if (flush) return [5, ...ranks];
  const shape = ranks.map((rank) => counts.get(rank)).join(""); // "221" is two pair
  return [{ 41: 7, 32: 6, 311: 3, 221: 2, 2111: 1, 11111: 0 }[shape], ...ranks];
}
