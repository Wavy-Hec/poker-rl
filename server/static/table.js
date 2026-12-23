// Draws the table from the state the server sends and answers with what you decide.

import { connect, send } from "./connection.js";
import { card, cardBack, cardDefs, smallCard } from "./cards.js";
import * as chips from "./chips.js";
import { besideSeat, layLine, slide } from "./line.js";
import { comeFrom, sendTo, turnOver } from "./motion.js";

// The five moves, in the order of the server's action numbers. Your buttons and the bars that
// show what a bot was thinking use the same five looks.
const MOVES = [
  { look: "fold", name: "fold", key: "f" },
  { look: "call", name: "check or call", key: "c" },
  { look: "half", name: "half pot", key: "h" },
  { look: "pot", name: "pot", key: "p" },
  { look: "all-in", name: "all in", key: "a" },
];

// The places around the table, clockwise from yours, that are used when fewer than six play.
const PLACES = { 2: [0, 3], 3: [0, 2, 4], 4: [0, 1, 3, 5], 5: [0, 1, 2, 4, 5], 6: [0, 1, 2, 3, 4, 5] };

const $ = (selector) => document.querySelector(selector);
const seatOf = (i) => $(`#seat-${i}`);
const clothOf = (i) => $(`#front-${i}`); // the cloth in front of a seat, inside the line
const percent = (share) => `${Math.round(share * 100)}%`;

let state;
let newsRead = 0;

// Rewrite an element only if its content changed, so that nothing flickers or loses focus.
const shown = new WeakMap();
function show(el, html) {
  if (shown.get(el) === html) return false;
  shown.set(el, html);
  el.innerHTML = html;
  return true;
}

function update(next) {
  const before = state;
  const sameHand = before?.hand === next.hand && before.seats.length === next.seats.length;
  state = next;
  const newTable = before?.seats.length !== next.seats.length;
  if (newTable) setPlaces(next.seats.length);
  if (sameHand) moveChipsAway(before);
  next.seats.forEach((seat, i) => drawSeat(seat, i, sameHand ? before.seats[i] : null));
  drawMiddle(sameHand);
  drawMoves();
  if (newTable) layLine(); // it runs between the two rows of seats, so they have to be there
  placeButtons(!newTable);
  if (before && !sameHand) dealHands();
  tellNews(sameHand);
}

function setPlaces(count) {
  document.querySelectorAll(".seat, .front").forEach((el) => el.remove());
  for (let i = 0; i < count; i++) {
    const place = `place-${PLACES[count][i]}`;
    $("#moves").insertAdjacentHTML("beforebegin", `
      <section id="seat-${i}" class="seat ${place}">
        <div class="stack"></div><h2 class="name"></h2><p class="said"></p><b class="amount"></b><div class="hand"></div>
      </section>`);
    $("#middle").insertAdjacentHTML("beforeend", `<div id="front-${i}" class="front ${place}"></div>`);
  }
}

// ---- Seats

function drawSeat(seat, i, before) {
  const el = seatOf(i);
  const you = i === state.you;
  const part = (name) => el.querySelector(`.${name}`);
  el.classList.toggle("folded", seat.folded);
  el.classList.toggle("won", Boolean(state.result?.winners.includes(i)));
  show(part("name"), you ? "You" : `${seat.name} <small>steps</small>`);
  show(part("said"), seat.said || "");
  show(part("amount"), String(seat.stack));
  show(part("stack"), chips.stack(seat.stack));
  const turned = show(part("hand"), handOf(seat, you));
  if (before && !before.cards && seat.cards && turned) turnOver([...part("hand").children]);

  show(clothOf(i), state.result ? thoughtsOf(i) : betOf(seat));
  if (before && seat.bet > before.bet) comeFrom(part("stack"), clothOf(i).querySelector(".chips"));
}

function handOf(seat, you) {
  if (seat.cards) return seat.cards.map(you ? card : smallCard).join("");
  return seat.folded ? "" : cardBack + cardBack;
}

const betOf = (seat) => (seat.bet ? `${chips.bet(seat.bet)}<b>${seat.bet}</b>` : "");

// One bar for every decision a bot made: how likely the network was to pick each move.
function thoughtsOf(i) {
  const rows = state.log.flatMap((entry, n) => (entry.seat === i && entry.odds ? [thought(entry, n)] : []));
  return rows.length ? `<ol class="thoughts" style="--rows: ${rows.length}">${rows.join("")}</ol>` : "";
}

function thought({ odds, action, said }, n) {
  const all = MOVES.map((move, m) => `${move.name} ${percent(odds[m])}`).join(", ");
  return `<li tabindex="0" data-entry="${n}" aria-label="${said}. ${all}">
    <span class="did">${said.replace(", all in", "")}</span>${bar(odds, action)}<b>${percent(odds[action])}</b></li>`;
}

function bar(odds, chosen) {
  const parts = MOVES.map(({ look }, m) =>
    odds[m] && `<i class="${look} ${m === chosen ? "chosen" : ""}" style="flex-grow: ${odds[m]}"></i>`);
  return `<span class="bar">${parts.filter(Boolean).join("")}</span>`;
}

// ---- The middle

function drawMiddle(sameHand) {
  const { board, pot, collected, result, standing, seats, you } = state;
  const dealt = $("#board").querySelectorAll(".card").length;
  const places = Array.from({ length: 5 }, (_, i) => (board[i] ? card(board[i]) : `<span class="empty"></span>`));
  if (show($("#board"), places.join("")) && sameHand) {
    turnOver([...$("#board").querySelectorAll(".card")].slice(dealt));
  }
  show($("#pot"), result ? theKey() : `<b>Pot ${pot}</b><span class="heap">${chips.pot(collected)}</span>`);
  show($("#message"), result?.text ?? "");
  $("#middle").classList.toggle("over", Boolean(result));
  show($("#count"), standing && standing + (result ? ` <button class="plain" data-cmd="start_over">Start over</button>` : ""));
  const untrained = seats.some((seat, i) => i !== you && seat.name === "random");
  $("#names").textContent = untrained
    ? "No trained model was found, so the bots play at random."
    : "A bot’s name is how many steps it trained for.";
}

// Bets go into the pot when the next street is dealt, and all of it to the winner at the end.
function moveChipsAway(before) {
  const won = state.result && !before.result;
  if (!won && state.collected === before.collected) return;
  const goals = won ? state.result.winners.map((i) => seatOf(i).querySelector(".stack")) : [$("#pot .heap")];
  const moving = [...document.querySelectorAll(won ? ".front .chips, #pot .chips" : ".front .chips")];
  goals.forEach((goal) => moving.forEach((el) => sendTo(goal, el)));
}

function dealHands() {
  state.seats.forEach((_, i) => comeFrom($("#dealer"), seatOf(i).querySelector(".hand"), 260 + 40 * i));
}

function placeButtons(animated) {
  const middle = $("#middle").getBoundingClientRect();
  const size = $("#dealer").offsetWidth;
  const beside = (i, side) => {
    const seat = seatOf(i).getBoundingClientRect();
    return besideSeat(seat, seat.top < middle.top, size, side);
  };
  slide($("#dealer"), beside(state.button, -1), animated);

  const { result } = state;
  const marked = result ? result.winners : state.seats.flatMap((seat, i) => (seat.turn ? [i] : []));
  $("#action").hidden = marked.length > 1 || (!marked.length && !$("#action").at);
  $("#action b").textContent = result ? "WINS" : "ACTION";
  if (marked.length === 1) slide($("#action"), beside(marked[0], 1), animated);
}

// ---- What you can do

function drawMoves() {
  const { choices, result, seats, you } = state;
  if (result) {
    const next = `<button class="piece call" data-cmd="new_hand" aria-keyshortcuts="n"><span><u>N</u>ext hand</span></button>`;
    return show($("#moves"), next + theKey());
  }
  if (!choices.length && seats[you].folded) {
    return show($("#moves"), `<button class="piece call" data-cmd="skip">Skip to the end</button>`);
  }
  return show($("#moves"), choices.map(moveButton).join(""));
}

function moveButton({ id, label, verb, amount }) {
  const { look, name, key } = MOVES[id];
  const sized = look === "half" || look === "pot"; // both start with Raise, so the size has the key
  const cost = amount === null ? "" : `<b>${amount}${sized ? ` <small>${underlined(name)}</small>` : ""}</b>`;
  return `<button class="piece ${look}" data-move="${id}" aria-label="${label}" aria-keyshortcuts="${key}">
    <span>${sized ? verb : underlined(verb)}</span>${cost}</button>`;
}

// The underlined letter is the key to press.
const underlined = (text) => `<u>${text[0]}</u>${text.slice(1)}`;

// The key to the bars, drawn as a bar itself. It is on the page twice, beside your button and
// under the bars on a phone. The stylesheet shows one of the two.
const KEY = "Each bot’s odds. The big part is the move it made.";

function theKey() {
  const parts = MOVES.map(({ look, name }) =>
    `<li><i class="${look}"></i>${name.replace("check or ", "<span>check or </span>")} <b></b></li>`);
  return `<div class="key"><p>${KEY}</p><ul>${parts.join("")}</ul></div>`;
}

// Pointing at a bar puts its numbers into the key.
function explain(row) {
  const entry = row && state.log[row.dataset.entry];
  const when = entry?.street === "preflop" ? "Before the flop" : `On the ${entry?.street}`;
  const text = entry ? `${when} ${state.seats[entry.seat].name} ${entry.said}. It was this likely to` : KEY;
  document.querySelectorAll(".key p").forEach((el) => (el.textContent = text));
  document.querySelectorAll(".key b").forEach((el, n) => {
    el.textContent = entry ? percent(entry.odds[n % MOVES.length]) : "";
  });
}

function choose(id) {
  if (state?.choices.some((choice) => choice.id === id)) send({ action: id, decision: state.decision });
}

$("#cloth").addEventListener("click", (event) => {
  const { move, cmd } = event.target.closest("button")?.dataset ?? {};
  if (move) choose(Number(move));
  if (cmd) send({ cmd });
});

addEventListener("keydown", (event) => {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key.toLowerCase();
  const onButton = event.target.closest("button"); // there, Enter and space already press it
  if (state?.result && (key === "n" || (!onButton && (key === "enter" || key === " ")))) {
    event.preventDefault();
    send({ cmd: "new_hand" });
  }
  choose(MOVES.findIndex((move) => move.key === key));
});

for (const type of ["pointerover", "focusin", "click"]) {
  $("#middle").addEventListener(type, (event) => explain(event.target.closest("[data-entry]")));
}
$("#middle").addEventListener("pointerleave", () => explain(null));

// ---- For screen readers: what happened since the last message

function tellNews(sameHand) {
  if (!sameHand) newsRead = 0;
  const told = state.log.slice(newsRead).map((entry) => `${state.seats[entry.seat].name} ${entry.said}.`);
  newsRead = state.log.length;
  if (state.result) told.push(state.result.text);
  if (state.choices.length) told.push(state.to_call ? `Your turn, ${state.to_call} to call.` : "Your turn.");
  $("#news").textContent = told.join(" ");
}

function redraw() {
  if (!state) return;
  state.seats.forEach((seat, i) => drawSeat(seat, i, null));
  drawMiddle(false);
  layLine();
  placeButtons(false);
}

function lost() {
  show($("#message"), "Lost the connection to the table. Trying to get back to it.");
  show($("#moves"), "");
}

async function start() {
  document.body.insertAdjacentHTML("afterbegin", `<svg id="drawn-once" aria-hidden="true"><defs>${chips.chipDefs}${cardDefs}</defs></svg>`);
  await document.fonts.load("600 16px Besley");
  addEventListener("resize", redraw);
  connect(update, lost);
}

start();
