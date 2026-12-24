// Draws the table from the state the server sends and answers with what you decide.

import { connect, send } from "./connection.js";
import { card, cardBack, cardDefs, cardName, smallCard } from "./cards.js";
import * as chips from "./chips.js";
import { layLine, phone, slide } from "./line.js";
import { comeFrom, sendTo, turnOver } from "./motion.js";

// The five moves, in the order of the server's action numbers. Your buttons, the bars in the
// history and the key to those bars all use the same five looks.
const MOVES = [
  { look: "fold", name: "fold" },
  { look: "call", name: "check/call" },
  { look: "small", name: "small" },
  { look: "big", name: "big" },
  { look: "all-in", name: "all in" },
];
const STREETS = { preflop: "before the flop", flop: "on the flop", turn: "on the turn", river: "on the river" };

// The places around the table, clockwise from yours, that are used when fewer than six play.
const PLACES = { 2: [0, 3], 3: [0, 2, 4], 4: [0, 1, 3, 5], 5: [0, 1, 2, 4, 5], 6: [0, 1, 2, 3, 4, 5] };

const $ = (selector) => document.querySelector(selector);
const seatOf = (i) => $(`#seat-${i}`);
const betSpot = (i) => $(`#bet-${i}`);
const bestBot = () => state.seats.at(-1).trained; // they sit in the order of their training
const percent = (share) => `${Math.round(share * 100)}%`;
const listed = (items) => (items.length > 1 ? `${items.slice(0, -1).join(", ")} and ${items.at(-1)}` : items[0]);

let state;
let offline = ""; // why there is no table right now
let lines = []; // the history of the finished hand
let actionAt = null; // the seat the TO ACT button is at
let movesChanged = 0; // when your options were last redrawn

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
  const newTable = before?.seats.length !== next.seats.length;
  // "Start over" counts from 1 again, so a new hand can have the same number as the one before.
  const sameHand = !newTable && before.hand === next.hand && !(before.result && !next.result);
  state = next;
  offline = "";
  if (newTable) setPlaces(next.seats.length);
  if (sameHand) moveChipsAway(before);
  else if (before) backToTheTable(); // you may still be at the history
  next.seats.forEach((seat, i) => drawSeat(seat, i, sameHand ? before.seats[i] : null));
  drawMiddle(sameHand);
  drawMoves();
  if (newTable) layLine();
  placeButtons(!newTable);
  if (before && !sameHand) dealHands();
  announce(sameHand ? before : null);
}

function setPlaces(count) {
  document.querySelectorAll(".seat, .bet").forEach((el) => el.remove());
  for (let i = 0; i < count; i++) {
    const place = `place-${PLACES[count][i]}`;
    $("#history").insertAdjacentHTML("beforebegin", `
      <section id="seat-${i}" class="seat ${place}">
        <div class="stack"></div><h2 class="name"></h2><p class="trained"></p>
        <p class="said"></p><b class="amount"></b><div class="hand"></div>
      </section>`);
    $("#middle").insertAdjacentHTML("beforeend", `<div id="bet-${i}" class="bet ${place}"></div>`);
  }
}

// ---- Seats

function drawSeat(seat, i, before) {
  const el = seatOf(i);
  const you = i === state.you;
  const onTheRight = PLACES[state.seats.length][i] >= 4;
  const part = (name) => el.querySelector(`.${name}`);
  el.classList.toggle("folded", seat.folded);
  el.classList.toggle("won", Boolean(state.result?.winners.includes(i)));
  show(part("name"), seat.name);
  show(part("trained"), you ? "" : seat.trained === "random" ? "random" : `${seat.trained} steps`);
  show(part("said"), seat.said || "");
  show(part("amount"), String(seat.stack));
  show(part("stack"), chips.stack(seat.stack, i, !onTheRight));
  const turned = show(part("hand"), handOf(seat, you));
  if (before && !before.cards && seat.cards && turned) turnOver([...part("hand").children]);

  show(betSpot(i), seat.bet ? `${chips.bet(seat.bet, i)}<b>${seat.bet}</b>` : "");
  if (before && seat.bet > before.bet) comeFrom(part("stack"), betSpot(i).querySelector(".chips"));
}

function handOf(seat, you) {
  if (seat.cards) return seat.cards.map(you ? card : smallCard).join("");
  return seat.folded ? "" : cardBack + cardBack;
}

// ---- The middle

function drawMiddle(sameHand) {
  const { board, pot, collected, result, standing } = state;
  const dealt = $("#board").querySelectorAll(".card").length;
  const places = Array.from({ length: 5 }, (_, i) => (board[i] ? card(board[i]) : `<span class="empty"></span>`));
  if (show($("#board"), places.join("")) && sameHand) {
    turnOver([...$("#board").querySelectorAll(".card")].slice(dealt));
  }
  show($("#pot"), result ? "" : `<span class="heap">${chips.pot(collected)}</span><b>Pot ${pot}</b>`);
  show($("#message"), offline || (result?.text ?? ""));
  $("#cloth").classList.toggle("over", Boolean(result));
  drawHistory();

  show($("#count"), standing && standing + (result ? ` <button class="plain" data-cmd="start_over">Start over</button>` : ""));
  show($("#hint"), hint());
}

function hint() {
  const untrained = bestBot() === "random";
  if (state.result) {
    const yours = untrained ? "" : `Next to your moves is what the ${bestBot()} bot would do with your cards. `;
    return `The bars show how likely each move was for the bot, the arrow what it did. ${yours}Pick a line for all the numbers.`;
  }
  return untrained ? "No trained model was found, so the bots play at random."
    : "The bots taught themselves. A step is one decision.";
}

// Bets go into the pot when the next street is dealt, and all of it to the winner at the end.
function moveChipsAway(before) {
  const won = state.result && !before.result;
  if (!won && state.collected === before.collected) return;
  const goals = won ? state.result.winners.map((i) => seatOf(i).querySelector(".stack")) : [$("#pot .heap")];
  const moving = [...document.querySelectorAll(won ? "#middle .chips" : ".bet .chips")];
  goals.forEach((goal) => moving.forEach((el) => sendTo(goal, el)));
}

function dealHands() {
  state.seats.forEach((_, i) => comeFrom($("#dealer"), seatOf(i).querySelector(".hand"), 260 + 40 * i));
}

// ---- The history of the finished hand: every move, and how often a bot makes each move there

function drawHistory() {
  lines = state.result ? linesOf(state.log) : [];
  const key = MOVES.map(({ look, name }) => `<span><i class="${look}"></i>${name}</span>`);
  const changed = show($("#history"), lines.length
    ? `<p class="key">${key.join("")}</p><ol>${lines.map(row).join("")}</ol><button class="plain more"></button>` : "");
  // On a phone the list is below the table, under the hint.
  show($("#story"), lines.length ? `<p></p><a href="#hint">See every move</a>` : "");
  if (!changed) return; // so a line that is open stays open
  if (lines.length) tellStory(null);
  fitHistory();
}

// Up to three bots share a line if they do the same one after the other with the same chances.
function linesOf(log) {
  const lines = [];
  for (const { seat, said, street, action, to_call, chances } of log) {
    const last = lines.at(-1), yours = seat === state.you;
    const same = last && !yours && !last.yours && `${last.chances.map(percent)}` === `${chances.map(percent)}`;
    if (same && last.said === said && last.street === street && last.seats.length < 3) last.seats.push(seat);
    else lines.push({ seats: [seat], yours, said, street, action, to_call, chances });
  }
  return lines;
}

function row(line, n) {
  const { seats, yours, said, street, action, chances } = line;
  const choice = yours ? null : action; // next to your move is the best bot's bar, so your move isn't marked in it
  const bar = chances?.map((share, m) => (share >= 0.01 || m === choice)
    && `<i class="${MOVES[m].look} ${m === choice ? "made" : ""}" style="flex-grow: ${share}"></i>`);
  const did = `${who(seats)} ${said.replace(", all in", "")}`; // short lines leave more room for the bars
  return `<li data-line="${n}" class="${yours ? "yours" : ""}">
    <span>${street === lines[n - 1]?.street ? "" : street}</span><span>${did}</span>
    ${chances ? `<span class="bar" aria-hidden="true">${bar.filter(Boolean).join("")}</span><b>${yours ? `${bestBot()} bot` : percent(chances[action])}</b>
      <p>${habits(line)}</p>` : ""}</li>`;
}

// "Seat 2", or "Seats 2, 3 and 4"
function who(seats) {
  const names = seats.map((i) => state.seats[i].name);
  return names.length > 1 ? `Seats ${listed(names.map((name) => name.replace("Seat ", "")))}` : names[0];
}

// "In that spot it folds 6% of the time, calls 52% and raises big 42%.", or about a move of yours,
// "With your cards the 3M bot folds ..."
function habits({ seats, yours, street, to_call, chances }) {
  const bets = to_call || street === "preflop" ? "raises" : "bets";
  const verbs = ["folds", to_call ? "calls" : "checks", `${bets} small`, `${bets} big`, "goes all in"];
  const often = verbs.map((verb, m) => `${verb} ${percent(chances[m])}`).filter((habit) => !habit.endsWith(" 0%"));
  often[0] += " of the time";
  if (!to_call && chances[0] > 0.5) often[0] += " even though checking is free"; // no mistake of the page
  const bot = yours ? `With your cards the ${bestBot()} bot` : `In that spot ${seats.length > 1 ? "each" : "it"}`;
  return `${bot} ${listed(often)}.`;
}

// "Seat 5 folded before the flop. In that spot it folds ..."
const explain = (line) => `${who(line.seats)} ${line.said} ${STREETS[line.street]}. ${habits(line)}`;

// The sentence under the board is about the bots' least likely move, or about the line you pick. On a
// phone the board is out of sight by then, so the sentence also opens in the line itself.
function tellStory(pointedAt) {
  const chanceOf = ({ chances, action }) => chances[action];
  const [least] = lines.filter((line) => !line.yours).sort((a, b) => chanceOf(a) - chanceOf(b));
  const surprise = least && chanceOf(least) < 0.9 ? `Least likely move: ${explain(least)}` : "";
  $("#story p").textContent = pointedAt ? explain(pointedAt) : surprise;
  document.querySelectorAll("#history li").forEach((el, n) => {
    el.classList.toggle("marked", lines[n] === (pointedAt ?? least));
    el.classList.toggle("told", lines[n] === pointedAt);
  });
}

// Where the list has no room for every line it ends on a whole one and says how many are left.
function fitHistory() {
  const list = $("#history ol"), more = $("#history .more");
  if (!list) return;
  const { height } = list.firstElementChild.getBoundingClientRect();
  const room = Math.floor(($("#history").clientHeight - list.offsetTop) / height);
  const tooLong = !phone.matches && lines.length > room;
  list.style.height = tooLong ? `${room * height}px` : "";
  const left = Math.round((list.scrollHeight - list.clientHeight - list.scrollTop) / height);
  more.hidden = !tooLong;
  more.textContent = left ? `${left} more` : "Back to the start";
}

$("#history").addEventListener("scroll", fitHistory, true);
$("#history").addEventListener("click", (event) => {
  if (!event.target.closest(".more")) return;
  const list = $("#history ol");
  const atTheEnd = list.scrollTop + list.clientHeight >= list.scrollHeight;
  list.scrollTop = atTheEnd ? 0 : list.scrollHeight;
});

// With a mouse it is enough to point at a line. On a phone it takes a tap, because a line that
// opens moves the ones below it.
for (const type of ["pointerover", "pointerleave", "click"]) {
  $("#history").addEventListener(type, (event) => {
    if (phone.matches && type !== "click") return;
    const line = lines[event.target.closest("[data-line]")?.dataset.line];
    if (lines.length) tellStory(line?.chances ? line : null);
  });
}

// ---- The DEALER and TO ACT buttons

// Both belong in front of a player's name.
const inFrontOf = (i) => {
  const name = seatOf(i).querySelector(".name").getBoundingClientRect();
  return { x: name.left + name.width / 2, farSide: name.top < $("#middle").getBoundingClientRect().top };
};

function placeButtons(animated) {
  const { result, seats, button } = state;
  const marked = result ? result.winners : seats.flatMap((seat, i) => (seat.turn ? [i] : []));
  if (marked.length === 1) actionAt = marked[0];
  show($("#action"), result ? "WON" : "TO<br>ACT");
  $("#dealer").hidden = false; // before it is measured

  const aside = actionAt === button && marked.length < 2 ? $("#dealer").offsetWidth / 2 : 0;
  const dealer = inFrontOf(button);
  slide($("#dealer"), dealer.x - aside, dealer.farSide, animated);
  const nobody = actionAt === null || marked.length > 1; // before the first move, or in a split
  $("#action").hidden = nobody;
  if (nobody) return;
  const action = inFrontOf(actionAt);
  slide($("#action"), action.x + aside, action.farSide, animated);
}

// ---- What you can do. The first letter on a button is also its key.

function drawMoves() {
  if (!show($("#moves"), moves())) return;
  movesChanged = performance.now();
  scrollToYourCards();
}

// In a short window your cards may be out of sight when you have to decide.
function scrollToYourCards() {
  if (state?.choices.length) seatOf(state.you).scrollIntoView({ block: "nearest" });
}

// To the highest place on the page where you see your cards. If the whole table fits, that is the top.
function backToTheTable() {
  seatOf(state.you).scrollIntoView({ block: "end", behavior: "instant" });
}

function moves() {
  const { choices, result, seats, you } = state;
  if (offline) return "";
  if (result) return plaque("call", "data-cmd=new_hand", "Next hand");
  if (!choices.length && seats[you].folded) return plaque("call", "data-cmd=skip", "Skip to the end");
  return choices.map(({ id, verb, amount, label }) =>
    plaque(MOVES[id].look, `data-move=${id} aria-label="${label}"`, verb, amount)).join("");
}

// A phone leaves out the words "small" and "big", and "to" is printed small.
function plaque(look, attributes, verb, amount = "") {
  const words = verb.replace(/^(Small|Big) /, `<span class="size">$&</span>`);
  return `<button class="plaque ${look}" ${attributes} aria-keyshortcuts="${verb[0].toLowerCase()}">
    <span class="verb">${words}</span>${amount && `<b>${amount.replace("to", "<small>to</small>")}</b>`}</button>`;
}

$("#cloth").addEventListener("click", (event) => {
  const { move, cmd } = event.target.closest("button")?.dataset ?? {};
  // The second click of a double click would answer a question that nobody has read yet.
  if (performance.now() - movesChanged < 350) return;
  if (move) send({ action: Number(move), decision: state.decision });
  if (cmd) send({ cmd });
});

addEventListener("keydown", (event) => {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  $(`#moves [aria-keyshortcuts="${CSS.escape(event.key.toLowerCase())}"]`)?.click();
});

// ---- For screen readers: what happened since the state before

function announce(before) {
  const seen = before?.log.length ?? 0, dealt = state.board.slice(before?.board.length ?? 0);
  const news = state.log.slice(seen).map((entry) => `${state.seats[entry.seat].name} ${entry.said}.`);
  if (dealt.length) news.push(`On the board: ${dealt.map(cardName).join(", ")}.`);
  if (state.result) news.push(state.result.text);
  if (state.choices.length) news.push(state.to_call ? `Your turn, ${state.to_call} to call.` : "Your turn.");
  $("#news").textContent = news.join(" ");
}

// ---- Start

function redraw() {
  if (!state) return;
  state.seats.forEach((seat, i) => drawSeat(seat, i, null));
  drawMiddle(false);
  drawMoves();
  fitHistory();
  layLine();
  placeButtons(false);
}

function lost(why) {
  offline = why;
  redraw();
  show($("#message"), why); // also when there is no table to redraw yet
  $("#news").textContent = why;
}

document.body.insertAdjacentHTML("afterbegin", `<svg id="drawn-once" aria-hidden="true"><defs>${chips.chipDefs}${cardDefs}</defs></svg>`);
addEventListener("resize", redraw);
matchMedia("(orientation: portrait)").addEventListener("change", () => { // you turned the phone
  if (state && !state.result) backToTheTable();
});
document.fonts.load("600 16px Besley").then(redraw, () => {}); // names are wider or narrower in it
connect(update, lost);
