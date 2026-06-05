"use strict";

const tableEl = document.getElementById("table");
const boardEl = document.getElementById("board");
const potEl = document.getElementById("pot");
const stageEl = document.getElementById("stage");
const resultEl = document.getElementById("result-banner");
const handNoEl = document.getElementById("hand-no");
const bankrollEl = document.getElementById("bankroll");
const aiBadgeEl = document.getElementById("ai-badge");
const statusEl = document.getElementById("status-line");
const buttonsEl = document.getElementById("buttons");
const nextHandBtn = document.getElementById("next-hand");
const resetBankrollBtn = document.getElementById("reset-bankroll");

let ws = null;
let numPlayers = 6;

// ---- layout: seats around an ellipse, human (seat 0) at the bottom ----
function seatPositions(n) {
  const cx = 50, cy = 50, rx = 47, ry = 46; // percentages
  const pos = [];
  for (let i = 0; i < n; i++) {
    const theta = Math.PI / 2 + (i * 2 * Math.PI) / n; // start bottom, go clockwise
    pos.push({ left: cx + rx * Math.cos(theta), top: cy + ry * Math.sin(theta) });
  }
  return pos;
}

// ---- card rendering ----
function cardNode(card, small) {
  const d = document.createElement("div");
  d.className = "card" + (card.red ? " red" : "") + (small ? " small" : "");
  d.innerHTML = `<span class="rank">${card.rank}</span><span class="suit">${card.symbol}</span>`;
  return d;
}
function backNode(small) {
  const d = document.createElement("div");
  d.className = "card back" + (small ? " small" : "");
  return d;
}

function clearSeats() {
  tableEl.querySelectorAll(".seat").forEach((s) => s.remove());
}

function render(state) {
  numPlayers = state.num_players;
  handNoEl.textContent = state.hand_no;
  bankrollEl.textContent = state.bankroll_bb.toFixed(1);

  // board / pot / stage
  stageEl.textContent = state.stage || "";
  potEl.textContent = "Pot: " + state.pot;
  boardEl.innerHTML = "";
  state.board.forEach((c) => boardEl.appendChild(cardNode(c, false)));

  // result banner
  const result = state.result;
  if (state.hand_over && result) {
    const winners = result.winners.map((s) => (s === state.human_seat ? "You" : "Bot " + s));
    const youBb = result.payoffs_bb[state.human_seat];
    resultEl.classList.remove("hidden");
    resultEl.textContent = `Winner: ${winners.join(", ")} · You ${youBb >= 0 ? "+" : ""}${youBb} bb`;
  } else {
    resultEl.classList.add("hidden");
  }

  // seats
  clearSeats();
  const pos = seatPositions(numPlayers);
  state.players.forEach((p) => {
    const seat = document.createElement("div");
    seat.className = "seat" + (p.is_human ? " human" : "") +
      (p.is_current ? " current" : "") + (p.folded ? " folded" : "");
    seat.style.left = pos[p.seat].left + "%";
    seat.style.top = pos[p.seat].top + "%";

    // hole cards
    const cards = document.createElement("div");
    cards.className = "holecards";
    const revealed = result && result.revealed ? result.revealed[p.seat] : null;
    if (p.is_human) {
      state.human_cards.forEach((c) => cards.appendChild(cardNode(c, true)));
    } else if (revealed) {
      revealed.forEach((c) => cards.appendChild(cardNode(c, true)));
    } else if (!p.folded) {
      cards.appendChild(backNode(true));
      cards.appendChild(backNode(true));
    }

    const name = p.is_human ? "You" : "Bot " + p.seat;
    const dealer = p.is_button ? '<span class="badge-d">D</span>' : "";
    const winTag = result && result.winners.includes(p.seat)
      ? '<div class="winner-tag">▲ won</div>' : "";
    const betCls = p.bet > 0 ? "bet" : "bet empty";

    const plate = document.createElement("div");
    plate.className = "nameplate";
    plate.innerHTML =
      `<div class="pname">${name}${dealer}</div>` +
      `<div class="stack">${p.stack} chips</div>` +
      `<div class="${betCls}">bet ${p.bet}</div>` + winTag;

    seat.appendChild(cards);
    seat.appendChild(plate);
    tableEl.appendChild(seat);
  });

  // action area
  buttonsEl.innerHTML = "";
  if (state.awaiting_human) {
    statusEl.textContent = "Your turn to act.";
    nextHandBtn.classList.add("hidden");
    state.legal_actions.forEach((a) => {
      const b = document.createElement("button");
      b.className = "act" + (a.id === 0 ? " fold" : "");
      b.textContent = a.label;
      b.onclick = () => {
        disableButtons();
        send({ action: a.id });
      };
      buttonsEl.appendChild(b);
    });
  } else if (state.hand_over) {
    statusEl.textContent = "Hand complete.";
    nextHandBtn.classList.remove("hidden");
  } else {
    const who = state.current === null ? "" : "Bot " + state.current;
    statusEl.textContent = who ? `${who} is thinking…` : "…";
    nextHandBtn.classList.add("hidden");
  }
}

function disableButtons() {
  buttonsEl.querySelectorAll("button").forEach((b) => (b.disabled = true));
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => (statusEl.textContent = "Connected. Dealing…");
  ws.onmessage = (ev) => {
    const state = JSON.parse(ev.data);
    if (state.type === "state") render(state);
  };
  ws.onclose = () => {
    statusEl.textContent = "Disconnected. Reconnecting…";
    setTimeout(connect, 1500);
  };
}

nextHandBtn.onclick = () => {
  nextHandBtn.classList.add("hidden");
  send({ cmd: "new_hand" });
};
resetBankrollBtn.onclick = () => send({ cmd: "reset_bankroll" });

fetch("/api/info")
  .then((r) => r.json())
  .then((info) => {
    aiBadgeEl.textContent = "AI: " + (info.ai === "policy" ? "trained PPO" : "random (untrained)");
  })
  .catch(() => {});

connect();
