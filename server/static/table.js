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
let renderedBoardCount = 0;  // for incremental, animated board dealing
let currentHandNo = null;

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

  // board / pot / stage — deal new community cards incrementally so only the
  // freshly revealed ones animate (not the whole board on every state update).
  stageEl.textContent = state.stage || "";
  potEl.textContent = "Pot: " + state.pot;
  if (state.hand_no !== currentHandNo) {
    currentHandNo = state.hand_no;
    boardEl.innerHTML = "";
    renderedBoardCount = 0;
  }
  for (let i = renderedBoardCount; i < state.board.length; i++) {
    const node = cardNode(state.board[i], false);
    node.classList.add("deal");
    boardEl.appendChild(node);
  }
  renderedBoardCount = state.board.length;

  // result banner — name the winning hand when there's a showdown
  const result = state.result;
  if (state.hand_over && result) {
    const wname = (s) => (s === state.human_seat ? "You" : "Bot " + s);
    const winners = result.winners;
    let handPart = "";
    if (result.hand_names && winners.length && result.hand_names[winners[0]]) {
      handPart = " with " + result.hand_names[winners[0]];
    } else if (state.board.length < 5) {
      handPart = " (uncontested)";
    }
    const youBb = result.payoffs_bb[state.human_seat];
    const verb = winners.length > 1 || winners[0] === state.human_seat ? "win" : "wins";
    resultEl.classList.remove("hidden");
    resultEl.textContent =
      `${winners.map(wname).join(", ")} ${verb}${handPart}  ·  You ${youBb >= 0 ? "+" : ""}${youBb} bb`;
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
    if (p.last_action) {
      const la = document.createElement("div");
      la.className = "last-act";
      la.textContent = p.last_action;
      seat.appendChild(la);
    }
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
