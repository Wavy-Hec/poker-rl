// The table: you in seat 0 and bots in the others. This is server/game_session.py in JavaScript,
// with the rules that RLCard plays by there, so that the page also works without a server.
// tests/test_web.py plays the same hands in both and compares everything they tell the page.

import { best, compare, kicker, madeHand, nameHand } from "./hands.js";

// The moves, under their names from poker_rl/constants.py. A call of nothing is a check.
const [FOLD, CHECK_CALL, RAISE_HALF_POT, RAISE_POT, ALL_IN] = [0, 1, 2, 3, 4];
const STREETS = { 0: "preflop", 3: "flop", 4: "turn", 5: "river" };
const YOU = 0;
const STACK = 100;
const sum = (numbers) => numbers.reduce((a, b) => a + b, 0);

export class Game {
  #bots; // not among the fields that a refresh of the page has to keep

  // Bots sit in the order given, and the last one takes every seat that is left. Your own seat
  // gets none, because there is no bots[-1].
  constructor(bots, players = 6) {
    this.#bots = Array.from({ length: players }, (_, seat) => bots[Math.min(seat, bots.length) - 1]);
    this.players = players;
    this.button = Math.floor(Math.random() * players);
    this.decision = 0; // counts what you were asked, so that a late click cannot answer twice
    this.startOver();
  }

  startOver() {
    this.hand = 0;
    this.bankroll = 0; // chips won or lost since then
  }

  newHand(deck = shuffled()) {
    const each = (value) => Array(this.players).fill(value);
    this.hand += 1;
    this.decision += 1;
    this.result = null;
    this.button = (this.button + 1) % this.players;
    this.cards = Array.from({ length: this.players }, (_, seat) => [deck[seat], deck[seat + this.players]]);
    this.toCome = deck.slice(2 * this.players, 2 * this.players + 5); // the board, before it is dealt
    this.board = [];
    this.cardsUp = false;
    this.folded = each(false);
    this.paid = each(0); // chips put in during the whole hand
    this.paidBefore = each(0); // the part of them from earlier streets
    this.said = each(null); // the last thing everyone did on this street
    this.log = [];

    // With two players the button has the small blind.
    const [small, big] = this.players === 2 ? [this.button, 1 - this.button] : this.after(this.button);
    [this.paid[small], this.paid[big]] = [1, 2];
    [this.said[small], this.said[big]] = ["small blind", "big blind"];
    this.toSpeak = this.after(big); // who still has a say on this street, in turn
  }

  // ---- What happens next

  // "deal", "bot", "you", "settle", or null once the hand is over
  get waitingFor() {
    if (this.result) return null;
    if (this.stillIn().length === 1) return "settle";
    if (this.toSpeak.length) return this.toSpeak[0] === YOU ? "you" : "bot";
    return this.board.length < 5 ? "deal" : "settle";
  }

  // Do the next thing that does not need you.
  advance() {
    const step = this.waitingFor;
    if (step === "deal") this.deal();
    if (step === "bot") this.botActs();
    if (step === "settle") this.settle();
  }

  // Your decision. Out of turn or illegal, it is ignored.
  act(action) {
    if (this.waitingFor !== "you" || !this.legal(YOU)[action]) return;
    this.decision += 1;
    this.play(YOU, action, this.chances(this.#bots.at(-1), YOU)); // what the best bot would do with your cards
  }

  deal() {
    this.board.push(...this.toCome.splice(0, this.board.length ? 1 : 3));
    this.paidBefore = [...this.paid];
    this.said = this.said.map((words, seat) => (this.folded[seat] ? words : null));
    this.toSpeak = this.after(this.button).filter((seat) => this.canAct(seat));
  }

  botActs() {
    const seat = this.toSpeak[0];
    const chances = this.chances(this.#bots[seat], seat);
    this.play(seat, this.pick(chances), chances);
  }

  // How likely this bot is to make each of the five moves in this seat
  chances(bot, seat) {
    return bot.chances(this.sees(seat), this.legal(seat));
  }

  // One move, drawn at random with these chances.
  pick(chances) {
    let ticket = Math.random();
    const move = chances.findIndex((chance) => (ticket -= chance) < 0);
    return move < 0 ? CHECK_CALL : move; // rounding can leave a last crumb of the ticket
  }

  play(seat, action, chances) {
    const someoneBet = Math.max(...this.bets()) > 0, toCall = this.toCall(seat);
    const pot = sum(this.paid), stack = this.stack(seat);
    const chips = [0, toCall, Math.floor(pot / 2), pot, stack][action];
    this.paid[seat] += chips;
    this.folded[seat] = action === FOLD;
    this.toSpeak.shift();
    if (action > CHECK_CALL) { // after a raise everyone else has a say again
      this.toSpeak = this.after(seat).filter((other) => other !== seat && this.canAct(other));
    }

    this.said[seat] = this.describe(seat, action, chips, someoneBet);
    const entry = { street: this.street(), seat, said: this.said[seat], action, to_call: toCall };
    entry.chances = chances.map((chance) => Number(chance.toFixed(3)));
    this.log.push(entry);

    // All in and called: nothing left to hide.
    const seats = this.stillIn();
    const called = !this.toSpeak.length && seats.length > 1;
    if (called && seats.every((other) => !this.stack(other)) && this.board.length < 5) this.cardsUp = true;
  }

  // Pay out the pot. Everyone starts a hand with the same stack, so there is only one.
  settle() {
    const { paid } = this, seats = this.stillIn();
    const hands = Object.fromEntries(seats.map((seat) => [seat, [...this.cards[seat], ...this.board]]));
    const beaten = (seat) => seats.some((other) => compare(best(hands[other]), best(hands[seat])) > 0);
    const showdown = seats.length > 1;
    const winners = showdown ? seats.filter((seat) => !beaten(seat)) : seats;

    // What nobody matched returns to whoever bet it and was never part of the pot.
    const [most, second] = [...paid].sort((a, b) => b - a);
    const pot = sum(paid) - (most - second);

    // Chips that can't be shared evenly go to the first winners after the button.
    const share = Math.floor(pot / winners.length), leftOver = pot % winners.length;
    const won = paid.map(() => 0);
    this.after(this.button).filter((seat) => winners.includes(seat)).forEach((seat, i) => {
      won[seat] = share + (i < leftOver ? 1 : 0);
    });
    const net = won.map((chips, seat) => chips - paid[seat]);
    net[winners[0]] += most - second; // only a sole winner has chips that nobody matched

    if (showdown) {
      // Next to the cards "two pair" or "straight" is enough.
      const short = (name) => name.split(/,| to the/)[0].replace(/^a /, "");
      for (const seat of seats) this.said[seat] = short(nameHand(hands[seat]));
    }
    for (const seat of winners) this.said[seat] = `won ${won[seat]}`;
    this.bankroll += net[YOU];
    this.result = { winners, won, net, text: this.tellResult(winners, won, net, showdown ? hands : null) };
  }

  // ---- Putting it into words

  name(seat) {
    return seat === YOU ? "You" : `Seat ${seat}`;
  }

  describe(seat, action, chips, someoneBet) {
    if (action === FOLD) return "folded";
    if (action === CHECK_CALL && !chips) return "checked";
    const allIn = this.stack(seat) === 0;
    if (action === CHECK_CALL) return `called ${chips}${allIn ? ", all in" : ""}`;
    if (allIn) return "went all in";
    return `${someoneBet ? "raised to" : "bet"} ${this.bets()[seat]}`;
  }

  tellResult(winners, won, net, hands) {
    const [first] = winners;
    const names = listed(winners.map((seat) => this.name(seat)));
    let text;
    if (!hands) {
      text = `${names} won a pot of ${sum(won)} because everyone else folded.`;
    } else if (winners.length === 1) {
      const losers = Object.values(hands).filter((cards) => cards !== hands[first]);
      const card = kicker(hands[first], losers);
      text = `${names} won a pot of ${sum(won)} with ${nameHand(hands[first])}`;
      text += card ? `, ${card} kicker.` : ".";
    } else {
      const each = winners.every((seat) => won[seat] === won[first]) ? `, ${won[first]} each` : "";
      text = `${names} split a pot of ${sum(won)} with ${nameHand(hands[first])}${each}.`;
    }
    if (net[YOU] > 0) text += ` You gained ${net[YOU]}.`;
    if (net[YOU] < 0) text += ` You lost ${-net[YOU]}.`;
    return text;
  }

  // For example "After 14 hands you are 120 chips down."
  standing() {
    const hands = this.result ? this.hand : this.hand - 1;
    if (hands < 1) return "";
    const count = (number, noun) => `${number} ${noun}${number > 1 ? "s" : ""}`;
    const direction = this.bankroll > 0 ? "up" : "down";
    const chips = this.bankroll ? `${count(Math.abs(this.bankroll), "chip")} ${direction}` : "even";
    return `After ${count(hands, "hand")} you are ${chips}.`;
  }

  // ---- What the page is told

  view() {
    const over = Boolean(this.result);
    const bets = over ? this.paid.map(() => 0) : this.bets();
    const pot = over ? 0 : sum(this.paid); // the winner has it by then
    const turn = ["bot", "you"].includes(this.waitingFor) ? this.toSpeak[0] : null;
    return {
      hand: this.hand,
      street: this.street(),
      board: [...this.board],
      pot,
      collected: pot - sum(bets),
      decision: this.decision,
      to_call: this.waitingFor === "you" ? this.toCall(YOU) : 0,
      button: this.button,
      you: YOU,
      seats: this.paid.map((_, seat) => ({
        name: this.name(seat),
        trained: seat === YOU ? null : this.#bots[seat].name,
        stack: this.stack(seat),
        bet: bets[seat],
        folded: this.folded[seat],
        turn: seat === turn,
        said: this.said[seat],
        // Your own cards, those of players who are all in and called, and all of them afterwards.
        cards: seat === YOU || over || (this.cardsUp && !this.folded[seat]) ? this.cards[seat] : null,
      })),
      choices: this.choices(),
      log: this.log.map(({ chances, ...entry }) => (over ? { ...entry, chances } : entry)),
      result: this.result,
      standing: this.standing(),
    };
  }

  // Your options. A button shows `verb` above `amount`; `chips` is what leaves your stack.
  choices() {
    if (this.waitingFor !== "you") return [];
    const legal = this.legal(YOU), stack = this.stack(YOU), pot = sum(this.paid);
    const bet = this.bets()[YOU], someoneBet = Math.max(...this.bets()) > 0, toCall = this.toCall(YOU);
    const choices = [];
    const add = (id, verb, amount, chips, label) =>
      choices.push({ id, verb, amount: String(amount), chips, label });

    if (toCall) {
      const allIn = toCall === stack ? ", all in" : "";
      add(FOLD, "Fold", "", 0, "Fold");
      add(CHECK_CALL, `Call${allIn}`, toCall, toCall, `Call ${toCall}${allIn}`);
    } else {
      add(CHECK_CALL, "Check", "", 0, "Check");
    }
    const sizes = [[RAISE_HALF_POT, "Small", Math.floor(pot / 2)], [RAISE_POT, "Big", pot]]
      .filter(([id, , chips]) => legal[id] && chips < stack);
    for (const [id, size, chips] of sizes) {
      const word = someoneBet ? "raise" : "bet";
      // A single raise is neither small nor big.
      const verb = sizes.length === 2 ? `${size} ${word}` : word[0].toUpperCase() + word.slice(1);
      if (someoneBet) add(id, verb, `to ${bet + chips}`, chips, `${verb} to ${bet + chips}`);
      else add(id, verb, chips, chips, `${verb} of ${chips}`);
    }
    if (legal[ALL_IN]) add(ALL_IN, "All in", bet + stack, stack, `All in, ${bet + stack}`);
    return choices;
  }

  // ---- The rules, as RLCard has them, but nobody may fold if checking is free

  legal(seat) {
    const stack = this.stack(seat), pot = sum(this.paid), toCall = this.toCall(seat);
    const canRaise = toCall < stack;
    const half = Math.floor(pot / 2);
    return [toCall > 0, true, canRaise && half <= stack && half > toCall, canRaise && pot <= stack, canRaise];
  }

  // What a network gets to see: a flag for each of the 52 cards that is its own or on the board,
  // the chips it has put in, the most that anyone has put in, the hand its own cards make, the pot,
  // how many opponents are still in the hand, and how many of those act after it on later streets.
  // The cards are in RLCard's order, which starts with the ace, because the networks were trained on it.
  sees(seat) {
    const input = Array(58).fill(0);
    for (const [suit, rank] of [...this.cards[seat], ...this.board]) {
      input[13 * "SHDC".indexOf(suit) + "A23456789TJQK".indexOf(rank)] = 1;
    }
    const stillIn = this.after(this.button).filter((other) => !this.folded[other]);
    const opponents = stillIn.length - 1;
    input[52] = this.paid[seat];
    input[53] = Math.max(...this.paid);
    input[54] = madeHand(this.cards[seat], this.board);
    input[55] = sum(this.paid);
    input[56] = opponents;
    input[57] = opponents - stillIn.indexOf(seat);
    return input;
  }

  // ---- Small facts about the hand

  street() {
    return STREETS[this.board.length];
  }

  // All seats clockwise, starting with the one after `seat` and ending with `seat` itself.
  after(seat) {
    return Array.from({ length: this.players }, (_, i) => (seat + 1 + i) % this.players);
  }

  canAct(seat) {
    return !this.folded[seat] && this.stack(seat) > 0;
  }

  stillIn() {
    return [...this.folded.keys()].filter((seat) => !this.folded[seat]);
  }

  stack(seat) {
    return this.result ? STACK + this.result.net[seat] : STACK - this.paid[seat];
  }

  // Chips everyone has put in on this street
  bets() {
    return this.paid.map((chips, seat) => chips - this.paidBefore[seat]);
  }

  // What a call costs this seat. All stacks start equal, so it is never more than it has.
  toCall(seat) {
    const bets = this.bets();
    return Math.max(...bets) - bets[seat];
  }
}

function shuffled() {
  const deck = [..."SHDC"].flatMap((suit) => [..."A23456789TJQK"].map((rank) => suit + rank));
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return deck;
}

// "You, Seat 2 and Seat 3"
function listed(names) {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0];
}
