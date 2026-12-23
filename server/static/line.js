// The betting line: a racetrack printed on the cloth, with the rules set into it. The two
// buttons of the game travel along it. DEALER moves one seat every hand and ACTION goes to
// whoever has to act.

import { calm } from "./motion.js";

// On a phone the bots stand along the whole upper side, so everything goes on the lower one.
const RULES = ["No-limit hold’em, blinds 1 and 2", "100 chips each, every hand"];
const RULES_ON_A_PHONE = ["", "Blinds 1 and 2, 100 chips each"];
const phone = matchMedia("(max-width: 900px), (max-aspect-ratio: 1/1)");

const line = document.querySelector("#line");
const STEP = 2; // pixels between the points that are looked at to find a place on the track
let track; // the closed path the buttons run on

// Fit the line around the middle of the table.
export function layLine() {
  const cloth = line.getBoundingClientRect();
  const middle = document.querySelector("#middle").getBoundingClientRect();
  const bleed = phone.matches ? cloth.width * 0.25 : 0; // the ends run off the screen there
  const [above, below] = phone.matches ? RULES_ON_A_PHONE : RULES;
  const left = middle.left - cloth.left - bleed;
  const right = middle.right - cloth.left + bleed;
  const top = middle.top - cloth.top;
  const bottom = middle.bottom - cloth.top;
  const halfway = (top + bottom) / 2;
  const centre = (left + right) / 2;
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const r = Math.min((bottom - top) / 2, 11.5 * rem); // round ends, or straight sides if it is tall

  const over = `M${left} ${halfway}V${top + r}A${r} ${r} 0 0 1 ${left + r} ${top}H${right - r}A${r} ${r} 0 0 1 ${right} ${top + r}V${halfway}`;
  const under = `M${left} ${halfway}V${bottom - r}A${r} ${r} 0 0 0 ${left + r} ${bottom}H${right - r}A${r} ${r} 0 0 0 ${right} ${bottom - r}V${halfway}`;
  line.innerHTML = `
    <path id="over" d="${over}"/><text><textPath href="#over" startOffset="50%">${above}</textPath></text>
    <path id="under" d="${under}"/><text><textPath href="#under" startOffset="50%">${below}</textPath></text>
    <path id="track" d="M${centre} ${bottom}H${left + r}A${r} ${r} 0 0 1 ${left} ${bottom - r}V${top + r}A${r} ${r} 0 0 1 ${left + r} ${top}
      H${right - r}A${r} ${r} 0 0 1 ${right} ${top + r}V${bottom - r}A${r} ${r} 0 0 1 ${right - r} ${bottom}Z"/>`;
  track = line.querySelector("#track");
  const gaps = [leaveRoom("#over"), leaveRoom("#under")];
  const points = Array.from({ length: track.getTotalLength() / STEP }, (_, i) => track.getPointAtLength(i * STEP));
  Object.assign(track, { left, right, top, bottom, r, centre, gaps, points });
}

function leaveRoom(id) {
  const path = line.querySelector(id);
  const text = path.nextElementSibling.getComputedTextLength();
  if (!text) return 0;
  const gap = text + 24;
  const side = (path.getTotalLength() - gap) / 2;
  path.style.strokeDasharray = `${side} ${gap}`;
  return gap / 2;
}

// Where a button of the given size belongs when it is at a seat: DEALER on the left (side -1)
// and ACTION on the right (side 1) of the point nearest to the seat, clear of the printed rules.
export function besideSeat(seat, onTop, size, side) {
  const { left, right, r, centre } = track;
  const gap = track.gaps[onTop ? 0 : 1];
  const y = onTop ? track.top : track.bottom;
  const apart = size * 0.53;
  let x = seat.left + seat.width / 2 - line.getBoundingClientRect().left;
  if (phone.matches) {
    // Only you sit on the side with the text, so the buttons can take one end of it each.
    if (gap) return along(centre + side * (gap + apart), y);
  } else {
    x = Math.max(left + r + apart, Math.min(right - r - apart, x)); // not on the curve
    if (Math.abs(x - centre) < gap + size) x = centre - gap - 2 * apart;
  }
  return along(x + side * apart, y);
}

// How far along the track the point closest to (x, y) is.
function along(x, y) {
  let best = 0, shortest = Infinity;
  track.points.forEach((point, i) => {
    const distance = Math.hypot(point.x - x, point.y - y);
    if (distance < shortest) [best, shortest] = [i, distance];
  });
  return best * STEP;
}

// Slide a button along the line to a new place, the short way round.
export function slide(button, target, animated) {
  const whole = track.getTotalLength();
  const from = button.at ?? target;
  const way = ((((target - from) % whole) + whole * 1.5) % whole) - whole / 2;
  const spot = (at) => {
    const { x, y } = track.getPointAtLength(((at % whole) + whole) % whole);
    return `translate(${x}px, ${y}px) translate(-50%, -50%)`;
  };
  button.at = target;
  button.style.transform = spot(target);
  if (!animated || calm() || Math.abs(way) < 1) return;
  const steps = Array.from({ length: 25 }, (_, i) => ({ transform: spot(from + (way * i) / 24) }));
  button.animate(steps, { duration: 420, easing: "cubic-bezier(.4, 0, .2, 1)" });
}
