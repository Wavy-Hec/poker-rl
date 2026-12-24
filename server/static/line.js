// The betting line: a racetrack printed on the cloth. The two buttons of the game travel along
// it. DEALER moves one seat every hand and TO ACT goes to whoever has to act.

import { calm } from "./motion.js";

// The same windows as in the @media rule for phones in table.css. Change both together.
export const phone = matchMedia("(max-width: 960px), (max-aspect-ratio: 1/1)");

const line = document.querySelector("#line");
let path, length;

// Fit the line around the middle of the table. It starts at the left end and runs clockwise.
export function layLine() {
  const cloth = line.getBoundingClientRect();
  const middle = document.querySelector("#middle").getBoundingClientRect();
  const bleed = phone.matches ? cloth.width * 0.25 : 0; // the ends run off the screen there
  const left = middle.left - bleed, right = middle.right + bleed;
  const top = middle.top - cloth.top, bottom = middle.bottom - cloth.top;
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const r = Math.min((bottom - top) / 2, 11.5 * rem); // round ends, or straight sides if it is tall
  const corner = `A${r} ${r} 0 0 1`;
  const shape = `M${left} ${(top + bottom) / 2}V${top + r}${corner} ${left + r} ${top}H${right - r}`
    + `${corner} ${right} ${top + r}V${bottom - r}${corner} ${right - r} ${bottom}H${left + r}${corner} ${left} ${bottom - r}Z`;
  line.innerHTML = `<path d="${shape}"/>`;
  path = line.firstElementChild;
  length = path.getTotalLength();
  for (const button of document.querySelectorAll(".puck")) button.style.offsetPath = `path("${shape}")`;
}

// How far along the line the place in front of x is. The far side of the table is the first half
// of the line and the near side the second, so on both sides the right end is at half its length.
function along(x, farSide) {
  let leftOfX = farSide ? 0 : length, rightOfX = length / 2;
  while (Math.abs(rightOfX - leftOfX) > 0.5) {
    const between = (leftOfX + rightOfX) / 2;
    if (path.getPointAtLength(between).x < x) leftOfX = between;
    else rightOfX = between;
  }
  return leftOfX;
}

// Slide a button along the line to the place in front of x, the short way round.
export function slide(button, x, farSide, animated) {
  const from = parseFloat(getComputedStyle(button).offsetDistance); // even if it is still moving
  const target = along(x, farSide);
  button.style.offsetDistance = `${target}px`;
  if (!animated || calm()) return;
  let way = target - from;
  if (way > length / 2) way -= length;
  if (way < -length / 2) way += length;
  button.animate([{ offsetDistance: `${from}px` }, { offsetDistance: `${from + way}px` }],
    { duration: 420, easing: "cubic-bezier(.4, 0, .2, 1)" });
}
