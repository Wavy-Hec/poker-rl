// Movement, only where something on the table really moves.

export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

const centreOf = (el) => {
  const box = el.getBoundingClientRect();
  return { x: box.left + box.width / 2, y: box.top + box.height / 2 };
};

// Let `el` arrive at its place from where `origin` is.
export function comeFrom(origin, el, duration = 280) {
  if (calm() || !origin || !el) return;
  const a = centreOf(origin), b = centreOf(el);
  el.animate([{ transform: `translate(${a.x - b.x}px, ${a.y - b.y}px)` }, { transform: "none" }],
    { duration, easing: "cubic-bezier(.2, .7, .3, 1)" });
}

// Send a copy of `el` to `goal`. The page may already show the table without `el`.
export function sendTo(goal, el, duration = 380) {
  if (calm() || !goal || !el) return;
  const a = el.getBoundingClientRect(), b = centreOf(goal);
  const copy = el.cloneNode(true);
  copy.classList.add("in-flight");
  Object.assign(copy.style, { left: `${a.left}px`, top: `${a.top}px` });
  document.body.append(copy);
  copy.animate([{ transform: "none" }, {
    transform: `translate(${b.x - a.left - a.width / 2}px, ${b.y - a.top - a.height / 2}px)`,
  }], { duration, easing: "cubic-bezier(.4, 0, .3, 1)" }).finished.finally(() => copy.remove());
}

// Turn cards over where they lie, one after the other.
export function turnOver(cards) {
  if (calm()) return;
  cards.forEach((el, i) => el.animate([{ transform: "scaleX(0)" }, { transform: "none" }],
    { duration: 180, delay: i * 90, fill: "backwards", easing: "ease-out" }));
}
