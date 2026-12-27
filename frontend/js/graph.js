// The merge drawn as a branch graph, like `git log --graph`: the base splits into the
// fine-tuned models, and they join again in the merged one. A line's width is the model's weight.
import { svg } from "./dom.js";

const X0 = 13;
const STEP = 17;
const LANES = 6; // colours in the palette; further models reuse them, their rows are named anyway

const lane = (i) => `var(--lane-${(i % LANES) + 1})`;
const railWidth = (models) => X0 * 2 + STEP * models + 4;

/**
 * points: {base: y, models: [y...], merged: y, end: y} in pixels from the top of the rail.
 * shares: each model's part of the total weight, 0..1. picked: which models are chosen already.
 */
function drawRail(el, { base, models, merged, end }, shares, picked = models.map(() => true)) {
  const n = models.length;
  const width = railWidth(n);
  const strand = Math.min(3.4, 24 / n); // all of them together are as wide as the dot of the merged model
  if (el.dataset.lanes !== String(n)) { // build once per number of models, then only move things
    el.dataset.lanes = n;
    const lanes = models.map((_, i) => svg("path", { class: "rail-lane", style: `stroke:${lane(i)}` }));
    const strands = models.map((_, i) => svg("path", { class: "rail-lane", style: `stroke:${lane(i)};stroke-width:${strand}` }));
    const dots = models.map((_, i) => svg("circle", { r: 7.5, class: "rail-dot", style: `fill:${lane(i)}` }));
    el.replaceChildren(svg("svg", { "aria-hidden": "true" }, [...lanes].reverse(), strands, dots, // inner lanes on top
      svg("circle", { r: 7.5, class: "rail-dot rail-base" }), svg("circle", { r: 10, class: "rail-dot rail-merged" })));
    el.style.width = `${width}px`;
  }
  const root = el.firstChild;
  for (const [k, v] of [["width", width], ["height", end], ["viewBox", `0 0 ${width} ${end}`]]) root.setAttribute(k, v);
  const all = [...root.querySelectorAll("path")];
  const paths = [...all.slice(0, n).reverse(), ...all.slice(n)];
  const dots = root.querySelectorAll("circle");
  models.forEach((y, i) => {
    const x = X0 + STEP * (i + 1);
    const swing = Math.min(30 + 8 * i, (merged - base) / 3); // outer lanes swing wider, but each is straight where its dot is
    const [out, back] = [Math.min(swing, y - base), Math.min(swing, merged - y)];
    paths[i].setAttribute("d", `M${X0} ${base}C${X0} ${base + out * 0.75} ${x} ${base + out * 0.25} ${x} ${base + out}V${merged - back}C${x} ${merged - back * 0.25} ${X0} ${merged - back * 0.75} ${X0} ${merged}`);
    paths[i].style.strokeWidth = picked[i] ? 2 + 7 * (shares[i] || 0) : 2;
    paths[i].classList.toggle("empty", !picked[i]);
    // After the join the strands run on side by side: the merged model carries all of them.
    const sx = X0 + (i - (n - 1) / 2) * strand;
    paths[n + i].setAttribute("d", `M${sx} ${merged}V${end}`);
    paths[n + i].style.display = picked[i] && merged + 12 < end ? "" : "none";
    dots[i].setAttribute("cx", x);
    dots[i].setAttribute("cy", y);
    dots[i].classList.toggle("empty", !picked[i]);
  });
  for (const [dot, y] of [[dots[n], base], [dots[n + 1], merged]]) { dot.setAttribute("cx", X0); dot.setAttribute("cy", y); }
  dots[n + 1].classList.toggle("empty", picked.filter(Boolean).length < 2);
}

/** Keep a rail lined up with its rows. rows(): {base, models[], merged} elements. */
export function attachRail(box, rail, rows, shares, picked) {
  const draw = () => {
    if (!box.isConnected) return;
    const top = box.getBoundingClientRect().top;
    const mid = (el) => { const r = el.getBoundingClientRect(); return Math.round(r.top - top + r.height / 2); };
    const r = rows();
    drawRail(rail, { base: mid(r.base), models: r.models.map(mid), merged: mid(r.merged), end: Math.round(box.getBoundingClientRect().height) }, shares(), picked && picked());
  };
  const watch = new ResizeObserver(draw);
  watch.observe(box);
  return { draw, stop: () => watch.disconnect() };
}
