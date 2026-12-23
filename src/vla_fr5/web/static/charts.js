// Charts as plain SVG: thin lines, one axis, a cross-hair with the values under the pointer.
import { h, svg, fixed } from "./util.js";

const LEFT = 44, RIGHT = 8;

function nice(low, high, count = 3) {
  const step0 = (high - low) / count || 1, power = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((x) => x * power).find((x) => x >= step0);
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

// series: [{name, colour, t, y, thin}]. `cursor` gets a function that moves the cross-hair.
export function lineChart({ title, series, unit = "", height = 130, low, high, least = 1, digits = 1, onseek, wide }) {
  const W = wide ? 900 : 420;
  const all = series.flatMap((s) => s.y).filter((v) => v != null && isFinite(v));
  let min = low ?? Math.min(...all), max = high ?? Math.max(...all);
  if (!all.length) { min = 0; max = 1; }
  if (max - min < least) { const c = (max + min) / 2; min = c - least / 2; max = c + least / 2; }
  if (low == null && high == null) { const pad = (max - min) * 0.06; min -= pad; max += pad; }
  const t0 = Math.min(...series.map((s) => s.t[0] ?? 0)), t1 = Math.max(...series.map((s) => s.t.at(-1) ?? 1));
  const bottom = height - 18, x = (t) => LEFT + ((t - t0) / (t1 - t0 || 1)) * (W - LEFT - RIGHT);
  const y = (v) => 6 + (1 - (v - min) / (max - min)) * (bottom - 6);
  const root = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "img", "aria-label": `${title}, ${series.map((s) => s.name).join(" and ")}` });
  for (const v of nice(min, max)) root.append(svg("line", { class: "grid", x1: LEFT, x2: W - RIGHT, y1: y(v), y2: y(v) }), svg("text", { x: LEFT - 6, y: y(v) + 4, "text-anchor": "end" }, +v.toFixed(3) + ""));
  for (const t of nice(t0, t1, wide ? 9 : 5)) root.append(svg("text", { x: x(t), y: height - 3, "text-anchor": "middle" }, `${+t.toFixed(2)}`));
  for (const s of series) {
    let d = "", pen = false;
    s.t.forEach((t, i) => {
      if (s.y[i] == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(t).toFixed(1)} ${y(s.y[i]).toFixed(1)}`; pen = true;
    });
    root.append(svg("path", { d, fill: "none", stroke: `var(${s.colour})`, "stroke-width": s.thin ? 1.4 : 2, "stroke-linejoin": "round" }));
  }
  const cross = svg("line", { class: "cross", y1: 4, y2: bottom, visibility: "hidden" });
  root.append(cross);
  const tip = h("div", { class: "tip", hidden: true });
  const el = h("div", { class: "chart" }, h("h3", {}, title, unit && h("span", { class: "quiet small" }, ` ${unit}`)), root, tip);
  const at = (s, t) => { let a = 0, b = s.t.length - 1; while (a < b) { const m = (a + b) >> 1; if (s.t[m] < t) a = m + 1; else b = m; } return a && t - s.t[a - 1] < s.t[a] - t ? a - 1 : a; };
  const time = (e) => { const r = root.getBoundingClientRect(); return t0 + (((e.clientX - r.left) / r.width) * W - LEFT) / (W - LEFT - RIGHT) * (t1 - t0); };
  el.cursor = (t) => { cross.setAttribute("visibility", t == null ? "hidden" : "visible"); if (t == null) return; const px = x(Math.min(t1, Math.max(t0, t))); cross.setAttribute("x1", px); cross.setAttribute("x2", px); };
  root.addEventListener("pointermove", (e) => {
    const t = Math.min(t1, Math.max(t0, time(e)));
    if (!onseek) el.cursor(t);
    tip.hidden = false;
    tip.textContent = `${fixed(t, 2)} s:  ` + series.map((s) => `${s.name} ${fixed(s.y[at(s, t)], digits)}`).join(",  ");
    const r = root.getBoundingClientRect(), left = e.clientX - r.left;
    tip.style.left = `${Math.min(left + 12, r.width - tip.offsetWidth)}px`; tip.style.top = "0px";
  });
  root.addEventListener("pointerleave", () => { tip.hidden = true; if (!onseek) el.cursor(null); });
  if (onseek) root.addEventListener("click", (e) => onseek(Math.min(t1, Math.max(t0, time(e)))));
  return el;
}

export const legend = (items) => h("div", { class: "legend-row" }, items.map(([name, colour, opacity]) => h("span", { class: "key", style: { "--c": `var(${colour})`, "--o": opacity ?? 1 } }, name)));

// Where the flange stopped each time, seen from above, with the ISO 9283 circle.
export function targetChart(title, pose) {
  const size = 230, all = pose.off_mm.flat().map(Math.abs), reach = Math.max(pose.rp_mm, ...all, 0.01) * 1.15;
  const c = size / 2, s = (v) => (v / reach) * (c - 16);
  const root = svg("svg", { viewBox: `0 0 ${size} ${size}`, role: "img", "aria-label": `${title}: ${pose.off_mm.length} arrivals, repeatability ${pose.rp_mm} mm` });
  root.append(
    svg("line", { class: "grid", x1: 10, x2: size - 10, y1: c, y2: c }), svg("line", { class: "grid", y1: 10, y2: size - 10, x1: c, x2: c }),
    svg("circle", { cx: c, cy: c, r: s(pose.rp_mm), fill: "none", stroke: "var(--quiet)", "stroke-dasharray": "4 4" }),
    svg("text", { x: c + 5, y: c - s(pose.rp_mm) - 4 }, `${fixed(pose.rp_mm, 3)} mm`),
  );
  pose.off_mm.forEach(([x, y], i) => {
    const dot = svg("circle", { cx: c + s(x), cy: c - s(y), r: 4.5, fill: "var(--fr5)", stroke: "var(--sheet)", "stroke-width": 1.5 });
    dot.append(svg("title", {}, `Round ${i + 1}: ${signed3(x)}, ${signed3(y)} mm`));
    root.append(dot);
  });
  const el = h("div", { class: "chart" }, h("h3", {}, title), root);
  el.style.maxWidth = "19rem";
  return el;
}
const signed3 = (v) => (v >= 0 ? "+" : "") + v.toFixed(3);
