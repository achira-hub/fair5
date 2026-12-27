// Draws both arms from their joint angles, on a plain canvas.
import { colour } from "./util.js";

const TURN = [[0, 1], [1, 0], [1, 0], [0, 1], [0, -1], [1, 0]]; // cos and sin of alpha
const ARM = {
  fr5: { a: [0, -0.425, -0.395, 0, 0, 0], d: [0.152, 0, 0, 0.102, 0.102, 0.1], thick: 0.052 },
  ur3: { a: [0, -0.24365, -0.21325, 0, 0, 0], d: [0.1519, 0, 0, 0.11235, 0.08535, 0.0819], thick: 0.043 },
};

function points(arm, q, at) {
  let m = [[1, 0, 0, at[0]], [0, 1, 0, at[1]], [0, 0, 1, 0]];
  const out = [[at[0], at[1], 0]];
  for (let i = 0; i < 6; i++) {
    const c = Math.cos((q[i] * Math.PI) / 180), s = Math.sin((q[i] * Math.PI) / 180);
    const [ca, sa] = TURN[i], a = arm.a[i], d = arm.d[i];
    out.push(m.map((r) => r[3] + d * r[2]));
    const t = [[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]];
    m = m.map((r) => [0, 1, 2, 3].map((k) => r[0] * t[0][k] + r[1] * t[1][k] + r[2] * t[2][k] + r[3] * t[3][k]));
    out.push(m.map((r) => r[3]));
  }
  // A small bar on the flange. Without it, nobody could see joint 6 turning.
  out.flag = m.map((r) => r[3] + arm.thick * 2.8 * r[0]);
  return out; // the point after joint i+1 is number 2i+2
}

// The way of the point that swings farthest when only this joint turns: from here to the goal.
function swing(arm, q, joint, turn, at) {
  const steps = 24, poses = Array.from({ length: steps + 1 }, (_, k) => points(arm, q.map((x, i) => (i === joint ? x + (Math.max(-300, Math.min(300, turn)) * k) / steps : x)), at));
  const middle = poses[0][2 * joint + 1], all = (p) => [...p.slice(2 * joint + 2), p.flag];
  const far = all(poses[0]).map((p, i) => [Math.hypot(...p.map((x, k) => x - all(poses[steps])[i][k])), Math.hypot(...p.map((x, k) => x - middle[k])), i]).sort((a, b) => b[0] - a[0] || b[1] - a[1])[0][2];
  return poses.map((p) => all(p)[far]);
}

// The side from which the turning of this joint is seen best, with the flange in front of the
// wrist. Sides near the usual one count more, so that the two pictures stay easy to compare.
function bestView(arm, q, joint, turn, home) {
  const way = swing(arm, q, joint, turn, [0, 0]), at = points(arm, q, [0, 0]);
  const worth = ({ turn: t, tilt }) => {
    const depth = (p) => (-p[0] * Math.sin(t) + p[1] * Math.cos(t)) * Math.cos(tilt) - p[2] * Math.sin(tilt);
    const flat = way.map((p) => [p[0] * Math.cos(t) + p[1] * Math.sin(t), (-p[0] * Math.sin(t) + p[1] * Math.cos(t)) * Math.sin(tilt) + p[2] * Math.cos(tilt)]);
    const seen = flat.slice(1).reduce((sum, p, i) => sum + Math.hypot(p[0] - flat[i][0], p[1] - flat[i][1]), 0);
    return seen * (depth(at[12]) < depth(at[8]) ? 1 : 0.55) * (0.85 + 0.15 * Math.cos(t - home.turn));
  };
  const views = Array.from({ length: 16 }, (_, k) => [-0.2, 0.3, 0.8].map((tilt) => ({ turn: home.turn + (k * Math.PI) / 8, tilt, zoom: 1 }))).flat();
  const best = views.reduce((a, b) => (worth(b) > worth(a) ? b : a));
  // Everything that matters has to fit: the wrist, and the whole way of the arrow.
  const ct = Math.cos(best.turn), st = Math.sin(best.turn), ci = Math.cos(best.tilt), si = Math.sin(best.tilt);
  const right = [ct, st, 0], up = [-st * si, ct * si, ci], along = (p, v) => p[0] * v[0] + p[1] * v[1] + p[2] * v[2];
  const all = [...way, ...at.slice(8), at.flag], range = (v) => { const x = all.map((p) => along(p, v)); return [Math.min(...x), Math.max(...x)]; };
  const [x0, x1] = range(right), [y0, y1] = range(up);
  return { ...best, middle: right.map((r, i) => (r * (x0 + x1)) / 2 + (up[i] * (y0 + y1)) / 2), span: Math.max(x1 - x0, y1 - y0) + arm.thick * 1.6 };
}

const VIEW = { turn: -1.15, tilt: 0.42, zoom: 1 };
const BEHIND = { turn: 2.25, tilt: 0.3, zoom: 1 }; // as a person sees it who stands behind the base

export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.view = { ...VIEW };
    this.home = VIEW;
    this.stage = "";
    this.pose = null;
    let from = null;
    canvas.addEventListener("pointerdown", (e) => { from = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!from) return;
      this.view.turn -= (e.clientX - from[0]) * 0.008;
      this.view.tilt = Math.min(1.5, Math.max(-0.1, this.view.tilt + (e.clientY - from[1]) * 0.008));
      from = [e.clientX, e.clientY];
      this.draw();
    });
    canvas.addEventListener("pointerup", () => { from = null; });
    canvas.addEventListener("dblclick", () => { this.view = { ...this.home }; this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  show(pose) {
    const g = pose.guide, stage = g ? `${g.pose} ${g.stage}` : "";
    if (stage !== this.stage) {
      // Joint 1 turns the whole arm. The view turns with it, or some poses would be seen edge-on.
      const first = g && (g.goal || pose.ur3 || [0])[0];
      this.home = g ? { ...BEHIND, turn: BEHIND.turn + (first * Math.PI) / 180 } : VIEW;
      if (g || this.stage) this.view = { ...this.home };
      this.stage = stage;
    }
    this.pose = pose;
    this.draw();
  }

  draw() {
    const { canvas, pose } = this, box = canvas.getBoundingClientRect();
    if (!box.width || !pose) return;
    const ratio = devicePixelRatio || 1;
    canvas.width = box.width * ratio; canvas.height = box.height * ratio;
    const g = canvas.getContext("2d");
    g.scale(ratio, ratio);
    this.scene(g, box, this.view);
    const guide = pose.guide, joint = guide?.joint;
    if (joint == null || joint < 3 || !pose[guide.stage]) return;
    // The last three joints are small, so they get a picture of their own.
    const side = Math.min(230, box.width * 0.4), arm = ARM[guide.stage], q = pose[guide.stage];
    if (this.closest !== `${this.stage} ${joint}`) { this.closest = `${this.stage} ${joint}`; this.close = bestView(arm, q, joint, guide.turn[joint], this.home); }
    g.save();
    g.translate(box.width - side - 12, box.height - side - 12);
    g.beginPath(); g.roundRect(0, 0, side, side, 10); g.fillStyle = colour("--inset"); g.fill(); g.clip();
    this.scene(g, { width: side, height: side }, this.close, true);
    g.fillStyle = colour("--quiet"); g.font = "600 13px system-ui, sans-serif"; g.textAlign = "left";
    g.fillText("The wrist, enlarged", 10, 20);
    g.restore();
  }

  // Everything once. `focus`: only the wrist, from near, as `bestView` says.
  scene(g, box, view, focus) {
    const { pose } = this;
    const guide = pose.guide, alone = guide && guide.stage !== "compare" ? guide.stage : null;
    const wished = guide && !alone && guide.goal; // how the FR5 should look, never how it stands
    const both = !alone && pose.ur3 && (pose.fr5 || pose.target || wished);
    const { turn, tilt, zoom } = view;
    // To compare them, both arms stand side by side as seen from the usual side.
    const beside = guide ? [Math.cos(this.home.turn), Math.sin(this.home.turn)] : [0, 1];
    const place = { fr5: beside.map((x) => (both ? 0.42 * x : 0)), ur3: beside.map((x) => (both ? -0.62 * x : 0)) };
    const ct = Math.cos(turn), st = Math.sin(turn), ci = Math.cos(tilt), si = Math.sin(tilt);
    const size = focus ? (box.height - 26) / view.span : (alone === "ur3" ? Math.min(box.width / 0.95, box.height / 0.82) : guide ? Math.min(box.width / (both ? 2 : 1.45), box.height / 1.3) : Math.min(box.width / (both ? 1.9 : 1.4), box.height / 1.2)) * zoom;
    const middle = focus ? view.middle : [0, 0, alone === "ur3" ? 0.27 : guide ? 0.43 : 0.34], slim = focus ? 0.5 : 1;
    const eye = (p) => {
      const px = p[0] - middle[0], py = p[1] - middle[1], z = p[2] - middle[2];
      const x = px * ct + py * st, y = -px * st + py * ct;
      const depth = y * ci - z * si, scale = size * (4 / (4 + depth));
      return [box.width / 2 + x * scale, box.height / 2 + (focus ? 10 : 0) - (y * si + z * ci) * scale, depth, scale];
    };
    const line = (a, b) => { g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); };

    g.lineWidth = 1; g.strokeStyle = colour("--line");
    for (let i = -5; i <= 5 && !focus; i++) {
      line(eye([i * 0.2, -1.2, 0]), eye([i * 0.2, 1.2, 0]));
      if (Math.abs(i) <= 5) line(eye([-1, i * 0.24, 0]), eye([1, i * 0.24, 0]));
    }
    const robots = [];
    if (alone) {
      if (guide.goal) robots.push([alone, guide.goal, "faint"]);
      if (pose[alone]) robots.push([alone, pose[alone], "solid"]);
    }
    if (wished) robots.push(["fr5", wished, "faint"]);
    if (pose.fr5 && !alone) robots.push(["fr5", pose.fr5, "solid"]);
    for (const q of [pose.follow, pose.target]) {
      if (q && (!pose.fr5 || q.some((x, i) => Math.abs(x - pose.fr5[i]) > 0.7))) { robots.push(["fr5", q, "faint"]); break; }
    }
    if (pose.ur3 && !alone) robots.push(["ur3", pose.ur3, "solid"]);

    const parts = [];
    let ring = null; // on the axis of the joint itself, and not at the far end of the link after it
    for (const [name, q, look] of robots) {
      const arm = ARM[name], at = points(arm, q, place[name]), seen = at.map((p) => ({ p, e: eye(p) }));
      const flag = eye(at.flag), end = seen[seen.length - 1].e;
      const now = alone ? { arm: alone, joint: guide.joint } : pose.marked;
      if (look === "solid" && now && now.arm === name && now.joint != null) ring = { b: seen[2 * now.joint + 1].e, width: arm.thick * 0.95 * (now.joint > 2 ? 0.8 : 1) * slim };
      parts.push({ depth: (flag[2] + end[2]) / 2 - 0.01, a: end, b: flag, width: arm.thick * 0.55 * slim, look, name, flag: true });
      g.strokeStyle = colour("--shade"); g.lineCap = "round";
      if (look === "solid" && !focus) for (let i = 1; i < seen.length; i++) {
        const a = eye([seen[i - 1].p[0], seen[i - 1].p[1], 0]), b = eye([seen[i].p[0], seen[i].p[1], 0]);
        g.lineWidth = arm.thick * 1.5 * a[3]; line(a, b);
      }
      for (let i = 1; i < seen.length; i++) {
        const a = seen[i - 1].e, b = seen[i].e;
        const thin = (i > 8 ? 0.8 : 1) * slim;
        parts.push({ depth: (a[2] + b[2]) / 2, a, b, width: arm.thick * 1.75 * thin, look, name });
        if (i % 2 === 0 || i === 1) parts.push({ depth: b[2] - 0.03, joint: i === 1 ? 0 : i / 2, b, width: arm.thick * 0.95 * thin, look, name });
      }
    }
    // The goal lies behind the arm, so that the arm itself always stays clear.
    parts.sort((x, y) => (alone && (y.look === "faint") - (x.look === "faint")) || y.depth - x.depth);
    for (const p of parts) {
      const own = colour(p.name === "ur3" ? "--ur3" : "--fr5"), faint = p.look === "faint", pale = guide ? own : colour("--ur3");
      const old = pose.arms?.[p.name]?.stale; // its last place, which may be long ago
      g.globalAlpha = !faint ? (old ? 0.35 : 1) : guide && !pose[p.name] ? 0.5 : 0.33; // clearer if it is the only one
      if (p.a) {
        if (!faint) { g.strokeStyle = colour("--edge"); g.lineWidth = p.width * p.b[3] + 2.5; line(p.a, p.b); }
        g.strokeStyle = faint ? pale : p.flag ? own : colour("--body"); g.lineWidth = p.width * p.b[3]; line(p.a, p.b);
      } else {
        g.fillStyle = faint ? pale : own;
        g.beginPath(); g.arc(p.b[0], p.b[1], p.width * p.b[3] * 0.62, 0, 7); g.fill();
      }
    }
    g.globalAlpha = 1;
    if (ring) {
      g.strokeStyle = colour("--ink"); g.lineWidth = 3;
      g.beginPath(); g.arc(ring.b[0], ring.b[1], ring.width * ring.b[3] * (focus ? 1.1 : 1.35), 0, 7); g.stroke();
    }
    if (alone && pose[alone] && guide.joint != null) {
      const way = swing(ARM[alone], pose[alone], guide.joint, guide.turn[guide.joint], place[alone]).map(eye);
      // The arrow stands where it is seen best: for the wrist, only in the enlarged picture.
      const text = `J${guide.joint + 1}  ${Math.round(Math.abs(guide.turn[guide.joint]))}°`;
      if (focus || guide.joint < 3) this.arrow(g, way, focus ? "" : text, box);
      else if (ring) this.label(g, text, ring.b[0], ring.b[1] - ring.width * ring.b[3] * 1.35 - 9, box);
    }
    if (focus) return;
    g.fillStyle = colour("--quiet"); g.font = "600 15px system-ui, sans-serif"; g.textAlign = "center";
    for (const [name] of robots.filter((r) => r[2] === "solid" || (guide && !pose[r[0]]))) {
      const e = eye([place[name][0], place[name][1], 0]);
      const old = pose.arms?.[name]?.stale;
      if (old) this.label(g, `${name.toUpperCase()}: no new data`, e[0], e[1] + 0.13 * e[3] + 12, box);
      else g.fillText(name.toUpperCase(), e[0], e[1] + 0.13 * e[3] + 12);
    }
  }

  arrow(g, way, text, box) {
    const [x, y] = way[way.length - 1], before = way.slice(0, -1).reverse().find((p) => Math.hypot(p[0] - x, p[1] - y) > 9) || way[0];
    const a = Math.atan2(y - before[1], x - before[0]), head = 15;
    g.lineCap = "round"; g.lineJoin = "round";
    for (const [c, w] of [[colour("--sheet"), 10], [colour("--ink"), 4.5]]) {
      g.strokeStyle = c; g.lineWidth = w;
      g.beginPath(); way.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.stroke();
      g.beginPath(); g.moveTo(x - head * Math.cos(a - 0.5), y - head * Math.sin(a - 0.5)); g.lineTo(x, y); g.lineTo(x - head * Math.cos(a + 0.5), y - head * Math.sin(a + 0.5)); g.stroke();
    }
    if (text) this.label(g, text, x + (22 + 4 * text.length) * Math.cos(a), y + 24 * Math.sin(a) + 6, box);
  }

  // Readable on any ground, and never outside of the picture.
  label(g, text, x, y, box) {
    g.font = "600 17px system-ui, sans-serif"; g.textAlign = "center"; g.lineJoin = "round";
    const half = g.measureText(text).width / 2 + 8;
    x = Math.min(box.width - half, Math.max(half, x)); y = Math.min(box.height - 12, Math.max(22, y));
    g.lineWidth = 6; g.strokeStyle = colour("--sheet"); g.strokeText(text, x, y);
    g.fillStyle = colour("--ink"); g.fillText(text, x, y);
  }
}
