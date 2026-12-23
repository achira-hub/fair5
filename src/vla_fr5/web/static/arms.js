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
  return out; // the point after joint i+1 is number 2i+2
}

export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.view = { turn: -1.15, tilt: 0.42, zoom: 1 };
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
    canvas.addEventListener("dblclick", () => { this.view = { turn: -1.15, tilt: 0.42, zoom: 1 }; this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  show(pose) { this.pose = pose; this.draw(); }

  draw() {
    const { canvas, pose } = this, box = canvas.getBoundingClientRect();
    if (!box.width || !pose) return;
    const ratio = devicePixelRatio || 1;
    canvas.width = box.width * ratio; canvas.height = box.height * ratio;
    const g = canvas.getContext("2d");
    g.scale(ratio, ratio);
    const both = pose.ur3 && (pose.fr5 || pose.target);
    const place = { fr5: [0, both ? 0.42 : 0], ur3: [0, both ? -0.62 : 0] };
    const { turn, tilt, zoom } = this.view;
    const ct = Math.cos(turn), st = Math.sin(turn), ci = Math.cos(tilt), si = Math.sin(tilt);
    const size = Math.min(box.width / (both ? 1.9 : 1.4), box.height / 1.08) * zoom;
    const eye = (p) => {
      const x = p[0] * ct + p[1] * st, y = -p[0] * st + p[1] * ct, z = p[2] - 0.34;
      const depth = y * ci - z * si, scale = size * (4 / (4 + depth));
      return [box.width / 2 + x * scale, box.height / 2 - (y * si + z * ci) * scale, depth, scale];
    };
    const line = (a, b) => { g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); };

    g.lineWidth = 1; g.strokeStyle = colour("--line");
    for (let i = -5; i <= 5; i++) {
      line(eye([i * 0.2, -1.2, 0]), eye([i * 0.2, 1.2, 0]));
      if (Math.abs(i) <= 5) line(eye([-1, i * 0.24, 0]), eye([1, i * 0.24, 0]));
    }
    const robots = [];
    if (pose.fr5) robots.push(["fr5", pose.fr5, "solid"]);
    for (const q of [pose.follow, pose.target]) {
      if (q && (!pose.fr5 || q.some((x, i) => Math.abs(x - pose.fr5[i]) > 0.7))) { robots.push(["fr5", q, "faint"]); break; }
    }
    if (pose.ur3) robots.push(["ur3", pose.ur3, "solid"]);

    const parts = [];
    for (const [name, q, look] of robots) {
      const arm = ARM[name], seen = points(arm, q, place[name]).map((p) => ({ p, e: eye(p) }));
      g.strokeStyle = colour("--shade"); g.lineCap = "round";
      if (look === "solid") for (let i = 1; i < seen.length; i++) {
        const a = eye([seen[i - 1].p[0], seen[i - 1].p[1], 0]), b = eye([seen[i].p[0], seen[i].p[1], 0]);
        g.lineWidth = arm.thick * 1.5 * a[3]; line(a, b);
      }
      for (let i = 1; i < seen.length; i++) {
        const a = seen[i - 1].e, b = seen[i].e;
        const thin = i > 8 ? 0.8 : 1;
        parts.push({ depth: (a[2] + b[2]) / 2, a, b, width: arm.thick * 1.75 * thin, look, name });
        if (i % 2 === 0 || i === 1) parts.push({ depth: b[2] - 0.03, joint: i === 1 ? 0 : i / 2, b, width: arm.thick * 0.95 * thin, look, name });
      }
    }
    parts.sort((x, y) => y.depth - x.depth);
    for (const p of parts) {
      const own = colour(p.name === "ur3" ? "--ur3" : "--fr5"), faint = p.look === "faint";
      g.globalAlpha = faint ? 0.33 : 1;
      if (p.a) {
        if (!faint) { g.strokeStyle = colour("--edge"); g.lineWidth = p.width * p.b[3] + 2.5; line(p.a, p.b); }
        g.strokeStyle = faint ? colour("--ur3") : colour("--body"); g.lineWidth = p.width * p.b[3]; line(p.a, p.b);
      } else {
        g.fillStyle = faint ? colour("--ur3") : own;
        g.beginPath(); g.arc(p.b[0], p.b[1], p.width * p.b[3] * 0.62, 0, 7); g.fill();
        if (!faint && pose.marked && pose.marked.arm === p.name && pose.marked.joint + 1 === (p.joint || 1)) {
          g.strokeStyle = colour("--ink"); g.lineWidth = 3;
          g.beginPath(); g.arc(p.b[0], p.b[1], p.width * p.b[3] * 1.35, 0, 7); g.stroke();
        }
      }
    }
    g.globalAlpha = 1; g.fillStyle = colour("--quiet"); g.font = "600 15px system-ui, sans-serif"; g.textAlign = "center";
    for (const [name] of robots.filter((r) => r[2] === "solid")) {
      const e = eye([place[name][0], place[name][1], 0]);
      g.fillText(name.toUpperCase(), e[0], e[1] + 0.13 * e[3] + 12);
    }
  }
}
