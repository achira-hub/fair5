// Small helpers. No library: the robot computer may have no internet.

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") for (const [n, x] of Object.entries(v)) el.style.setProperty(n, x);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...children.flat(9).filter((c) => c != null && c !== false).map((c) => (c instanceof Node ? c : String(c))));
  return el;
}

// Text from the program: commands stand between backticks.
export const rich = (text) => String(text).split("`").map((part, i) => (i % 2 ? h("code", {}, part) : part));

export function svg(tag, props, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props || {})) if (v != null) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

const SHAPES = {
  ok: ["M5 12.5l4.5 4.5L19 7.5", "--ok", "passed"],
  warn: ["M12 6v7.5M12 17.6v.2", "--warn", "passed, with a warning"],
  fail: ["M7 7l10 10M17 7L7 17", "--fail", "failed"],
  skip: ["M7 12h10", "--quiet", "not tested"],
  old: ["M12 6.5V12l3.5 2.5", "--warn", "do it again, the settings have changed"],
  todo: ["", "--edge", "not done yet"],
  part: ["M12 6.5a5.5 5.5 0 010 11", "--warn", "passed in part"],
  next: ["M10 7l5 5-5 5", "--ink", "next"],
  page: ["M12 12v.2", "--quiet", "page"],
  lock: ["M8 11V9a4 4 0 018 0v2M7.5 11h9v6.5h-9z", "--quiet", "locked"],
};

// A result never depends on its colour alone: every state has its own shape and a name.
export function mark(state) {
  const [path, colour, name] = SHAPES[state] || SHAPES.todo;
  const el = svg("svg", { viewBox: "0 0 24 24", class: "mark", role: "img", "aria-label": name });
  el.append(
    svg("title", {}, name),
    svg("circle", { cx: 12, cy: 12, r: 10.5, fill: "none", stroke: `var(${colour})`, "stroke-width": 1.8 }),
    svg("path", { d: path, fill: "none", stroke: `var(${colour})`, "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round" }),
  );
  return el;
}

export const fixed = (x, digits = 1) => (x == null || !isFinite(x) ? "–" : x.toFixed(digits).replace(/^-(0\.?0*)$/, "$1"));
export const signed = (x, digits = 1) => (x == null ? "–" : (x >= 0 ? "+" : "") + fixed(x, digits));
export const colour = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export async function get(path) {
  const answer = await fetch(path);
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error || "The program did not understand this.");
  return data;
}

// The browser sends its cookie to every port of this computer. So a button needs a second key, which
// only pages of this very address can read. The program puts it behind the # when it lets us in.
const KEY = "vla_fr5_key", given = location.hash.match(/^#key=([\w-]+)$/);
if (given) { localStorage.setItem(KEY, given[1]); history.replaceState(null, "", "#/"); }

// A test goes on only while the tab in which it was started is open. A new name after every reload.
const TAB = Array.from(crypto.getRandomValues(new Uint32Array(4)), (x) => x.toString(36)).join("");

export async function post(path, body) {
  const answer = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Tab": TAB, "X-Key": localStorage.getItem(KEY) || "" }, body: JSON.stringify(body || {}) });
  if (answer.status === 403) throw new Error("This page may only watch. Open the address from the terminal again.");
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error || "The program did not understand this.");
  return data;
}

// Values for the arms and the pedal go out strictly one after the other. Two requests at once could
// arrive in the wrong order, and a released pedal would then count as pressed.
let waiting = null, sending = false;
export function panel(values) {
  waiting = { ...waiting, ...values };
  if (!sending) flush();
}
async function flush() {
  sending = true;
  while (waiting) {
    const now = waiting;
    waiting = null;
    try { await post("/api/panel", now); } catch (e) { console.warn(e); }
  }
  sending = false;
}

// A button that counts only while it is held, with the mouse, a finger or the key P.
export function holdButton(props, label, name) {
  let down = false;
  const set = (value) => {
    if (value === down) return;
    down = value;
    el.classList.toggle("down", down);
    panel({ [name]: down ? 1 : 0 });
  };
  const el = h("button", { type: "button", ...props }, label);
  el.addEventListener("pointerdown", (e) => { el.setPointerCapture(e.pointerId); set(true); });
  for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(end, () => set(false));
  el.addEventListener("contextmenu", (e) => e.preventDefault());
  addEventListener("blur", () => set(false));
  document.addEventListener("visibilitychange", () => document.hidden && set(false));
  el.hold = set;
  return el;
}

// A button that does something once for a click, and again and again while it is held.
export function stepButton(props, label, act) {
  let timer = null;
  const end = () => { clearInterval(timer); timer = null; };
  const el = h("button", { type: "button", ...props }, label);
  el.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    act();
    const began = Date.now();
    end(); timer = setInterval(() => { if (Date.now() - began > 400) act(); }, 90);
  });
  for (const name of ["pointerup", "pointerleave", "pointercancel"]) el.addEventListener(name, end);
  el.addEventListener("click", (e) => { if (!e.detail) act(); }); // from the keyboard
  addEventListener("blur", end);
  return el;
}
