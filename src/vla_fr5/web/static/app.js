import { h, mark, rich, fixed, signed, get, post, panel, holdButton, stepButton } from "./util.js";
import { Stage } from "./arms.js";
import { lineChart, legend, targetChart } from "./charts.js";
import { lookPage, trialsPage, settingsPage } from "./pages.js";

const $ = (id) => document.getElementById(id);
const main = $("main");
export const app = { state: null, run: null, panel: null, draw: () => {}, refresh };
let page = {}; // what is on the screen now: may have live(), event(), done(), leave()

// --- what the program sends -----------------------------------------------------------------------

function listen() {
  const source = new EventSource("/events");
  let last = Date.now(), told = 0;
  source.onmessage = (e) => {
    last = Date.now();
    if (last - told > 400) { told = last; post("/api/alive").catch(() => {}); } // a frozen page is silent
    if (!$("lost").hidden) { $("lost").hidden = true; refresh(); }
    receive(JSON.parse(e.data));
  };
  setInterval(() => { if (Date.now() - last > 3500) $("lost").hidden = false; }, 500);
}

function receive(m) {
  if (m.test !== undefined) {
    app.run = m.test && { test: m.test, id: m.run, dry: m.dry, log: [], results: new Map(), now: null, live: {}, pictures: {}, done: null };
    if (app.run && route()[0] === "test" && route()[1] === m.test) show();
    refresh();
  }
  const run = app.run;
  if (m.panel) { app.panel = m.panel; practice.update(); }
  if (!run) return;
  for (const e of m.events || []) {
    if (e.type === "say") run.log.push(e.text);
    else if (e.type === "result") run.results.set(e.name, e);
    else if (e.type === "now") run.now = e;
    else if (e.type === "done") { run.done = e; setTimeout(refresh, 700); }
    page.event?.(e, run);
  }
  if (m.live) { run.live = m.live; page.live?.(run); }
  if (m.pictures) { run.pictures = m.pictures; page.pictures?.(run); }
  if (m.events) chrome();
}

async function refresh() {
  try { app.state = await get("/api/state"); } catch (e) {
    // Without a connection, the red box at the bottom says so. Anything else has to be read here.
    if (!(e instanceof TypeError) && !running()) main.replaceChildren(h("div", { class: "sheet" }, h("h1", {}, "The program cannot show its state"), h("p", { class: "notice bad" }, rich(e.message)), h("p", {}, "Correct this, then reload the page.")));
    return;
  }
  practice.build();
  chrome();
  if (page.stale) show();
}

// --- frame ----------------------------------------------------------------------------------------

const running = () => app.run && !app.run.done;

function chrome() {
  const s = app.state;
  if (!s) return;
  const mode = $("mode");
  const real = s.tests.some((t) => t.moves && !t.locked);
  mode.className = s.practice ? "practice" : s.motion && real ? "motion" : "reads";
  mode.textContent = s.practice ? "Practice. Nothing real is connected."
    : s.motion && real ? "The FR5 can move while the pedal is held. A second person holds its emergency stop."
      : "Real robots. No test can move the FR5, but some make the UR3 loose.";
  $("stop").disabled = !running();
  const [kind, name] = route();
  const nav = $("path"), at = nav.scrollTop;
  const link = (href, state, text, here, live) => h("a", { href, "aria-current": here ? "page" : null }, state && mark(state), text, live && h("span", { class: "running" }, "running"));
  const parts = [h("h2", {}, "Start"), link("#/", "page", "Overview", kind === "")];
  if (!s.practice) parts.push(link("#/settings", s.parts.some((p) => urgent(p)) ? "todo" : "ok", "Settings", kind === "settings"));
  let group = "";
  for (const t of s.tests) {
    if (t.group !== group) { group = t.group; parts.push(h("h2", {}, group)); }
    parts.push(link(`#/test/${t.name}`, stateOf(t), t.title, kind === "test" && name === t.name, running() && app.run.test === t.name));
    if (t.name === "record") parts.push(link("#/look", "page", "Look at recordings", kind === "look"));
    if (t.name === "trials") parts.push(link("#/trials", "page", "Compare models", kind === "trials"));
  }
  nav.replaceChildren(...parts);
  nav.scrollTop = at;
  // Not beside a checklist: there is nothing to do with the arms, and it would hide the button. A
  // single point is no checklist. It stands beside something that has to be done.
  const checks = running() && kind === "test" && app.run.test === name && app.run.now?.checks.length > 1;
  $("practice").hidden = !(s.practice && kind === "test") || Boolean(checks);
}

export function stateOf(t) {
  if (t.last && t.last.old) return "old";
  if (t.last && t.last.status !== "fail" && t.last.missing) return "part";
  if (t.last) return t.last.status;
  return t.locked ? "lock" : "todo";
}

const route = () => location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);

export function show() {
  page.leave?.();
  page = {};
  if (!app.state) return;
  if (app.state.problem) { main.replaceChildren(h("div", { class: "sheet" }, h("h1", {}, "The settings have a mistake"), h("p", { class: "notice bad" }, app.state.problem), h("p", {}, "Correct the file config/local.yaml, then reload this page."))); return chrome(); }
  const [kind, name, more] = route();
  page = kind === "test" ? testPage(name) : kind === "look" ? lookPage(main, name, more) : kind === "trials" ? trialsPage(main) : kind === "settings" ? settingsPage(main) : overview();
  chrome();
}

// What has to be entered before the first test. The other missing parts have their own place later.
const urgent = (p) => p.level === "missing" && !["Calibration", "Table"].includes(p.name);

const ago = (time) => new Date(time).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

// --- overview -------------------------------------------------------------------------------------

function overview() {
  const s = app.state, next = s.tests.find((t) => t.name === s.next);
  const missing = s.parts.find((p) => urgent(p));
  const lead = missing
    ? h("div", { class: "lead" }, h("h1", {}, "First enter your settings"), h("p", {}, rich(`${missing.name}: ${missing.text}. ${missing.todo}.`)), h("div", {}, h("a", { href: "#/settings" }, "Open the settings")))
    : next
      ? h("div", { class: "lead" }, h("h1", {}, `Next: ${next.title}`), h("p", {}, next.text), next.locked && h("p", { class: "notice" }, rich(next.locked)),
        h("div", {}, h("button", { class: "main", type: "button", onclick: () => { location.hash = `#/test/${next.name}`; } }, `Open ${next.title}`)))
      : h("div", { class: "lead" }, h("h1", {}, "Every test is passed"), h("p", {}, "You can record demonstrations now."), h("div", {}, h("button", { class: "main", type: "button", onclick: () => { location.hash = "#/test/record"; } }, "Record")));
  const words = { ok: "ok", missing: "fail", "stand-in": "warn", locked: "lock" };
  main.replaceChildren(
    lead,
    s.note ? h("p", { class: "notice bad" }, s.note) : "",
    s.parts.length ? h("section", { class: "sheet" }, h("h2", {}, "What is set up"), h("ul", { class: "results" }, s.parts.map((p) => h("li", {}, mark(words[p.level]), h("b", {}, p.name), h("span", {}, p.level === "stand-in" ? "only a stand-in" : p.text, p.todo && h("span", { class: "quiet" }, rich(`. ${p.todo}`))))))) : "",
    h("section", { class: "sheet" }, h("h2", {}, "All tests, in the order of a first setup"),
      h("ul", { class: "results" }, s.tests.map((t) => h("li", {}, mark(stateOf(t)), h("a", { href: `#/test/${t.name}` }, t.title),
        h("span", {}, t.last ? `${t.last.summary} ` : h("span", { class: "quiet" }, t.text), t.last?.missing && !t.last.old && `${capital(t.last.missing)}. `, t.last && h("span", { class: "quiet small" }, ago(t.last.time), t.last.old && ", with other settings")))))),
  );
  return { stale: true };
}

// --- a test ---------------------------------------------------------------------------------------

function testPage(name) {
  const t = app.state.tests.find((x) => x.name === name);
  if (!t) { location.hash = "#/"; return {}; }
  const run = app.run && app.run.test === name ? app.run : null;
  const moves = t.moves ? h("p", { class: "moves fr5" }, app.state.practice ? `The practice ${t.moves} moves in this test.` : `The ${t.moves} moves in this test.`) : t.loose ? h("p", { class: "moves ur3" }, "The UR3 becomes loose in this test. Hold it. The FR5 does not move.") : h("p", { class: "moves quiet" }, "Nothing moves by itself in this test.");
  const head = h("div", { class: "lead" }, h("h1", {}, t.title), h("p", {}, t.text), moves);
  if (run && !run.done) return runView(t, run);
  const parts = [head];
  if (run) parts.push(doneView(t, run));
  parts.push(startView(t, run));
  if (!run && t.last) parts.push(h("section", { class: "sheet" }, h("h2", {}, `Last result, ${ago(t.last.time)}`), t.last.old && h("p", { class: "notice" }, "The settings have changed since then. Do it again."), h("p", {}, t.last.summary), t.last.missing && !t.last.old && h("p", { class: "notice" }, `${capital(t.last.missing)}. Do it again for this.`), resultList(t.last.results)));
  main.replaceChildren(...parts);
  return { stale: !run };
}

function startView(t, run) {
  const s = app.state, errors = h("p", { class: "notice bad", hidden: true });
  const first = t.first_do, before = first && s.tests.find((x) => x.name === first.test);
  const inputs = t.fields.map((f) => field(f, t));
  const busy = running() && app.run.test !== t.name;
  const button = h("button", { class: "main", type: "submit", disabled: Boolean(t.locked && !t.fields.some((f) => f.name === "dry")) || busy }, run ? "Do it again" : t.button);
  const form = h("form", { class: "fields", onsubmit: async (e) => {
    e.preventDefault();
    errors.hidden = true; button.disabled = true;
    try { await post("/api/start", { test: t.name, params: Object.fromEntries(inputs.map((i) => [i.name, i.value()])) }); }
    catch (x) { errors.textContent = x.message; errors.hidden = false; button.disabled = false; }
  } }, inputs.map((i) => i.el), button);
  return h("section", { class: "sheet" },
    t.locked && h("p", { class: "notice" }, rich(t.locked), t.fields.some((f) => f.name === "dry") && " A dry run is possible."),
    first && h("p", { class: "notice" }, s.practice ? `With real robots: ${first.text} ` : `${capital(first.text)} `, before && before !== t && h("a", { href: `#/test/${before.name}` }, `Open ${before.title}`)),
    busy && h("p", { class: "notice" }, "Another test is running. End it first."),
    form, errors);
}

const capital = (text) => text[0].toUpperCase() + text.slice(1);
const remembered = {};
function field(f, t) {
  const key = `${t.name}.${f.name}`, before = remembered[key] ?? f.default;
  const keep = (v) => { remembered[key] = v; return v; };
  let input;
  if (f.kind === "check") {
    input = h("input", { type: "checkbox", checked: Boolean(before) });
    return { name: f.name, el: h("label", { class: "tick" }, input, f.label), value: () => keep(input.checked) };
  }
  if (f.kind === "choice") input = h("select", {}, f.options.map((o) => h("option", { value: String(o.value), selected: String(o.value) === String(before) }, o.label)));
  else if (f.kind === "number") input = h("input", { type: "number", min: String(f.min), max: String(f.max), step: "any", value: String(before) });
  else if (f.kind === "recording") {
    const names = app.state.recordings.map((r) => r.name);
    input = h("select", {}, f.optional && h("option", { value: "" }, f.empty || "–"), !names.length && !f.optional && h("option", { value: "" }, "no recording yet"), names.map((n) => h("option", { value: n, selected: n === before }, n)));
  } else input = h("input", { type: f.kind === "episode" ? "number" : "text", min: f.kind === "episode" ? "0" : null, value: String(before ?? (f.kind === "episode" ? 0 : "")), placeholder: f.placeholder || (f.kind === "new_recording" ? "for example cube" : f.kind === "new_results" ? "for example pi05-a" : null), size: "18" });
  return { name: f.name, el: h("label", {}, f.unit ? `${f.label} (${f.unit})` : f.label, input), value: () => keep(input.value) };
}
export const remember = (test, values) => { for (const [k, v] of Object.entries(values)) remembered[`${test}.${k}`] = v; };

const resultList = (results) => h("ul", { class: "results" }, results.map((r) => h("li", {}, mark(r.status), h("b", {}, capital(r.name)), h("span", {}, rich(r.text)))));

const STATES = { IDLE: "Waits for the pedal", FOLLOWING: "Follows", STOPPING: "Stops", FAULT: "Fault" };

function runView(t, run) {
  const canvas = h("canvas", { "aria-label": "Drawing of the arms" }), stage = new Stage(canvas);
  const now = h("div", { class: "now", "aria-live": "assertive" }), status = h("div", { class: "status" });
  const why = h("p", { class: "notice", hidden: true }), bar = h("progress", { hidden: true, max: "1" });
  const joints = h("div", {}), under = h("div", { class: "under" }), beside = h("div", { class: "sheet", hidden: true }), views = h("div", { class: "views" }), results = h("section", { class: "sheet tight", hidden: true });
  const ur3Key = h("span", { class: "key", style: { "--c": "var(--ur3)" } }, "UR3"), fr5Key = h("span", { class: "key", style: { "--c": "var(--fr5)" } }, "FR5");
  const ghost = h("span", { class: "key", hidden: true, style: { "--c": "var(--ur3)", "--o": 0.35 } }, "where the FR5 should be");
  const log = h("pre", {}), box = h("div", { class: "stage", hidden: true }, canvas, h("div", { class: "legend" }, ur3Key, fr5Key, ghost));
  const steps = h("ol", { class: "steps", hidden: true });
  const dry = ["rehearsal", "dry_run"].includes(t.name) || run.dry;
  const pedal = !app.state.practice && app.state.config.screen_pedal && dry
    ? h("div", { class: "row" }, holdButton({ id: "screen-pedal" }, "Hold: pedal for dry runs", "pedal"), h("span", { class: "quiet small" }, "It can never move the real FR5.")) : null;
  main.replaceChildren(
    h("div", { class: "run" }, h("div", { class: "column" }, h("div", { class: "sheet" }, h("p", { class: "quiet small" }, t.title), steps, now, pedal || "", bar, status, why), joints, results), h("div", { class: "column" }, beside, box, under, views)),
    h("details", {}, h("summary", { class: "quiet" }, "Details"), log));

  let buttons = [], asked = "", settled = 0;
  const instruct = () => {
    const n = run.now;
    if (!n) { now.replaceChildren(h("h2", {}, "Starting"), h("p", { class: "quiet" }, "This can take some seconds.")); return; }
    const ticks = n.checks.map((text) => ({ box: h("input", { type: "checkbox", onchange: update }), text }));
    buttons = Object.entries(n.buttons).map(([key, label], i) => h("button", { type: "button", class: i === 0 && key !== "skip" ? "main" : "", onclick: () => press(n, key, ticks) }, label, h("kbd", {}, i + 1)));
    // A new question takes no answer at first, as in the program: a double click must not answer it.
    const question = JSON.stringify([n.title, n.buttons, n.checks]);
    if (question !== asked) { asked = question; settled = Date.now() + SETTLE_MS; }
    if (settled > Date.now()) setTimeout(() => { if (run.now === n) update(); }, settled - Date.now() + 10);
    function update() { const all = ticks.every((x) => x.box.checked), early = Date.now() < settled; buttons.forEach((b, i) => { b.disabled = early || (i === 0 && ticks.length > 0 && !all); }); }
    main.classList.toggle("asks", ticks.length > 1);
    now.replaceChildren(h("h2", {}, n.title), n.text && h("p", { class: n.text.includes("\n") ? "notice" : "" }, n.text),
      ticks.length ? h("ol", {}, ticks.map((x) => h("li", {}, h("label", { class: "tick" }, x.box, x.text)))) : "", h("div", { class: "buttons" }, buttons));
    update();
  };
  const press = (n, key, ticks) => {
    buttons.forEach((b) => { b.disabled = true; });
    post("/api/press", { run: run.id, id: n.id, key, checked: ticks.filter((x) => x.box.checked).length }).catch(() => {});
    setTimeout(() => { if (run.now === n && !run.done) instruct(); }, 2500); // it was not taken
  };
  const list = () => { results.hidden = !run.results.size; results.replaceChildren(h("h2", {}, "Results so far"), resultList([...run.results.values()])); };
  const pictures = new Pictures(views, t.name === "replay");
  const live = () => {
    const v = run.live;
    const guide = v.guide, alone = guide && guide.stage !== "compare" ? guide.stage : null;
    if (v.fr5 || v.ur3 || guide?.goal) {
      box.hidden = false; stage.show(v);
      ur3Key.hidden = !v.ur3 || alone === "fr5"; fr5Key.hidden = !v.fr5 || alone === "ur3";
      ghost.hidden = guide ? !guide.goal : !(v.target || v.follow);
      ghost.textContent = alone ? `how the ${alone.toUpperCase()} should stand` : guide ? "how the FR5 should look" : "where the FR5 should be";
      ghost.style.setProperty("--c", `var(--${alone || (guide ? "fr5" : "ur3")})`);
    }
    steps.hidden = !guide;
    if (guide) steps.replaceChildren(...stages(guide));
    const words = [];
    if (v.state) words.push(h("b", { class: v.state === "FOLLOWING" ? "on" : v.again ? "far" : "" }, v.again ? "Release the pedal, then hold it again" : STATES[v.state]));
    if (v.hold != null) words.push(h("span", { class: v.hold ? "on" : "" }, v.hold ? "Pedal held" : "Pedal released"));
    if (v.gripper != null) words.push(h("span", {}, `Gripper ${Math.round(v.gripper * 100)}% open`));
    if (v.steps) words.push(h("span", {}, `${v.steps} steps, ${v.dropped} pictures dropped`));
    if (v.saving) words.push(h("span", {}, "Saving"));
    if (v.start) words.push(h("span", { class: v.start.includes("OK") ? "near" : "far" }, v.start));
    if (v.late > 3) words.push(h("span", { class: "quiet" }, `${v.late} late cycles`));
    for (const [arm, a] of Object.entries(v.arms || {})) if (a.problem || !guide) words.push(h("span", { class: a.problem ? "far" : "" }, `${arm.toUpperCase()}: ${a.problem || `${a.rate} readings a second`}`));
    status.replaceChildren(...words);
    why.hidden = !v.why; why.textContent = (v.why || "") + (v.apart && v.ur3 && app.state.practice ? ' In practice, press "Same pose as FR5" at the bottom.' : "");
    bar.hidden = v.progress == null; if (v.progress != null) bar.value = Math.min(1, v.progress / v.length);
    // The question is about these values, so they take the place of the picture.
    beside.hidden = !v.calibration;
    if (v.calibration) box.hidden = true;
    // Otherwise the table stands where it is seen without scrolling: under the picture, or on the
    // left if the picture needs the room, or the cameras do.
    const place = v.calibration ? beside : guide || views.childElementCount ? joints : under;
    for (const el of [joints, under, beside]) el.replaceChildren(...(el === place ? [jointTable(v)] : []));
    pictures.facts(v.cameras);
  };
  instruct(); list(); log.textContent = run.log.join("\n"); live(); pictures.update(run.pictures);
  return {
    keys: (e) => { const b = buttons[Number(e.key) - 1]; if (b && !b.disabled) b.click(); },
    live, pictures: () => pictures.update(run.pictures),
    event: (e) => {
      if (e.type === "now") instruct();
      if (e.type === "result") list();
      if (e.type === "say") log.textContent = run.log.join("\n");
      if (e.type === "done") show();
    },
    leave: () => { pictures.end(); pedal?.firstChild.hold(false); main.classList.remove("asks"); },
  };
}

const SETTLE_MS = 850; // a little longer than in the program, because the question needs time to get here

// Where the calibration is now. Three or four poses, and three things to do in each.
const STAGES = [["ur3", "UR3"], ["fr5", "FR5"], ["compare", "Compare"]];
function stages(g) {
  const at = STAGES.findIndex(([name]) => name === g.stage);
  return Array.from({ length: g.poses }, (_, i) => h("li", {}, i + 1 < g.pose && mark("ok"), `Pose ${i + 1}`,
    i + 1 === g.pose && STAGES.map(([, label], k) => h("span", { class: k < at ? "done" : k === at ? "here" : "", "aria-current": k === at ? "step" : null }, label))));
}
const JOINT_NAMES = ["base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3"];

function jointTable(v) {
  if (v.calibration) return h("table", { class: "joints" }, h("tr", {}, ["Joint", "Sign", "Offset", "Poses agreed within"].map((x) => h("th", {}, x))), v.calibration.sign.map((s, i) => h("tr", {}, h("td", {}, `J${i + 1}`), h("td", { class: s < 0 ? "far" : "" }, s > 0 ? "+1" : "−1"), h("td", { class: v.calibration.offset_deg[i] ? "far" : "" }, `${fixed(v.calibration.offset_deg[i])}°`), h("td", {}, `${fixed(v.calibration.leftover_deg[i])}°`))));
  if (v.guide) {
    const g = v.guide, q = v[g.stage];
    if (!g.turn || !q) return "";
    return h("table", { class: "joints" }, h("tr", {}, h("th", {}, "Joint"), h("th", { class: "n" }, `${g.stage.toUpperCase()} now`), h("th", { class: "n" }, "Goal"), h("th", { class: "n" }, "Still to turn")),
      q.map((x, i) => { const near = Math.abs(g.turn[i]) <= g.close; return h("tr", { class: g.joint === i ? "here" : "" }, h("td", {}, `J${i + 1} `, h("span", { class: "quiet small" }, JOINT_NAMES[i])), h("td", { class: "n" }, `${fixed(x)}°`), h("td", { class: "n" }, `${fixed(g.goal[i], 0)}°`), h("td", { class: `n ${near ? "near" : "far"}` }, near ? "good" : `${signed(g.turn[i], 0)}°`)); }));
  }
  if (!v.fr5 && !v.ur3) return "";
  const c = app.state.config, turn = v.turn || (v.target && v.fr5 ? v.target.map((x, i) => x - v.fr5[i]) : null);
  const allowed = v.allowed ?? c.tolerance;
  return h("table", { class: "joints" }, h("tr", {}, h("th", {}, "Joint"), v.ur3 && h("th", { class: "n" }, "UR3"), v.fr5 && h("th", { class: "n" }, "FR5"), turn && h("th", { class: "n" }, "FR5 should turn"), v.fr5 && h("th", {}, "Inside its limits")),
    (v.fr5 || v.ur3).map((_, i) => h("tr", {}, h("td", {}, h(v.marked && v.marked.joint === i ? "b" : "span", {}, `J${i + 1}`)), v.ur3 && h("td", { class: "n" }, `${fixed(v.ur3[i])}°`), v.fr5 && h("td", { class: "n" }, `${fixed(v.fr5[i])}°`),
      turn && h("td", { class: `n ${Math.abs(turn[i]) <= allowed ? "near" : "far"}` }, `${signed(turn[i])}°`),
      v.fr5 && h("td", {}, h("div", { class: "meter" }, h("i", { style: { "--c": "var(--fr5)", left: `${Math.min(100, Math.max(0, ((v.fr5[i] - c.low[i]) / (c.high[i] - c.low[i])) * 100))}%` } }))))));
}

// Camera pictures. The next one is only asked for when the last one has arrived.
class Pictures {
  constructor(root) { this.root = root; this.views = new Map(); this.over = false; this.share = 0.5; }
  end() { this.over = true; }
  update(numbers) {
    const names = Object.keys(numbers || {}).filter((n) => !n.startsWith("before "));
    for (const name of names) {
      if (!this.views.has(name)) this.add(name, `before ${name}` in numbers);
      const v = this.views.get(name);
      v.wanted = numbers[name];
      if (v.before && !v.before.src) v.before.src = `/picture?name=${encodeURIComponent(`before ${name}`)}`;
      this.load(name, v);
    }
  }
  add(name, compare) {
    const img = h("img", { alt: `Picture of ${name}` }), before = compare ? h("img", { alt: "The saved picture", class: "before" }) : null;
    if (before) before.style.opacity = this.share;
    const text = h("span", { class: "quiet small" });
    const slide = before && h("label", { class: "small" }, "Now / saved", h("input", { type: "range", min: "0", max: "1", step: "0.01", value: String(this.share), oninput: (e) => { before.style.opacity = e.target.value; } }));
    const label = name.startsWith("recorded ") ? `${name.slice(9)}, in the recording` : name;
    this.views.set(name, { img, before, text, shown: 0, wanted: 0, busy: false });
    this.root.append(h("div", { class: "view" }, h("h3", {}, label), h("div", { class: "frame" }, img, before || ""), text, slide || ""));
  }
  load(name, v) {
    if (v.busy || this.over || v.shown === v.wanted) return;
    v.busy = true;
    const number = v.wanted, again = () => { v.busy = false; v.shown = number; this.load(name, v); };
    v.img.onload = again; v.img.onerror = () => setTimeout(again, 300);
    v.img.src = `/picture?name=${encodeURIComponent(name)}&n=${number}`;
  }
  facts(facts) {
    for (const [name, f] of Object.entries(facts || {})) {
      const v = this.views.get(name);
      if (v) v.text.textContent = `Brightness ${Math.round(f.bright * 100)}%` + (f.shift ? `. Moved by ${fixed(Math.hypot(...f.shift), 0)} pixels` : f.shift === null && v.before ? ". Too different to measure" : "");
    }
  }
}

// --- results of a test ----------------------------------------------------------------------------

const TITLES = { ok: "Passed", warn: "Passed, but look at the warnings", fail: "Not passed", skip: "Not counted" };

function doneView(t, run) {
  const d = run.done, data = d.data || {}, next = app.state.tests.find((x) => x.name === app.state.next);
  const links = [];
  if (data.folder) links.push(h("a", { href: `#/look/${encodeURIComponent(data.folder)}` }, "Look at this recording"));
  if (data.results) links.push(h("a", { href: "#/trials" }, "Compare models"));
  if (next && next.name !== t.name && d.status !== "fail") links.push(h("a", { href: `#/test/${next.name}` }, `Next: ${next.title}`));
  return h("section", { class: "sheet" },
    h("div", { class: "verdict" }, mark(d.status), h("div", {}, h("h2", {}, TITLES[d.status]), h("p", { class: "notice-less", style: { "white-space": "pre-line" } }, d.summary))),
    links.length ? h("div", { class: "row" }, links) : "",
    run.results.size ? resultList([...run.results.values()]) : "", curves(data),
    run.log.length ? h("details", {}, h("summary", { class: "quiet" }, "Details"), h("pre", {}, run.log.join("\n"))) : "");
}

const JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6"];

function curves(d) {
  const out = [];
  if (d.curve?.t?.length) out.push(legend([["Command", "--ur3"], ["FR5", "--fr5"]]), h("div", { class: "charts" }, lineChart({ title: `J${d.curve.joint}`, unit: "degrees, over seconds", height: 230, wide: true, digits: 2, series: [{ name: "command", colour: "--ur3", t: d.curve.t, y: d.curve.command }, { name: "FR5", colour: "--fr5", t: d.curve.t, y: d.curve.measured }] })));
  if (d.poses && Object.keys(d.poses).length) out.push(h("p", { class: "quiet" }, "Each dot is one arrival of the flange, seen from above. The dashed circle holds nearly all of them (ISO 9283). It is what the FR5's own sensors say, so play in the gears and a bent table do not show."), h("div", { class: "row" }, Object.entries(d.poses).map(([name, p]) => targetChart(`Pose ${name}`, p))));
  if (d.late_ms?.length) out.push(h("div", { class: "charts" }, lineChart({ title: "Delay of each command", unit: "ms, over the whole run", height: 200, wide: true, low: 0, digits: 2, series: [{ name: "delay", colour: "--fr5", t: d.late_ms.map((_, i) => i), y: d.late_ms }] })));
  if (d.runs?.length) out.push(legend([["Recording", "--ur3"], ["Repetitions", "--fr5"]]), h("div", { class: "charts" }, JOINTS.map((j, i) => lineChart({ title: j, unit: "degrees, over seconds", series: [...d.runs.map((r, k) => ({ name: `repetition ${k + 1}`, colour: "--fr5", t: d.t, y: r[i], thin: true })), { name: "recording", colour: "--ur3", t: d.t, y: d.recorded[i], thin: true }] })),
    d.apart_mm && lineChart({ title: "How far apart the repetitions are", unit: "mm, over seconds", low: 0, digits: 2, least: 0.5, series: [{ name: "apart", colour: "--fr5", t: d.t, y: d.apart_mm }] })));
  if (d.curves?.length) out.push(answers(d.curves));
  return out;
}

function answers(all) {
  const charts = h("div", { class: "charts" });
  const draw = (i) => { const c = all[i]; charts.replaceChildren(...[...JOINTS, "Gripper"].map((j, k) => lineChart({ title: j, unit: k < 6 ? "degrees, over seconds" : "1 is open", low: k < 6 ? undefined : 0, high: k < 6 ? undefined : 1, series: [{ name: "recording", colour: "--fr5", t: c.t, y: c.recorded[k] }, { name: "model", colour: "--ur3", t: c.t, y: c.model[k] }] }))); };
  const pick = h("select", { onchange: (e) => draw(Number(e.target.value)) }, all.map((c, i) => h("option", { value: String(i) }, `Episode ${c.episode}, at ${fixed(c.at_s)} s, answered in ${fixed(c.delay_ms, 0)} ms`)));
  draw(0);
  return [h("div", { class: "row" }, h("label", {}, "Moment", pick), legend([["Model", "--ur3"], ["Recording", "--fr5"]])), charts];
}

// --- practice arms --------------------------------------------------------------------------------

const practice = {
  sliders: {}, toggles: {}, built: false, dragging: null,
  build() {
    if (!app.state?.practice || !app.state.config || this.built) return;
    this.built = true;
    const slider = (arm, j) => {
      const out = h("output", {}), input = h("input", { type: "range", min: "-180", max: "180", step: "0.5", "aria-label": `${arm} joint ${j}` });
      input.addEventListener("input", () => { this.dragging = [`${arm}_${j}`, Date.now()]; out.textContent = `${fixed(+input.value, 0)}°`; panel({ [`${arm}_${j}`]: +input.value }); });
      this.sliders[`${arm}_${j}`] = [input, out];
      // One pixel of the slider is some degrees. These two are for the exact position.
      const turn = (deg) => stepButton({ "aria-label": `${arm} joint ${j} by ${deg} degrees` }, deg < 0 ? "−" : "+", () => { input.value = +input.value + deg; input.dispatchEvent(new Event("input")); });
      return h("div", { class: "slider" }, h("span", {}, `J${j}`), turn(-5), input, turn(5), out);
    };
    const toggle = (name, label, on = 1) => { const b = h("button", { type: "button", "aria-pressed": "false", onclick: () => panel({ [name]: b.getAttribute("aria-pressed") === "true" ? 1 - on : on }) }, label); this.toggles[name] = [b, on]; return b; };
    const copy = (from, to) => () => panel(Object.fromEntries([1, 2, 3, 4, 5, 6].map((j) => [`${to}_${j}`, app.panel[`${from}_${j}`]])));
    this.pedal = holdButton({ class: "pedal" }, ["Hold: pedal ", h("kbd", {}, "P")], "pedal");
    const latch = h("button", { type: "button", "aria-pressed": "false", onclick: () => { const on = latch.getAttribute("aria-pressed") !== "true"; latch.setAttribute("aria-pressed", String(on)); panel({ pedal: on ? 1 : 0 }); } }, "Keep it held");
    this.latch = latch;
    const cameras = app.state.config.cameras;
    $("practice").replaceChildren(
      h("div", { class: "arms" },
        h("div", { class: "ur3" }, h("div", { class: "row small" }, h("b", {}, "UR3"), toggle("wave", "Move by itself"), h("button", { type: "button", onclick: copy("fr5", "ur3") }, "Same pose as FR5"), toggle("ur3_stop", "Emergency stop"), toggle("ur3_cable", "Pull cable", 0)), h("div", { class: "sliders" }, [1, 2, 3, 4, 5, 6].map((j) => slider("ur3", j)))),
        h("div", { class: "fr5" }, h("div", { class: "row small" }, h("b", {}, "FR5"), h("button", { type: "button", onclick: copy("ur3", "fr5") }, "Same pose as UR3"), toggle("fr5_stop", "Emergency stop"), toggle("fr5_cable", "Pull cable", 0)), h("div", { class: "sliders" }, [1, 2, 3, 4, 5, 6].map((j) => slider("fr5", j)))),
        h("div", { class: "side" }, this.pedal, h("div", { class: "row" }, latch, toggle("pedal_cable", "Unplug it", 0)), h("div", { class: "row" }, holdButton({}, "Gripper", "squeeze"), h("select", { "aria-label": "Cover a camera", onchange: (e) => panel({ covered: +e.target.value }) }, h("option", { value: "0" }, "Cover no camera"), cameras.map((c, i) => h("option", { value: String(i + 1) }, `Cover ${c}`)))))));
    // The rest of the page has to know how much room is left above it.
    new ResizeObserver(() => document.documentElement.style.setProperty("--panel", `${$("practice").offsetHeight}px`)).observe($("practice"));
    this.update();
  },
  update() {
    if (!this.built || !app.panel) return;
    for (const [name, [input, out]] of Object.entries(this.sliders)) {
      if (this.dragging && this.dragging[0] === name && Date.now() - this.dragging[1] < 400) continue;
      input.value = app.panel[name]; out.textContent = `${fixed(app.panel[name], 0)}°`;
    }
    for (const [name, [b, on]] of Object.entries(this.toggles)) b.setAttribute("aria-pressed", String(app.panel[name] === on));
    if (!app.panel.pedal) this.latch.setAttribute("aria-pressed", "false");
    if (page.idle) page.idle();
  },
};

// --- keys -----------------------------------------------------------------------------------------

const typing = (e) => e.target.closest("input:not([type=range]):not([type=checkbox]), textarea, select");
addEventListener("keydown", (e) => {
  if (e.key === "Escape") return stop();
  if (typing(e) || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key.toLowerCase() === "p") (practice.pedal || $("screen-pedal"))?.hold(true);
  if (/^[1-9]$/.test(e.key)) page.keys?.(e);
});
addEventListener("keyup", (e) => { if (e.key.toLowerCase() === "p") (practice.pedal || $("screen-pedal"))?.hold(false); });
const stop = () => { if (running()) post("/api/stop").catch(() => {}); };
$("stop").addEventListener("click", stop);
// A page that stays empty, or stops half-way, would hide what is wrong. What is there stays there.
const broken = (e) => {
  const text = String(e.reason || e.message || e);
  if (text.includes("ResizeObserver") || $("broken")) return;
  $("top").append(h("p", { id: "broken", class: "notice bad", role: "alert" }, `Release the pedal. This page has a fault, so it may not show everything. Load it again. If that does not help, tell whoever maintains this program: ${text}`));
};
addEventListener("error", broken);
addEventListener("unhandledrejection", broken);
addEventListener("hashchange", () => { show(); main.focus({ preventScroll: true }); scrollTo(0, 0); });

await refresh();
show();
listen();
