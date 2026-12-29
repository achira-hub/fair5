// Looking at recordings, comparing models, and the settings.
import { h, mark, get, post, fixed } from "./util.js";
import { lineChart, legend } from "./charts.js";
import { Stage } from "./arms.js";
import { app, remember, show } from "./app.js";

const fail = (e) => h("p", { class: "notice bad" }, e.message);

// --- recordings -----------------------------------------------------------------------------------

export function lookPage(main, name, number) {
  const names = app.state.recordings;
  const pick = h("div", { class: "row" }, names.map((r) => h("button", { type: "button", class: r.name === name ? "main" : "", onclick: () => { location.hash = `#/look/${encodeURIComponent(r.name)}`; } }, `${r.name} `, h("span", { class: "small" }, `${r.episodes} episodes`, r.practice ? ", practice" : ""))));
  const body = h("div", {});
  main.replaceChildren(h("div", { class: "lead" }, h("h1", {}, "Look at recordings"), h("p", {}, "Watch what a model will learn from. The videos and the curves run together. Leave out every episode that you would not want to see repeated.")),
    names.length ? pick : h("div", { class: "sheet" }, h("p", {}, "There is no recording yet."), h("div", {}, h("a", { href: "#/test/test_recording" }, "Make a test recording"))), body);
  if (!name) return {};
  let over = false, player = null;
  body.replaceChildren(h("p", { class: "quiet" }, "Reading and checking every episode. A long recording takes a minute."));
  get(`/api/recording?name=${encodeURIComponent(name)}`).then((r) => {
    if (over) return;
    const list = h("ol", { class: "episodes" }), view = h("div", { class: "sheet" }), advice = h("section", { class: "sheet" });
    const bad = () => r.episodes.filter((e) => e.out || e.errors.length).map((e) => e.number);
    const summary = () => {
      const out = bad(), broken = r.episodes.filter((e) => e.errors.length).length;
      advice.replaceChildren(h("h2", {}, broken ? `${broken} of ${r.episodes.length} episodes have errors` : `All ${r.episodes.length} episodes can be used`),
        h("p", {}, "To train with it, copy it to the GPU computer and give this command there:"), h("pre", {}, `./vla train pi05 recordings/${name}${out.length ? ` --exclude ${out.join(" ")}` : ""}`));
    };
    const rows = () => list.replaceChildren(...r.episodes.map((e) => h("li", {}, h("button", { type: "button", "aria-current": e.number === now ? "true" : null, onclick: () => open(e.number) }, mark(e.errors.length ? "fail" : e.warnings.length ? "warn" : "ok"), h("span", { class: e.out ? "out" : "" }, `Episode ${e.number}`), h("span", { class: "quiet small" }, `${fixed(e.seconds, 0)} s`)))));
    let now = null;
    const open = async (n) => {
      now = n; rows(); player?.end();
      history.replaceState(null, "", `#/look/${encodeURIComponent(name)}/${n}`);
      view.replaceChildren(h("p", { class: "quiet" }, "Reading"));
      try {
        const data = await get(`/api/episode?name=${encodeURIComponent(name)}&episode=${n}`);
        if (over || now !== n) return;
        const e = r.episodes.find((x) => x.number === n);
        player = new Player(view, name, data, e, async (out) => { await post("/api/leave_out", { name, episode: n, out }); e.out = out; rows(); summary(); });
      } catch (x) { view.replaceChildren(fail(x)); }
    };
    body.replaceChildren(h("div", { class: "look" }, list, h("div", { class: "lead", style: { gap: "1.4rem" } }, view, advice)));
    summary();
    const wanted = r.episodes.find((e) => e.number === Number(number)) || r.episodes[0];
    open(wanted.number);
  }).catch((e) => { if (!over) body.replaceChildren(fail(e)); });
  return { leave: () => { over = true; player?.end(); } };
}

class Player {
  constructor(root, name, data, episode, leave) {
    this.data = data; this.t = 0; this.length = data.t.at(-1); this.over = false; this.playing = false;
    this.videos = Object.entries(data.videos).map(([camera, v]) => {
      const el = h("video", { muted: true, playsinline: true, preload: "auto", src: `/video?name=${encodeURIComponent(name)}&episode=${data.number}&camera=${encodeURIComponent(camera)}` });
      el.muted = true;
      el.addEventListener("loadedmetadata", () => { el.currentTime = v.start + this.t; });
      return { el, start: v.start, camera };
    });
    const seek = (t) => this.seek(t);
    const series = (i) => [{ name: "command", colour: "--ur3", t: data.t, y: data.action[i] }, { name: "FR5", colour: "--fr5", t: data.t, y: data.state[i] }];
    this.charts = [0, 1, 2, 3, 4, 5].map((i) => lineChart({ title: `J${i + 1}`, unit: "degrees", series: series(i), onseek: seek }));
    this.charts.push(lineChart({ title: "Gripper", unit: "1 is open", series: series(6), low: 0, high: 1, onseek: seek }));
    this.charts.push(lineChart({ title: "Age of the pictures", unit: "ms", low: 0, digits: 0, onseek: seek, series: Object.entries(data.ages_ms).map(([n, y], i) => ({ name: n, colour: ["--third", "--ur3", "--fr5"][i % 3], t: data.t, y, thin: true })) }));
    const canvas = h("canvas", { "aria-label": "Drawing of the FR5" });
    this.stage = new Stage(canvas);
    this.button = h("button", { type: "button", class: "main", onclick: () => this.play(!this.playing) }, "Play");
    this.scrub = h("input", { type: "range", class: "scrub", min: "0", max: String(this.length), step: "0.01", value: "0", "aria-label": "Time", oninput: (e) => { this.play(false); seek(+e.target.value); } });
    this.clock = h("span", { class: "numbers" });
    const out = h("input", { type: "checkbox", checked: episode.out, onchange: () => leave(out.checked) });
    const good = !episode.errors.length;
    root.replaceChildren(
      h("div", { class: "lead" }, h("h2", {}, `Episode ${data.number}: ${data.task}`),
        [...episode.errors.map((x) => ["fail", x]), ...episode.warnings.map((x) => ["warn", x])].map(([s, x]) => h("p", { class: `notice ${s === "fail" ? "bad" : ""}` }, x)),
        good && !episode.warnings.length && h("p", { class: "quiet" }, `No fault found. The FR5 follows its command after ${fixed(episode.lag_ms, 0)} ms.`)),
      h("div", { class: "views" }, this.videos.map((v) => h("div", { class: "view" }, h("h3", {}, v.camera), h("div", { class: "frame" }, v.el))), h("div", { class: "view" }, h("h3", {}, "FR5 and its command"), h("div", { class: "stage" }, canvas))),
      h("div", { class: "row" }, this.button, this.scrub, this.clock),
      h("div", { class: "row" }, h("label", { class: "tick" }, out, "Leave this episode out of the training"),
        h("button", { type: "button", onclick: () => { remember("replay", { folder: name, episode: data.number }); location.hash = "#/test/replay"; } }, "Repeat it on the FR5")),
      legend([["Command (action)", "--ur3"], ["FR5 (state)", "--fr5"]]), h("div", { class: "charts" }, this.charts));
    this.seek(0);
  }
  play(on) {
    if (on === this.playing) return;
    this.playing = on; this.button.textContent = on ? "Pause" : "Play";
    if (!on) { this.videos.forEach((v) => v.el.pause()); return; }
    if (this.t > this.length - 0.1) this.seek(0);
    const began = performance.now() - this.t * 1000;
    this.videos.forEach((v) => v.el.play().catch(() => {}));
    const tick = () => {
      if (!this.playing || this.over) return;
      const t = (performance.now() - began) / 1000;
      if (t >= this.length) { this.play(false); this.seek(this.length); return; }
      for (const v of this.videos) if (Math.abs(v.el.currentTime - v.start - t) > 0.15 && !v.el.seeking) v.el.currentTime = v.start + t;
      this.at(t);
      requestAnimationFrame(tick);
    };
    tick();
  }
  seek(t) { for (const v of this.videos) if (v.el.readyState) v.el.currentTime = v.start + t; const was = this.playing; if (was) this.play(false); this.at(t); }
  at(t) {
    this.t = t; this.scrub.value = t; this.clock.textContent = `${fixed(t)} of ${fixed(this.length)} s`;
    this.charts.forEach((c) => c.cursor(t));
    const i = Math.min(this.data.t.length - 1, Math.round(t * this.data.fps)), q = (rows) => rows.slice(0, 6).map((r) => r[i]);
    this.stage.show({ fr5: q(this.data.state), target: q(this.data.action) });
  }
  end() { this.over = true; this.playing = false; this.videos.forEach((v) => { v.el.pause(); v.el.removeAttribute("src"); v.el.load(); }); }
}

// --- trials ---------------------------------------------------------------------------------------

export function trialsPage(main) {
  const body = h("div", { class: "sheet" }, h("p", { class: "quiet" }, "Reading"));
  main.replaceChildren(h("div", { class: "lead" }, h("h1", {}, "Compare models"), h("p", {}, "How often each model did the task on the robot. The bar is the range in which its true success rate lies, with 95% certainty. While two bars overlap widely, do more trials.")), body);
  get("/api/trials").then(({ groups, compared }) => {
    if (!groups.length) { body.replaceChildren(h("p", {}, "There are no trials yet."), h("div", {}, h("a", { href: "#/test/trials" }, "Do trials"))); return; }
    body.replaceChildren(
      h("table", {}, h("tr", {}, h("th", {}, "Model"), h("th", { class: "n" }, "Worked"), h("th", { style: { width: "55%" } }, "0% to 100%")),
        groups.map((g) => h("tr", {}, h("td", {}, h("b", {}, g.name)), h("td", { class: "n" }, `${g.good} of ${g.count}`, g.not_counted ? h("div", { class: "quiet small" }, `${g.not_counted} not counted`) : ""), h("td", {}, h("div", { class: "range", title: g.text }, h("i", { style: { left: `${g.low * 100}%`, width: `${(g.high - g.low) * 100}%` } }), h("b", { style: { left: `${g.share * 100}%` } })), h("span", { class: "quiet small" }, `${fixed(g.share * 100, 0)}%, true rate between ${fixed(g.low * 100, 0)}% and ${fixed(g.high * 100, 0)}%`))))),
      compared.length ? h("div", { class: "lead" }, compared.map((t) => h("p", { class: t.includes("WARNING") ? "notice bad" : "notice" }, t))) : "",
      ...groups.map((g) => h("details", {}, h("summary", {}, `Every trial of ${g.name}`), h("table", {}, h("tr", {}, ["Trial", "Task", "Worked", "Seconds", "Why it ended"].map((x) => h("th", {}, x))), g.trials.map((t) => h("tr", {}, h("td", {}, t.trial), h("td", {}, t.task), h("td", {}, t.success ? "yes" : "no"), h("td", {}, fixed(t.seconds)), h("td", { class: "quiet" }, t.ended)))))));
  }).catch((e) => body.replaceChildren(fail(e)));
  return {};
}

// --- settings -------------------------------------------------------------------------------------

export function settingsPage(main) {
  const body = h("form", { class: "sheet" }, h("p", { class: "quiet" }, "Reading"));
  main.replaceChildren(h("div", { class: "lead" }, h("h1", {}, "Settings"), h("p", {}, "The addresses, cameras and tasks of this setup. Speeds and safety limits are only in the file, so that nobody changes them by accident.")), body);
  if (app.state.practice) { body.replaceChildren(h("p", {}, "Practice needs no settings. Start the page without --mock to enter those of your robots.")); return {}; }
  get("/api/settings").then((s) => {
    const text = (value, more) => h("input", { type: "text", value: String(value ?? ""), ...more }), number = (value, more) => h("input", { type: "number", step: "any", value: String(value ?? ""), ...more });
    const ur3 = text(s.ur3_ip, { placeholder: "192.168.1.10" }), fr5 = text(s.fr5_ip, { placeholder: "192.168.58.2" });
    const kg = number(s.payload_kg, { min: "0", max: "3", placeholder: "not known" }), cog = s.payload_cog_m.map((x) => number(x, { min: "-0.5", max: "0.5" }));
    const sdk = text(s.sdk_path, { list: "sdks", size: "38", placeholder: "third_party/fairino_sdk_3.8.3/linux" });
    const table = s.workspace, tool = table.tool_offset_mm.map((x) => number(x)), height = number(table.min_tool_height_mm, { placeholder: "none" });
    const bare = h("input", { type: "checkbox", checked: table.no_tool, onchange: () => { tool.forEach((x) => { x.disabled = bare.checked; }); } });
    tool.forEach((x) => { x.disabled = table.no_tool; });
    const model = text(s.model, { size: "28" }), tasks = h("textarea", {}, s.tasks.join("\n"));
    const list = h("div", { class: "lead" }), cameras = [];
    const add = (c) => {
      const row = { own: c.own, name: text(c.name, { size: "10" }), device: text(c.device, { list: "devices", size: "44", placeholder: "none yet: a stand-in", disabled: c.own }), width: number(c.width), height: number(c.height), fps: number(c.fps) };
      cameras.push(row);
      const el = h("div", { class: "row end" }, h("label", {}, "Name", row.name), h("label", {}, "Device", row.device), h("label", {}, "Width", row.width), h("label", {}, "Height", row.height), h("label", {}, "Pictures/s", row.fps), h("button", { type: "button", onclick: () => { cameras.splice(cameras.indexOf(row), 1); el.remove(); } }, "Remove"));
      list.append(el);
    };
    s.cameras.forEach(add);
    const said = h("p", { class: "notice", hidden: true, role: "status" }), told = h("p", { class: "notice", hidden: true, role: "status" });
    const what = text("", { size: "38", placeholder: "for example: new gripper" });
    const exchange = async () => {
      try { await post("/api/exchanged", { what: what.value }); told.className = "notice"; told.textContent = "Noted. Every test is open again."; what.value = ""; app.refresh(); }
      catch (x) { told.className = "notice bad"; told.textContent = x.message; }
      told.hidden = false;
    };
    body.addEventListener("submit", async (e) => {
      e.preventDefault();
      const v = (x) => x.value;
      try {
        await post("/api/settings", { ur3_ip: v(ur3), fr5_ip: v(fr5), payload_kg: v(kg), payload_cog_m: cog.map(v), sdk_path: v(sdk), model: v(model), tasks: v(tasks).split("\n"), workspace: { tool_offset_mm: tool.map(v), no_tool: bare.checked, min_tool_height_mm: v(height) }, cameras: cameras.map((c) => ({ own: c.own, name: v(c.name), device: v(c.device), width: v(c.width), height: v(c.height), fps: v(c.fps) })) });
        said.className = "notice"; said.textContent = `Saved in ${s.file}. Tests that depend on a changed setting must be done again.`;
        app.refresh();
      } catch (x) { said.className = "notice bad"; said.textContent = x.message; }
      said.hidden = false;
    });
    body.replaceChildren(
      h("datalist", { id: "sdks" }, s.sdks.map((x) => h("option", { value: x }))), h("datalist", { id: "devices" }, s.devices.map((x) => h("option", { value: x }))),
      h("h2", {}, "Robots"), h("div", { class: "row end" }, h("label", {}, "Address of the UR3", ur3), h("label", {}, "Address of the FR5", fr5), h("label", {}, "Folder of the FR5 SDK, from sim/fetch.sh", sdk)),
      h("div", { class: "row end" }, h("label", {}, "Weight on the UR3 flange (kg)", kg), ["x", "y", "z"].map((n, i) => h("label", {}, `Its centre ${n} (m)`, cog[i]))), h("p", { class: "quiet small" }, "The weight of everything that is mounted on the flange of the UR3, for example a handle. Enter 0 if there is nothing. A wrong weight lets the UR3 sink or rise by itself when it becomes loose, so without a weight it never becomes loose. The centre is measured from the flange, and is needed only with a weight."),
      h("h2", {}, "Protect the table"), h("div", { class: "row end" }, ["x, to the side", "y, to the side", "z, straight out"].map((n, i) => h("label", {}, `Tool tip from the flange: ${n} (mm)`, tool[i])), h("label", {}, "Lowest height of the tool tip (mm)", height)), h("label", { class: "tick" }, bare, "Nothing at all is mounted on the flange of the FR5"), h("p", { class: "quiet small" }, "Heights are measured from the base of the FR5. The FR5 stops before its tool tip gets lower. The program refuses to move the real FR5 without this. It looks only at the tip, not at the elbow or the body of the gripper."),
      h("h2", {}, "Cameras"), list, h("div", {}, h("button", { type: "button", onclick: () => add({ name: "", device: "", width: 640, height: 480, fps: 30 }) }, "Add a camera")),
      h("h2", {}, "Tasks"), h("label", {}, "One sentence on each line. The model learns exactly these words", tasks),
      h("h2", {}, "Model"), h("label", {}, "Address of the served model. It is right as it is when you use the ssh command that ./vla serve shows", model),
      h("div", { class: "row" }, h("button", { class: "main", type: "submit" }, "Save the settings")), said,
      h("h2", {}, "You have exchanged something"), h("p", {}, "The program cannot see everything that changes on the robots. After you exchange a robot, a gripper, a tool, a pedal or a cable, or move a base, every hardware test has to be done again."),
      h("div", { class: "row end" }, h("label", {}, "What did you exchange?", what), h("button", { type: "button", onclick: exchange }, "All tests must be done again")), told);
  }).catch((e) => body.replaceChildren(fail(e)));
  return {};
}
export { show };
