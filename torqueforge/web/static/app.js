"use strict";
// The page of the TorqueForge web front end. All rules live in the engine: the form is built from the schema the
// server sends, every change is answered with all inputs that changed, and refused values come back with the reason.

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const store = window.sessionStorage;

const app = {
  token: "", session: "", revision: 0, steps: [], step: "Geometry", inputs: new Map(), fields: new Map(),
  classes: [], machineClass: "", view: "", shown: "", queue: Promise.resolve(), polling: false, lastEvent: 0, drawingCall: 0, resultsCall: 0, stored: false,
};

const keyOf = (d) => `${d.section}/${d.name}`;

function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

function svg(tag, attributes = {}, ...children) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  e.append(...children);
  return e;
}

// ------------------------------------------------------------------------------------------------ server
class ApiError extends Error {
  constructor(status, message, name) {
    super(message);
    this.status = status;
    this.name = "ApiError";
    this.input = name;
  }
}

async function call(path, { body, file, blob } = {}) {
  const headers = { "X-TorqueForge-Token": app.token };
  if (app.session) headers["X-TorqueForge-Session"] = app.session;
  const options = { headers, cache: "no-store" };
  if (body !== undefined || file) {
    options.method = "POST";
    headers["Content-Type"] = file ? "application/octet-stream" : "application/json";
    options.body = file || JSON.stringify(body);
  }
  let answer;
  try {
    answer = await fetch(path, options);
  } catch {
    throw new ApiError(0, "The server does not answer. Is it still running?");
  }
  if (answer.ok) return blob ? answer : answer.json();
  const error = await answer.json().catch(() => ({ error: `Error ${answer.status}` }));
  throw new ApiError(answer.status, error.error, error.name);
}

// changes go to the server one after the other, in the order they were made
function enqueue(work) {
  app.queue = app.queue.then(work).catch((e) => say(e.message, true));
  return app.queue;
}

function say(text, error = false) {
  const box = $("message");
  box.firstElementChild.textContent = text;
  box.classList.toggle("error", error);
  box.hidden = !text;
}

// ------------------------------------------------------------------------------------------------ state
const DRAWN = new Set(["topology", "stator", "rotor", "winding", "femm"]);  // sections with inputs the drawing shows

function takeState(state) {
  app.revision = state.revision;
  app.steps = state.steps;
  app.inputs = new Map(state.inputs.map((d) => [keyOf(d), d]));
  showClass(state.class);
  document.title = `${state.topology} – TorqueForge`;
  buildForm();
  takeStatus(state);
  drawMachine();
  loadResults();
  if (state.running) poll();
}

// the machine class and the list of its types
function showClass(id) {
  $("class").value = id;
  if (id === app.machineClass) return;
  app.machineClass = id;
  app.view = "";
  app.shown = "";
  $("drawing").replaceChildren();
  $("legend").replaceChildren();
  $("caption").textContent = "";
  const groups = new Map(), items = [];
  for (const t of app.classes.find((c) => c.id === id)?.types || []) {
    const option = el("option", { value: t.id, textContent: t.path });
    const [first, rest] = t.path.split(" › ");
    if (rest === undefined) {
      items.push(option);
      continue;
    }
    if (!groups.has(first)) {
      groups.set(first, el("optgroup", { label: first }));
      items.push(groups.get(first));
    }
    groups.get(first).append(option);
  }
  $("type").replaceChildren(...items);
}

function takeStatus(status) {
  $("type").value = status.type;  // (the topology of the 3D classes is among the inputs, too)
  const box = $("check");
  box.classList.toggle("problem", status.check.length > 0);
  box.textContent = status.check.length ? status.check.join("\n") : "Ready to run";
  $("advice").textContent = status.advice.join("\n");
  app.stored = status.stored;
  if (status.notices && status.notices.length) say(status.notices.join("\n"));
  showSelected();
}

function takeChanges(answer) {
  if (answer.revision > app.revision + 1) {  // changed elsewhere, too (a second page of the same session)
    return call("/api/state").then(takeState);
  }
  app.revision = answer.revision;
  for (const d of answer.changed) {
    app.inputs.set(keyOf(d), d);
    app.fields.get(keyOf(d))?.show(d);
  }
  if (answer.changed.length) {
    showSections();
    if (answer.changed.some((d) => DRAWN.has(d.section))) drawMachine();
    if (answer.stored) loadResults();
  }
  takeStatus(answer);
  return undefined;
}

// ------------------------------------------------------------------------------------------------ form
const number = (v) => (v === null || v === undefined ? "" : String(Number(Number(v).toPrecision(7))));

function parse(text) {
  const t = text.trim().replace(/^([^.,]*),([^.,]*)$/, "$1.$2");  // a decimal comma
  return /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t) ? Number(t) : text;  // (else the server says what is wrong)
}

// the label without its unit, which stands behind the entry
const labelOf = (d) => (d.unit ? d.label.replace(` [${d.unit}]`, "") : d.label).replace(/\s*\[[^\]]*\]\s*$/, "");

function makeField(d) {
  const id = `f-${d.section}-${d.name}`.replace(/[^\w-]/g, "-");
  const label = el("label", { htmlFor: id, textContent: labelOf(d) });
  const help = el("p", { className: "help", textContent: d.help, hidden: true });
  const error = el("p", { className: "error", id: `${id}-error`, hidden: true });
  const entry = el("div", { className: "entry" });
  let control, choices = [], edited = false;

  if (d.choices) {
    control = el("select", { id });
  } else if (d.kind === "bool") {
    control = el("input", { id, type: "checkbox" });
  } else {
    control = el("input", { id, type: "text", inputMode: "decimal", autocomplete: "off", spellcheck: false });
    control.addEventListener("input", () => { edited = true; });
    control.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") { edited = false; refuse(""); show(app.inputs.get(keyOf(d))); }
    });
  }
  entry.append(control);
  if (d.unit) entry.append(el("span", { className: "unit", textContent: d.unit }));
  const why = el("button", { type: "button", className: "why", textContent: "?", hidden: !d.help });
  why.setAttribute("aria-label", `Help: ${label.textContent}`);
  why.setAttribute("aria-expanded", "false");
  why.addEventListener("click", () => {
    help.hidden = !help.hidden;
    why.setAttribute("aria-expanded", String(!help.hidden));
  });
  const row = el("div", { className: "field" }, label, entry, why, error, help);
  row.classList.toggle("tick", d.section === "analyses" && d.name.startsWith("run_"));

  function refuse(text) {
    error.textContent = text;
    error.hidden = !text;
    control.setAttribute("aria-invalid", String(Boolean(text)));
    if (text) control.setAttribute("aria-describedby", error.id);
    else control.removeAttribute("aria-describedby");
  }

  function show(now) {
    row.hidden = !now.active;
    if (now.choices) {
      choices = now.choices.map(([v]) => v);
      const options = now.choices.map(([, text], i) => el("option", { value: String(i), textContent: text }));
      if (!choices.includes(now.value)) options.unshift(el("option", { value: "-1", textContent: "–", disabled: true }));
      control.replaceChildren(...options);
      control.value = String(choices.indexOf(now.value));
    } else if (now.kind === "bool") {
      control.checked = Boolean(now.value);
    } else if (edited) {
      return;  // the user is typing here: the text stays until it is sent
    } else {
      control.value = number(now.value);
    }
    refuse("");
  }

  control.addEventListener("change", () => {
    const value = now().choices ? choices[Number(control.value)]
      : d.kind === "bool" ? control.checked : parse(control.value);
    edited = false;
    enqueue(async () => {
      try {
        await takeChanges(await call("/api/values", { body: { values: { [d.name]: value }, section: d.section } }));
        show(now());  // (a value that changed nothing: back to the stored form)
      } catch (e) {
        if (e.status !== 422) throw e;
        if (control.type !== "text") show(now());
        refuse(e.message);
      }
    });
  });
  const now = () => app.inputs.get(keyOf(d));
  show(d);
  return { row, show };
}

function buildForm() {
  app.fields.clear();
  const boxes = [];
  for (const step of app.steps) {
    for (const sec of step.sections) {
      const box = el("div", { className: "card" }, el("h3", { textContent: sec.title }));
      box.dataset.step = step.title;
      box.dataset.section = sec.id;
      for (const d of app.inputs.values()) {
        if (d.section !== sec.id) continue;
        const field = makeField(d);
        app.fields.set(keyOf(d), field);
        box.append(field.row);
      }
      boxes.push(box);
    }
  }
  $("form").replaceChildren(...boxes);
  $("steps").replaceChildren(...app.steps.map((step) => {
    const b = el("button", { type: "button", textContent: step.title });
    b.addEventListener("click", () => { app.step = step.title; showSections(); });
    return b;
  }));
  showSections();
}

function showSections() {
  const used = new Set([...app.inputs.values()].filter((d) => d.active).map((d) => d.section));
  for (const box of $("form").children) {
    box.hidden = box.dataset.step !== app.step || !used.has(box.dataset.section);
  }
  for (const b of $("steps").children) {
    if (b.textContent === app.step) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  }
}

function showSelected() {
  const ticked = [...app.inputs.values()].filter((d) => d.section === "analyses" && d.name.startsWith("run_")
    && d.active && d.value);
  $("selected").textContent = ticked.length ? `Selected analyses: ${ticked.map(labelOf).join(", ")}`
    : "No analysis selected: tick one in the step Analyses.";
  $("run").disabled = app.polling || !ticked.length;
}

// ------------------------------------------------------------------------------------------------ drawing
async function drawMachine() {
  const mine = ++app.drawingCall;
  let g;
  try {
    g = await call(`/api/geometry?view=${encodeURIComponent(app.view)}`);
  } catch (e) {
    say(e.message, true);
    return;
  }
  if (mine !== app.drawingCall) return;  // a later change is on its way
  app.view = g.view;
  $("views").replaceChildren(...g.views.map((v) => {
    const b = el("button", { type: "button", textContent: v.title });
    b.setAttribute("aria-pressed", String(v.id === g.view));
    b.addEventListener("click", () => {
      app.view = v.id;
      for (const o of $("views").children) o.setAttribute("aria-pressed", String(o === b));
      drawMachine();
    });
    return b;
  }));
  const drawing = $("drawing");
  drawing.classList.toggle("old", !g.layers.length);
  if (!g.layers.length) return;  // no drawing: the last one stays, greyed (the reason stands above it)
  const [x0, y0, x1, y1] = g.bounds;
  const m = 0.03 * Math.max(x1 - x0, y1 - y0);
  drawing.setAttribute("viewBox", `${x0 - m} ${-y1 - m} ${x1 - x0 + 2 * m} ${y1 - y0 + 2 * m}`);
  drawing.setAttribute("aria-label", `Drawing: ${g.name}`);
  $("caption").textContent = g.caption;
  const legend = new Map();
  const paths = g.layers.map((layer) => {
    if (layer.legend !== "-" && !legend.has(layer.legend)) legend.set(layer.legend, layer);
    const path = layer.rings.map((r) => `M${r.map(([x, y]) => `${x} ${-y}`).join("L")}Z`).join("");
    return svg("path", { d: path, fill: layer.fill, stroke: layer.line, "fill-opacity": layer.opacity },
      svg("title", {}, layer.title));
  });
  const size = (x1 - x0) / 60;
  const labels = g.labels.map((t) => svg("text", { x: t.x, y: -t.y, "font-size": t.size || size }, t.text));
  drawing.replaceChildren(...paths, ...labels);
  $("legend").replaceChildren(...[...legend].map(([title, layer]) => el("li", {},
    svg("svg", { viewBox: "0 0 12 12", "aria-hidden": "true" },
      svg("rect", { width: 12, height: 12, fill: "#FFFFFF" }), svg("rect", { x: 0.5, y: 0.5, width: 11, height: 11,
      fill: layer.fill, "fill-opacity": layer.opacity, stroke: "#5C6B80" })), title)));
}

// ------------------------------------------------------------------------------------------------ runs
function showRun(run) {
  app.lastEvent = run.last;
  const box = $("progress");
  box.hidden = run.state === "idle";
  box.className = run.state;
  const text = { running: run.stopping ? "Stopping after the solution in progress …" : run.text || "Starting …",
    done: run.parts.length ? `Finished in ${run.elapsed.toFixed(1)} s` : run.text,
    cancelled: "Stopped: no results of this run.", failed: `The run failed: ${run.error}` };
  const shown = text[run.state] || "";
  $("run-text").textContent = shown.charAt(0).toUpperCase() + shown.slice(1);
  $("parts").replaceChildren(...run.parts.map((p) => el("div", { className: "part" },
    el("span", { textContent: p.title }), el("progress", { max: Math.max(p.total, 1), value: p.done }),
    el("span", { textContent: `${p.done} / ${p.total}` }))));
  $("stop").disabled = run.state !== "running" || run.stopping;
}

async function poll() {
  if (app.polling) return;
  app.polling = true;
  showSelected();
  try {
    for (;;) {
      const run = await call(`/api/run/events?after=${app.lastEvent}`);
      showRun(run);
      if (run.state !== "running") break;
      await new Promise((r) => setTimeout(r, 400));
    }
  } catch (e) {
    say(e.message, true);
  }
  app.polling = false;
  $("stop").disabled = true;
  showSelected();
  loadResults();
}

function start() {
  $("run").disabled = true;
  enqueue(async () => {
    try {
      const answer = await call("/api/run", { body: { force: $("force").checked } });
      app.lastEvent = 0;
      showRun(answer.run);
      await takeChanges(answer);
      poll();
    } finally {
      showSelected();
    }
  });
}

// ------------------------------------------------------------------------------------------------ results
async function loadResults() {
  const mine = ++app.resultsCall;
  let r;
  try {
    r = await call("/api/results");
  } catch (e) {
    say(e.message, true);
    return;
  }
  if (mine !== app.resultsCall) return;
  app.stored = r.stored;
  const note = $("results-note");
  const notes = !r.stored ? ["No results yet."]
    : !r.current ? ["The stored results belong to other inputs: run the analyses again, or go back to those inputs."]
      : [r.stale.length ? `Not shown, as the inputs changed: ${r.stale.join(", ").replaceAll("_", " ")}.` : "", r.notes];
  note.textContent = notes.filter(Boolean).join("\n");
  note.hidden = !note.textContent;
  const now = JSON.stringify([r.rows, r.figures, r.charts]);
  if (now === app.shown) return;  // (the charts keep their state)
  app.shown = now;
  $("figures").replaceChildren(...r.figures.map((f) => el("div", { className: "figure" },
    el("span", { textContent: f.label }), el("strong", { textContent: `${figure(f.value)} ${f.unit}` }))));
  $("charts").replaceChildren(...r.charts.map(makeChart));
  if (!r.rows.length) {
    $("results").replaceChildren();
    return;
  }
  const body = el("tbody");
  let section = null;
  for (const [sec, quantity, value, unit] of r.rows) {
    if (sec !== section) {
      section = sec;
      body.append(el("tr", {}, el("th", { colSpan: 3, scope: "colgroup", textContent: sec })));
    }
    body.append(el("tr", {}, el("td", { textContent: quantity }), el("td", { textContent: value }),
      el("td", { textContent: unit })));
  }
  const head = el("thead", {}, el("tr", {}, ...["Quantity", "Value", "Unit"].map((t) =>
    el("th", { scope: "col", textContent: t }))));
  $("results").replaceChildren(el("table", {}, head, body));
}

// ------------------------------------------------------------------------------------------------ project file
async function saveProject() {
  const answer = await call("/api/project", { blob: true });
  const name = /filename="([^"]+)"/.exec(answer.headers.get("Content-Disposition") || "")?.[1] || "project.tqf";
  const url = URL.createObjectURL(await answer.blob());
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// ------------------------------------------------------------------------------------------------ start
async function connect() {
  const given = new URLSearchParams(location.hash.slice(1)).get("token");
  if (given) {
    if (given !== store.getItem("token")) store.removeItem("session");
    store.setItem("token", given);
    history.replaceState(null, "", location.pathname);  // (not left in the address bar and the history)
  }
  app.token = store.getItem("token") || "";
  if (!app.token) {
    say("Open the address the server has printed at its start: it holds the access token.", true);
    return;
  }
  app.classes = (await call("/api/types")).classes;
  $("class").replaceChildren(...app.classes.map((c) => el("option", { value: c.id, disabled: !c.available,
    textContent: c.available ? c.title : `${c.title} (not available)` })));
  const reasons = app.classes.filter((c) => !c.available).map((c) => c.reason);
  $("reasons").textContent = reasons.join("\n");
  $("reasons").hidden = !reasons.length;

  app.session = store.getItem("session") || "";
  let state = null;
  if (app.session) {
    state = await call("/api/state").catch((e) => { if (e.status !== 404) throw e; });
  }
  if (!state) {
    app.session = "";
    const made = await call("/api/session", { body: {} });
    app.session = made.session;
    store.setItem("session", app.session);
    state = made.state;
  }
  takeState(state);
  if (state.running === false) showRun(await call("/api/run/events"));
  for (const id of ["class", "type", "open", "save"]) $(id).disabled = false;
}

$("message").lastElementChild.addEventListener("click", () => say(""));
function changeMachine(body) {
  enqueue(async () => {
    try {
      takeState(await call("/api/type", { body }));
      showRun(await call("/api/run/events"));
    } catch (e) {
      takeState(await call("/api/state"));  // (the choice goes back)
      throw e;
    }
  });
}
$("type").addEventListener("change", (ev) => changeMachine({ type: ev.target.value }));
$("class").addEventListener("change", (ev) => changeMachine({ class: ev.target.value }));
$("run").addEventListener("click", start);
$("stop").addEventListener("click", async () => {
  try {
    showRun(await call("/api/run/cancel", { body: {} }));
  } catch (e) {
    say(e.message, true);
  }
});
$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (ev) => {
  const file = ev.target.files[0];
  ev.target.value = "";
  if (!file) return;
  enqueue(async () => {
    say("");
    takeState(await call("/api/project", { file }));
    showRun(await call("/api/run/events"));
  });
});
$("save").addEventListener("click", () => enqueue(saveProject));
connect().catch((e) => say(e.message, true));
