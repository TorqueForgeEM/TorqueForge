"use strict";
const SVG = "http://www.w3.org/2000/svg", $ = (id) => document.getElementById(id);
function el(tag, props = {}, ...children) { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; }
function svg(tag, attributes = {}, ...children) { const e = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v); e.append(...children); return e; }
const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } } };

// ---------------------------------------------------------------------------------------------- the two Python workers
class Backend {
  constructor(role) {
    this.calls = new Map(); this.n = 0; this.queue = []; this.isReady = false; this.events = {};
    this.worker = new Worker(`ui_worker.js?${role}`, { type: "module" });
    this.worker.onmessage = ({ data: m }) => {
      if (m.lines) this.events.lines?.();
      else if (m.ready) { this.isReady = true; for (const q of this.queue.splice(0)) this.worker.postMessage(q); this.events.ready?.(m.ready); }
      else if (m.progress) this.events.progress?.(m.progress);
      else if (m.fatal) this.events.fatal?.(m.fatal);
      else { const [ok, bad] = this.calls.get(m.id); this.calls.delete(m.id); timing[m.id] = m.ms; m.error === undefined ? ok(m.ok) : bad(Error(m.error)); }
    };
  }
  call(name, args = {}, file) {
    return new Promise((ok, bad) => {
      const m = { id: ++this.n, name, args, file }; this.calls.set(m.id, [ok, bad]);
      if (this.isReady) this.worker.postMessage(m); else this.queue.push(m);
    });
  }
}
const timing = {}, editor = new Backend("edit");
let solver = null;
const cancel = new SharedArrayBuffer(4);
async function startSolver() {
  if (solver) return;
  solver = new Backend("solve");
  const lines = new Promise((r) => { solver.events.lines = r; });
  solver.events.progress = onProgress; solver.events.fatal = fatal;
  const n = Math.max(1, Math.min(8, Math.floor((navigator.hardwareConcurrency || 4) / 2)));
  const get = async (f) => { const r = await fetch(f); if (!r.ok) throw Error(f); return r; }, files = {}, code = await (await get("tfcore_box.js")).text();
  await Promise.all(["tfcore.js", "tfcore.wasm"]
    .map(async (f) => { const r = await get(f); files[f] = f.endsWith(".js") ? await r.text() : new Uint8Array(await r.arrayBuffer()); }));
  const pool = await Promise.all(Array.from({ length: n }, () => new Promise((ok, bad) => {
    const x = new Worker("solver_worker.js"), ctrl = new SharedArrayBuffer(64), data = new SharedArrayBuffer(24 << 20);
    (window.solverWorkers ??= []).push(x); x.onerror = () => bad(Error("A solver worker did not start.")); x.onmessage = (e) => (e.data === "ready" ? ok({ ctrl, data }) : bad(Error(e.data)));
    x.postMessage({ files, code, ctrl, data });
  })));
  await lines; solver.instances = n; solver.worker.postMessage({ pool, cancel });
}
const fatal = (t) => say(`<strong>The engine did not start.</strong> Reload the page. ${esc(String(t).split("\n")[0])}`, true);

// ---------------------------------------------------------------------------------------------- state
const S = { inputs: new Map(), steps: [], types: [], status: {}, step: store.get("tf.step", 1), view: "pole", results: null, pinned: null, running: false, lastStep: 1, ready: false };
const key = (d) => `${d.section}/${d.name}`;
const esc = (t) => t.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const num = (v) => (typeof v === "number" ? Number(v.toPrecision(6)) : v);
const label = (t) => esc(t.replace(/\s*\[[^\]]*\]\s*:?$/, "").replace(/\s+\((?=[^)]*$).{28,}\)$/, "")).replace(/(?<![\w])([A-Za-zÎĴΔα-ω]{1,3})_([A-Za-z0-9]+(?:\.\d)?)\b/g, "<em>$1<sub>$2</sub></em>");
const plain = (t) => t.replace(/\s*\[[^\]]*\]\s*:?$/, "");
const ABOUT = { Topology: "Arrangement of stator and rotor", Geometry: "Active length, stator and rotor dimensions", Windings: "Layout, slot fill and conductors", Materials: "Laminations, magnets, conductors",
  "Operating Point": "Drive limits, currents and temperatures", Cooling: "Cooling, housing and insulation", Analyses: "What the next run solves", "Loss Models": "How the losses are computed", Calibration: "Factors to match measurements", Mesh: "Model extent and mesh" };
const DESIGN = 7;
const steps = () => [{ title: "Topology", sections: [] }, ...S.steps];
const stepOf = (section) => steps().findIndex((s) => s.sections.some((x) => x.id === section));

function takeState(s) {
  S.steps = s.steps; S.types = s.types; S.inputs = new Map(s.inputs.map((d) => [key(d), d]));
  takeStatus(s.status); if (s.geometry) draw(s.geometry); if (s.results) showResults(s.results.current ? s.results : s.results.stored ? S.results : null);
  renderRail(); renderForm(); keep(); window.picturesChanged?.(false);
}
function takeStatus(st) {
  S.status = st; const name = S.types.find((t) => t.id === st.type);
  $("machine").textContent = name ? name.path.split(" › ").slice(-2).join(" · ") : st.type;
  $("undo").disabled = !st.undo || !S.ready; $("redo").disabled = !st.redo || !S.ready;
  renderAlert(); renderRail(); renderPlan(); $("cols").classList.toggle("old", !!S.results?.current && !!st.outdated);
}
function takeSync(r) {
  for (const d of r.changed) S.inputs.set(key(d), d);
  takeStatus(r.status);
  const steps_ = new Set(r.changed.map((d) => stepOf(d.section)));
  if (steps_.has(S.step)) renderForm(true);
}

// ---------------------------------------------------------------------------------------------- editing: drawing first, forms after
let wanted = null, busy = false, syncTimer = 0;
function edit(d, value, live = false) {
  d.value = value; wanted = { d, value }; S.lastStep = S.step; clearError(d);
  if (["Geometry", "Windings"].includes(steps()[S.step].title) && document.body.dataset.stage === "results") setStage("drawing");
  pump(); clearTimeout(syncTimer); syncTimer = setTimeout(sync, live ? 220 : 0);
}
async function pump() {  // only the newest value is sent; values in between are skipped
  if (busy || !wanted) return;
  busy = true; const { d, value } = wanted; wanted = null;
  try { const r = await editor.call("edit", { section: d.section, name: d.name, value, view: S.view }); draw(r.geometry); }
  catch (e) { showError(d, e.message); }
  busy = false; pump();
}
async function sync() {
  if (busy || wanted || S.dragging) { syncTimer = setTimeout(sync, 40); return; }
  const r = await editor.call("sync"); if (!wanted) takeSync(r); keep(); window.picturesChanged?.(false);
  if (S.results?.current || r.status.stored) refreshResults();
}
const rowOf = (d) => document.querySelector(`[data-key="${CSS.escape(key(d))}"]`);
function showError(d, text) { const row = rowOf(d); if (!row) return; row.classList.add("bad"); row.querySelector(".msg")?.remove(); row.append(el("div", { className: "msg", textContent: text.replace(d.name, plain(d.label)) })); }
function clearError(d) { const row = rowOf(d); row?.classList.remove("bad"); row?.querySelector(".msg")?.remove(); }

// ---------------------------------------------------------------------------------------------- steps and form
function renderRail() {
  const rail = $("rail"), bad = S.status.check?.length ? S.lastStep : -1, changed = new Set((S.status.differences || []).filter((x) => x.own).map((x) => stepOf(x.section)));
  rail.replaceChildren(...steps().flatMap((s, i) => {
    const b = el("button", { title: s.title, onclick: () => go(i) }, el("b", { textContent: i < DESIGN ? i + 1 : s.title[0] }), el("span", { textContent: s.title }));
    if (i === S.step) b.setAttribute("aria-current", "step");
    if (i === bad) b.append(el("i", { className: "bad", title: "Problem in this step" })); else if (changed.has(i)) b.append(el("i", { className: "changed", title: "Changed since the results" }));
    return i === DESIGN ? [el("hr"), b] : [b];
  }));
}
function go(i, focus) {
  S.step = Math.min(Math.max(i, 0), steps().length - 1); store.set("tf.step", S.step); renderRail(); renderForm();
  $("rail").querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  if (focus) { document.body.dataset.pane = "form"; tabs(); const row = document.querySelector(`[data-key="${CSS.escape(focus)}"]`); row?.scrollIntoView({ block: "center" }); row?.classList.add("flash"); row?.querySelector("input,select")?.focus(); }
}
function field(d) {
  const row = el("div", { className: "field" }); row.dataset.key = key(d);
  const lab = el("label", { innerHTML: label(d.label), title: plain(d.label) }), id = `f-${key(d).replace(/\W/g, "-")}`; lab.htmlFor = id;
  if (d.kind === "bool") { const c = el("input", { type: "checkbox", id, checked: !!d.value, onchange: () => edit(d, c.checked) }); row.append(lab, c); }
  else if (d.choices) {
    const s = el("select", { id, onchange: () => edit(d, d.choices[s.selectedIndex][0]) }, ...d.choices.map(([v, t]) => el("option", { textContent: t, selected: String(v) === String(d.value) })));
    if (d.choices.some(([, t]) => t.length > 18)) row.classList.add("wide"); row.append(lab, s);
  } else if (typeof d.value === "string") { const i = el("input", { id, value: d.value, onchange: () => edit(d, i.value) }); row.append(lab, el("div", { className: "box" }, i)); }
  else {
    row.classList.add("num");
    const i = el("input", { id, inputMode: "decimal", value: num(d.value) ?? "", autocomplete: "off" });
    const step = () => { if (d.kind === "int") return 1; const a = Math.abs(d.value) || 1; return 10 ** Math.floor(Math.log10(a) - 1); };
    const clamp = (v) => Math.min(Math.max(v, d.minimum ?? -Infinity), d.maximum ?? Infinity);
    const put = (v, live) => { v = clamp(Number(v.toPrecision(10))); i.value = num(v); if (v !== d.value) edit(d, v, live); };
    i.onchange = () => { const v = Number(i.value.replace(",", ".")); if (i.value.trim() === "" || Number.isNaN(v)) showError(d, "Enter a number."); else edit(d, v); };
    i.onkeydown = (e) => { if (e.key === "ArrowUp" || e.key === "ArrowDown") { e.preventDefault(); put((Number(i.value) || 0) + (e.key === "ArrowUp" ? 1 : -1) * step() * (e.shiftKey ? 10 : 1), true); } else if (e.key === "Escape") { i.value = num(d.value); clearError(d); i.blur(); } };
    lab.onpointerdown = (e) => { // drag the name to change the value
      const x0 = e.clientX, v0 = d.value ?? 0, st = d.kind === "int" ? 1 : step() / 10; let moved = false; lab.setPointerCapture(e.pointerId);
      lab.onpointermove = (m) => { const k = Math.round((m.clientX - x0) / (d.kind === "int" ? 14 : 3)); if (k || moved) { moved = S.dragging = true; put(v0 + k * st * (m.shiftKey ? 10 : 1), true); } };
      lab.onpointerup = lab.onpointercancel = () => { lab.onpointermove = null; S.dragging = false; if (moved) lab.onclick = (c) => { c.preventDefault(); lab.onclick = null; }; };
    };
    lab.title += " – drag sideways to change";
    const box = el("div", { className: "box" }, i); if (d.unit) box.append(el("span", { textContent: d.unit })); row.append(lab, box);
  }
  if (d.help) row.addEventListener("contextmenu", (e) => { e.preventDefault(); more(row, d); });
  row.addEventListener("focusin", () => { if (S.helped !== row) { S.helped?.querySelector(".more")?.remove(); S.helped = row; if (d.help) more(row, d, true); } });
  return row;
}
function more(row, d, short) {
  if (row.querySelector(".more")) return;
  const first = d.help.split(/(?<=\.)\s/)[0], box = el("div", { className: "more" }, short && first !== d.help ? first : d.help);
  if (short && first !== d.help) box.append(" ", el("button", { className: "why", style: "color:var(--accent)", textContent: "More", onmousedown: (e) => { e.preventDefault(); box.remove(); more(row, d); } }));
  row.append(box);
}
function renderForm(keep) {
  const s = steps()[S.step], form = $("form"), top = form.scrollTop, active = document.activeElement?.id;
  if (keep && active && form.contains(document.activeElement)) { // update in place while the user is typing
    for (const x of s.sections) for (const d of of(x.id)) { const row = rowOf(d), i = row?.querySelector("input:not([type=checkbox])"); if (i && i.id !== active) i.value = num(d.value) ?? ""; }
    const shown = [...form.querySelectorAll("[data-key]")].map((r) => r.dataset.key).join(), now = s.sections.flatMap((x) => of(x.id)).filter((d) => d.section !== "analyses").map(key).join();
    if (shown === now) return;
  }
  $("panel-head").replaceChildren(el("h1", { textContent: s.title }), el("p", { textContent: ABOUT[s.title] || "" }));
  if (s.title === "Topology") form.replaceChildren(typeList());
  else if (s.title === "Analyses") form.replaceChildren(...analyses());
  else form.replaceChildren(...s.sections.flatMap((x) => { const ds = of(x.id); return ds.length ? [el("h2", { textContent: x.title }), ...ds.map(field)] : []; }));
  S.helped = null; form.scrollTop = keep ? top : 0; if (keep && active) $(active)?.focus();
}
const of = (section) => [...S.inputs.values()].filter((d) => d.section === section && d.active);
function typeList() {
  const box = el("div", { className: "types" }); let group = "";
  for (const t of S.types) {
    const p = t.path.split(" › "), g = p.slice(0, p.length > 2 ? -1 : 1).join(" · "); if (g !== group) { group = g; box.append(el("h3", { textContent: g })); }
    const b = el("button", { textContent: p.at(-1), onclick: async () => { b.disabled = true; takeState(await editor.call("set_type", { type_id: t.id, view: S.view })); refreshResults(); } });
    b.setAttribute("aria-pressed", t.id === S.status.type); box.append(b);
  }
  return box;
}
function analyses() {
  const out = []; let card = null; // (options show for ticked analyses only: they go to the last ticked one)
  const done = S.status.done || {}, old = S.status.stored && S.status.outdated;
  for (const d of of("analyses")) {
    if (d.name.startsWith("run_")) {
      const c = el("input", { type: "checkbox", checked: !!d.value, onchange: () => edit(d, c.checked) }), ok = done[d.key] ?? (d.value && S.status.stored && !old && !S.status.solutions);
      const box = el("div", { className: "analysis" }, el("label", {}, c, el("span", { innerHTML: label(d.label) }), el("small", { className: `state ${ok ? "ok" : old && d.value ? "old" : ""}`, textContent: ok ? "Solved" : old && d.value ? "Outdated" : d.value ? "Next run" : "" })));
      out.push(box); if (d.value || !card) card = box;
    } else if (card) { let sub = card.querySelector(".sub"); if (!sub) card.append(sub = el("div", { className: "sub" })); sub.append(field(d)); }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------- drawing
let G = null, box = null, shapes = [];
function draw(g) {
  $("drawing").classList.toggle("invalid", !g.valid); S.geometryError = g.valid ? "" : g.error;
  if (!g.layers.length) return;
  const same = G && G.layers.length === g.layers.length && G.view === g.view && G.name === g.name, root = $("svg");
  const d = (la) => la.rings.map((r) => `M${r.map(([x, y]) => `${x} ${-y}`).join("L")}Z`).join("");
  if (same) g.layers.forEach((la, i) => { shapes[i].setAttribute("d", d(la)); shapes[i].setAttribute("fill", la.fill); });
  else {
    root.replaceChildren(...shapes = g.layers.map((la, i) => { const p = svg("path", { d: d(la), fill: la.fill, stroke: la.line, "fill-rule": "evenodd", "fill-opacity": la.opacity }); p.dataset.i = i; return p; }), svg("g"));
    const seen = new Set; $("legend").replaceChildren(...g.layers.filter((la) => la.legend !== "-" && !seen.has(la.legend) && seen.add(la.legend)).map((la) => el("li", {}, el("span", { style: `background:${la.fill}` }), la.legend)));
  }
  const size = (g.bounds[3] - g.bounds[1]) / (g.view === "full" ? 95 : 42);
  root.lastChild.replaceChildren(...g.labels.map((l) => svg("text", { x: l.x, y: -l.y, "font-size": size }, l.text)));
  G = g; if (!same || !box) fit();
}
function fit() { if (!G) return; const [x0, y0, x1, y1] = G.bounds, m = 0.03 * (x1 - x0); box = [x0 - m, -y1 - m, x1 - x0 + 2 * m, y1 - y0 + 2 * m]; $("svg").setAttribute("viewBox", box.join(" ")); }
const at = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform($("svg").getScreenCTM().inverse()); return [p.x, p.y]; };
$("svg").addEventListener("wheel", (e) => { e.preventDefault(); const [x, y] = at(e), k = Math.exp(Math.sign(e.deltaY) * 0.16); box = [x - (x - box[0]) * k, y - (y - box[1]) * k, box[2] * k, box[3] * k]; $("svg").setAttribute("viewBox", box.join(" ")); }, { passive: false });
const fingers = new Map; let grab = null;
$("svg").addEventListener("pointerdown", (e) => { fingers.set(e.pointerId, e); grab = { p: at(e), x: e.clientX, y: e.clientY, target: e.target, moved: false }; });
addEventListener("pointerup", (e) => { fingers.delete(e.pointerId); const la = G?.layers[grab?.target?.dataset?.i]; if (grab && !grab.moved && la && e.type === "pointerup" && grab.target.closest("#svg")) openPart(la); grab = null; });
$("svg").addEventListener("pointermove", (e) => {
  if (fingers.has(e.pointerId)) {
    const others = [...fingers.values()].filter((f) => f.pointerId !== e.pointerId);
    if (others.length) { const o = others[0], b = fingers.get(e.pointerId), k = Math.hypot(b.clientX - o.clientX, b.clientY - o.clientY) / Math.max(Math.hypot(e.clientX - o.clientX, e.clientY - o.clientY), 1), [x, y] = at(o); box = [x - (x - box[0]) * k, y - (y - box[1]) * k, box[2] * k, box[3] * k]; if (grab) grab.moved = true; }
    else if (grab && (grab.moved || Math.hypot(e.clientX - grab.x, e.clientY - grab.y) > 4)) { if (!grab.moved) { grab.moved = true; $("svg").setPointerCapture(e.pointerId); } const [x, y] = at(e); box[0] += grab.p[0] - x; box[1] += grab.p[1] - y; }
    fingers.set(e.pointerId, e); $("svg").setAttribute("viewBox", box.join(" ")); $("hover").hidden = true; return;
  }
  const la = G?.layers[e.target.dataset?.i], h = $("hover"); shapes.forEach((s) => s.classList.toggle("hot", s === e.target)); h.hidden = !la;
  if (la) { const r = $("drawing").getBoundingClientRect(); h.textContent = la.title; h.style.left = `${Math.min(e.clientX - r.left + 14, r.width - 130)}px`; h.style.top = `${e.clientY - r.top + 14}px`; }
});
$("svg").addEventListener("pointerleave", () => { $("hover").hidden = true; shapes.forEach((s) => s.classList.remove("hot")); });
function openPart(la) {
  const section = la.part === "airgap" ? "stator" : /magnet/i.test(la.title) && S.step === stepOf("materials.magnets") ? "materials.magnets" : /phase/i.test(la.title) ? "winding" : la.part;
  const d = (la.part === "airgap" ? S.inputs.get("stator/air_gap") : null) || of(section)[0]; if (d) go(stepOf(d.section), key(d));
}

// ---------------------------------------------------------------------------------------------- run
const seconds = (s) => (s < 90 ? `${Math.max(1, Math.round(s))} s` : `${Math.round(s / 60)} min`);
function renderPlan() {
  const st = S.status, p = $("plan"), n = st.solutions || 0; if (S.running) return;
  const each = store.get("tf.pace", 0.18);
  if (!S.ready) p.innerHTML = "Engine starting – you can already edit";
  else if (st.check?.length) p.innerHTML = "<strong>Not solvable yet</strong> – see the message above the drawing";
  else if (n) p.innerHTML = `<strong>${esc(st.pending.join(", "))}</strong> – ${n} ${n === 1 ? "solution" : "solutions"}, about ${seconds(1.5 + n * each)}`;
  else p.innerHTML = st.stored && !st.outdated ? "All ticked analyses are solved" : "Tick an analysis in step 7";
  $("run").disabled = !S.ready || !!st.check?.length || !n;
}
function onProgress({ text, done, total }) {
  const p = $("progress"); if (total > 0) { p.querySelector("i").style.transform = `scaleX(${done / total})`; const t = (performance.now() - S.t0) / 1000; p.querySelector("span").textContent = `${done} / ${total}${done > 2 ? `, ${seconds(t / done * (total - done))} left` : ""}`; $("plan").innerHTML = `Solving <strong>${esc(text)}</strong> – keep editing`; }
}
async function run() {
  if (S.running || $("run").disabled) return;
  S.running = true; S.t0 = performance.now(); const n = S.status.solutions; new Int32Array(cancel)[0] = 0;
  $("run").hidden = true; $("stop").hidden = false; $("progress").hidden = false; $("progress").querySelector("i").style.transform = "scaleX(0)"; $("progress").querySelector("span").textContent = ""; $("plan").textContent = "Starting the solver";
  try {
    await startSolver(); const inputs = await editor.call("inputs"); S.t0 = performance.now();
    const r = await solver.call("run", { inputs, processes: Math.min(solver.instances, Math.max(1, n)) });
    if (n >= 8) store.set("tf.pace", r.seconds / n);
    const t = await editor.call("take_results", {}, r.file); takeSync(t); showResults(t.results); renderPlan(); $("cols").classList.toggle("old", !!S.status.outdated); keep(r.file);
    if (document.body.dataset.stage === "drawing") setStage(innerWidth > 1350 ? "split" : "results");
    if (innerWidth <= 820 && !["fields", "plots"].includes(document.body.dataset.pane)) { document.body.dataset.pane = "results"; tabs(); }
  } catch (e) { if (!/cancel/i.test(e.message)) say(`<strong>The run failed.</strong> ${esc(e.message)}`, true); }
  S.running = false; $("run").hidden = false; $("stop").hidden = true; $("progress").hidden = true; renderPlan(); if (steps()[S.step].title === "Analyses") renderForm();
}

// ---------------------------------------------------------------------------------------------- messages
function say(html, bad) { const a = $("alert"); a.hidden = false; a.className = bad ? "bad" : ""; a.innerHTML = html; }
function renderAlert() {
  const st = S.status, a = $("alert"); a.hidden = true;
  if (st.check?.length) { say(`<strong>${esc(st.check[0].replace(/^Geometry error: /, ""))}</strong> `, true); a.append(el("a", { textContent: `Go to ${steps()[S.lastStep].title}`, onclick: () => go(S.lastStep) }), " or ", el("a", { textContent: "undo", onclick: () => undoRedo("undo") }), "."); return; }
  const own = (st.differences || []).filter((x) => x.own);
  if (st.stored && st.outdated && own.length) {
    say("<strong>Inputs changed since these results:</strong> ");
    own.slice(0, 4).forEach((x, i) => { const t = (v) => (x.choices?.find(([c]) => c === v)?.[1] ?? num(v)); a.append(i ? ", " : "", el("a", { innerHTML: `${label(x.label)} ${t(x.old)} → ${t(x.new)}${x.unit ? ` ${esc(x.unit)}` : ""}`, onclick: () => go(stepOf(x.section), key(x)) })); });
    if (own.length > 4) a.append(` and ${own.length - 4} more`);
    a.append(" ", el("button", { textContent: "Restore inputs of the results", onclick: async () => { takeState(await editor.call("restore", { view: S.view })); refreshResults(); } }));
  } else if (st.advice?.length) say(esc(st.advice[0]));
}

// ---------------------------------------------------------------------------------------------- results
async function refreshResults() { const r = await editor.call("results"); if (r.current) showResults(r); else if (!r.stored) { S.results = null; showResults(null); } }
function showResults(r) {
  const out = $("results"); if (r && !r.current) return; S.results = r; document.body.classList.toggle("blank", !r); window.picturesChanged?.(true);
  if (!r) { out.replaceChildren(el("div", { className: "empty" }, el("strong", { textContent: "No results yet" }), "Tick the analyses in step 7 and press Run.")); return; }
  const pin = S.pinned, figures = el("div", { className: "figures" }, ...r.figures.map((f) => {
    const p = pin?.figures.find((x) => x.label === f.label), k = p && p.value ? (f.value / p.value - 1) * 100 : null;
    return el("div", {}, el("span", { textContent: f.label }), el("strong", { textContent: figure(f.value) }), el("small", { textContent: ` ${f.unit}` }), ...(p ? [el("em", { textContent: `${k === null ? "" : `${k >= 0 ? "+" : "−"}${Math.abs(k).toFixed(1)} % `}vs. ${figure(p.value)}` })] : []));
  }));
  const tools = el("div", { className: "tools" }, el("button", { textContent: pin ? "Pin these instead" : "Pin as reference", onclick: () => { S.pinned = r; showResults(r); } }));
  for (const [t, k] of [["Excel", "xlsx"], ["CSV", "csv"]]) tools.append(el("button", { className: "quiet", textContent: t, title: `All tables of these results as ${k === "xlsx" ? "an Excel workbook" : "CSV files"}`, onclick: (e) => exportTables(k, e.target) }));
  if (pin) tools.append(el("button", { textContent: "Unpin", onclick: () => { S.pinned = null; showResults(r); } }), "Dashed lines and percentages compare with the pinned run");
  const groups = new Map; for (const [g, q, v, u] of r.rows) { if (!groups.has(g)) groups.set(g, []); groups.get(g).push([q, v, u]); }
  const table = el("div", { className: "table" }, ...[...groups].map(([g, rows], i) => el("details", { open: i === 1 }, el("summary", { textContent: g }), el("table", {}, el("tbody", {}, ...rows.map(([q, v, u]) => el("tr", {}, el("td", { textContent: q }), el("td", { className: "v", textContent: v }), el("td", { className: "u", textContent: u }))))))));
  const top = out.scrollTop; out.replaceChildren(figures, tools, el("div", { className: "charts" }, ...r.charts.map((c) => withReference(makeChart(c), c, pin?.charts.find((x) => x.id === c.id)))), table); out.scrollTop = top;
}
function withReference(node, c, ref) { // the pinned run as dashed lines in the same axes
  if (!ref || c.kind !== "lines" || ref === c) return node;
  const plot = node.querySelector(".plot"), redraw = plot.redraw;
  plot.redraw = (w) => { const s = plot.querySelector("svg"); redraw(w); const root = plot.querySelector("svg"); if (!root || root === s) return; const lines = [...root.querySelectorAll("path.line")]; const all = c.series.flatMap((x) => x.y), xs = range(values(c.series.map((x) => x.x))); let ys = range(values(all.map((v) => [v]))); if (c.x.unit === "rpm" && ys[0] >= 0) ys = [0, ys[1]]; const room = 0.06 * (ys[1] - ys[0]); ys = [ys[0] === 0 ? 0 : ys[0] - room, ys[1] + room];
    const f = frame(w, c.x, c.y, xs, ys); ref.series.forEach((x) => { const pts = x.x.map((v, i) => [v, x.y[i]]).filter(([, y]) => y !== null && y >= ys[0] && y <= ys[1]).map(([a, b]) => [f.px(a), f.py(b)]); lines[0]?.before(svg("path", { d: pathOf(pts), class: "line ref" })); }); };
  return node;
}

// ---------------------------------------------------------------------------------------------- commands
async function undoRedo(what) { if (busy || !S.ready) return; clearTimeout(syncTimer); takeState(await editor.call(what, { view: S.view })); refreshResults(); }
function setStage(s) { document.body.dataset.stage = s; store.set("tf.stage", s); document.querySelectorAll("#stages button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.s === s)); window.stageShown?.(); }
function tabs() { document.querySelectorAll("#tabs button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.p === document.body.dataset.pane)); }
async function setView(v) { S.view = v; document.querySelectorAll("#views button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === v)); window.stageShown?.(); draw(await editor.call("geometry", { view: v })); fit(); }
function setTheme(light) { document.documentElement.classList.toggle("light", light); $("theme").textContent = light ? "Dark" : "Light"; store.set("tf.light", light); window.stageShown?.(); }
async function saveFile() { const r = await editor.call("save"), a = el("a", { href: URL.createObjectURL(new Blob([r.file])), download: r.name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
async function exportTables(kind, button) { button.disabled = true; try { const r = await editor.call("export", { kind }); const a = el("a", { href: URL.createObjectURL(new Blob([r.bytes])), download: r.name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); } catch (e) { say(`<strong>Nothing was exported.</strong> ${esc(e.message)}`, true); } button.disabled = false; }
async function newMachine() { if (S.running || (S.status.stored && !confirm("Start with a new machine? The results of this one are dropped – save the project first to keep them."))) return; clearTimeout(syncTimer); S.pinned = null; const s = await editor.call("new", { view: S.view }); S.results = null; showResults(null); takeState(s); go(0); }

// ---------------------------------------------------------------------------------------------- the work is kept in this browser
const kept = { // (IndexedDB: nothing leaves the computer; a private window may refuse it)
  open: () => (kept.db ??= new Promise((ok, bad) => { const r = indexedDB.open("torqueforge", 1); r.onupgradeneeded = () => r.result.createObjectStore("work"); r.onsuccess = () => ok(r.result); r.onerror = () => bad(r.error); })),
  async do(mode, f) { try { const t = (await kept.open()).transaction("work", mode), q = f(t.objectStore("work")); return await new Promise((ok) => { t.oncomplete = () => ok(q?.result); t.onerror = t.onabort = () => ok(undefined); }); } catch { return undefined; } },
  get: (k) => kept.do("readonly", (s) => s.get(k)), put: (k, v) => kept.do("readwrite", (s) => (v === undefined ? s.delete(k) : s.put(v, k))),
};
let keepTimer = 0;
function keep(project) { // the inputs a moment after the last change, the results after a run
  if (!S.resumed) return; if (project) kept.put("project", project); else if (!S.status.stored) kept.put("project", undefined);
  clearTimeout(keepTimer); keepTimer = setTimeout(async () => {
    if (busy || wanted || S.dragging) return keep();
    await kept.put("inputs", await editor.call("inputs")); await kept.put("page", { steps: S.steps, types: S.types, inputs: [...S.inputs.values()], status: S.status, geometry: G });
  }, 800);
}
const COMMANDS = [["Run", run, "F5"], ["Undo", () => undoRedo("undo"), "Ctrl Z"], ["Redo", () => undoRedo("redo"), "Ctrl Y"], ["Save project", saveFile, "Ctrl S"], ["Open project", () => $("file").click(), "Ctrl O"], ["New machine", newMachine, ""], ["Show field pictures", () => setStage("fields"), ""], ["Show plots", () => setStage("plots"), ""], ["Fit drawing", fit, ""], ["Show results", () => setStage("results"), ""], ["Show cross-section", () => setStage("drawing"), ""], ["Side by side", () => setStage("split"), ""]];
let hits = [], hit = 0;
function search() {
  const q = $("query").value.trim().toLowerCase().split(/\s+/).filter(Boolean), ok = (t) => q.every((w) => t.toLowerCase().includes(w));
  hits = [...COMMANDS.filter(([t]) => ok(t)).map(([t, f, k]) => ({ t, s: k || "Command", f })), ...steps().map((s, i) => ({ t: s.title, s: `Step`, f: () => go(i) })).filter((x) => ok(x.t)),
    ...[...S.inputs.values()].filter((d) => d.active && stepOf(d.section) > 0 && ok(`${plain(d.label)} ${d.name}`)).map((d) => ({ t: plain(d.label), s: `${steps()[stepOf(d.section)].title} · ${d.choices?.find(([v]) => v === d.value)?.[1] ?? num(d.value)}${d.unit ? ` ${d.unit}` : ""}`, f: () => go(stepOf(d.section), key(d)) }))].slice(0, 40);
  hit = 0; $("hits").replaceChildren(...hits.map((h, i) => el("li", { role: "option", ariaSelected: String(i === 0), onclick: () => pick(i) }, el("span", { textContent: h.t }), el("small", { textContent: h.s }))));
}
function pick(i) { $("palette").close(); hits[i]?.f(); }
$("query").oninput = search;
$("query").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); pick(hit); } else if (e.key.startsWith("Arrow") && hits.length) { e.preventDefault(); const li = $("hits").children; li[hit].ariaSelected = "false"; hit = (hit + (e.key === "ArrowDown" ? 1 : hits.length - 1)) % hits.length; li[hit].ariaSelected = "true"; li[hit].scrollIntoView({ block: "nearest" }); } };
const palette = () => { $("query").value = ""; search(); $("palette").showModal(); };
$("palette").onclick = (e) => { if (e.target === $("palette")) $("palette").close(); };
Object.assign($("search"), { onclick: palette }); $("run").onclick = run; $("undo").onclick = () => undoRedo("undo"); $("redo").onclick = () => undoRedo("redo"); $("fit").onclick = () => (inFields() ? fitField() : fit()); $("new").onclick = newMachine; $("save").onclick = saveFile; $("open").onclick = () => $("file").click();
$("stop").onclick = () => { Atomics.store(new Int32Array(cancel), 0, 1); $("plan").textContent = "Stopping after the solutions in progress"; };
$("machine").onclick = () => { document.body.dataset.pane = "form"; tabs(); go(0); }; $("theme").onclick = () => setTheme(!document.documentElement.classList.contains("light"));
$("file").onchange = async () => { const f = $("file").files[0]; if (!f) return; $("file").value = ""; const b = new Uint8Array(await f.arrayBuffer()); try { const s = await editor.call("open_project", { view: S.view }, b); S.results = null; showResults(null); takeState(s); if (s.results.current || s.results.stored) keep(b); } catch (e) { say(`<strong>The project was not opened.</strong> ${esc(e.message)}`, true); } };
document.querySelectorAll("#stages button").forEach((b) => { b.onclick = () => setStage(b.dataset.s); }); document.querySelectorAll("#views button").forEach((b) => { b.onclick = () => setView(b.dataset.v); }); document.querySelectorAll("#tabs button").forEach((b) => { b.onclick = () => { document.body.dataset.pane = b.dataset.p; tabs(); window.stageShown?.(); }; });
addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase(), c = e.ctrlKey || e.metaKey, f = e.key === "F5" || (c && e.key === "Enter") ? run : !c ? null : k === "k" ? palette : k === "s" ? saveFile : k === "o" ? () => $("file").click() : k === "z" && !e.shiftKey ? () => undoRedo("undo") : k === "y" || k === "z" ? () => undoRedo("redo") : e.key === "PageDown" ? () => go(S.step + 1) : e.key === "PageUp" ? () => go(S.step - 1) : null;
  if (f) { e.preventDefault(); if (document.activeElement?.closest?.(".field")) document.activeElement.dispatchEvent(new Event("change")); f(); }
});

// ---------------------------------------------------------------------------------------------- start: the page first, Python behind it
setTheme(store.get("tf.light", false)); setStage(store.get("tf.stage", innerWidth > 1350 ? "split" : "drawing")); tabs(); showResults(null); document.querySelector("[data-v=pole]").setAttribute("aria-pressed", "true");
const started = performance.now(); editor.events.fatal = fatal;
editor.events.ready = () => { S.ready = true; S.startup = (performance.now() - started) / 1000; };
(async () => {
  const [page, inputs, project] = await Promise.all(["page", "inputs", "project"].map(kept.get));
  try { takeState(page); } catch { takeState(await (await fetch("ui_start.json")).json()); } S.painted = (performance.now() - started) / 1000;
  let s; // (edits made meanwhile follow in the queue)
  try { s = inputs ? await editor.call("resume", { inputs, project: !!project, view: S.view }, project) : await editor.call("set_type", { type_id: S.status.type, view: S.view }); }
  catch (e) { console.warn(e); s = await editor.call("new", { view: S.view }); }
  S.ready = S.resumed = true; if (busy || wanted) { takeStatus(s.status); if (s.results?.current) showResults(s.results); } else takeState(s);
  stageShown(); startSolver().catch(fatal);
})();
