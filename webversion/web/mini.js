"use strict";
// The minimal front: the same core as ui.js / ui_fields.js, with icons, few inputs at first, explanations on request.
// Three layouts: canvas (drawing everywhere, inputs float), tap (click a part of the machine), sheet (plain list beside it).
const ICON = {
  topology: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3.2"/><path d="M12 3v3.4M12 17.6V21M3 12h3.4M17.6 12H21"/>',
  geometry: '<path d="M3.5 15.5l12-12 5 5-12 12z"/><path d="M7 12l2 2M10 9l2.6 2.6M13 6l2 2"/>',
  winding: '<path d="M4 17c0-14 5-14 5-4s-3 7-1.5 2S12 3 13 13s-3 7-1.5 2S16 3 17 13c.4 4 1.300 4 3 4"/>',
  materials: '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3.500 12.500L12 17l8.500-4.500M3.500 16.500L12 21l8.500-4.500"/>',
  operating: '<path d="M4 17a9 9 0 1116 0"/><path d="M12 14l4-5"/><circle cx="12" cy="14" r="1.400"/>',
  cooling: '<path d="M12 3v18M4.200 7.500l15.600 9M19.800 7.500l-15.600 9M9.500 4.500L12 7l2.500-2.500M9.500 19.500L12 17l2.500 2.500"/>',
  analyses: '<path d="M4 6l1.500 1.500L8 5M4 12.500L5.500 14 8 11.500M4 19l1.500 1.500L8 18M11.500 6.500H20M11.500 13H20M11.500 19.500H20"/>',
  losses: '<path d="M12 3c1 4 5.500 5.500 5.500 11a5.500 5.500 0 01-11 0c0-2.500 1.500-3.500 2-5.500 1.800.7 2.500 1.500 3 3C13 8.500 12.500 6 12 3z"/>',
  calibration: '<path d="M5 4v16M12 4v16M19 4v16"/><path d="M3 9h4M10 15h4M17 7h4"/>',
  mesh: '<path d="M3 19L12 4l9 15zM7.500 11.500h9L12 19z"/>',
  undo: '<path d="M8 5L4 9l4 4"/><path d="M4 9h10a5.500 5.500 0 010 11h-4"/>', redo: '<path d="M16 5l4 4-4 4"/><path d="M20 9H10a5.500 5.500 0 000 11h4"/>',
  new: '<path d="M6 3h8l4 4v14H6z"/><path d="M12 10.500v6M9 13.500h6"/>', open: '<path d="M3 19V6h6l2 2.500h8V11"/><path d="M3 19l3-8h16l-3 8z"/>', save: '<path d="M12 4v11M7.500 11l4.500 4.500 4.500-4.500M4 20h16"/>',
  search: '<circle cx="10.500" cy="10.500" r="6"/><path d="M15 15l5.500 5.500"/>', help: '<circle cx="12" cy="12" r="9"/><path d="M9.500 9.500a2.500 2.500 0 114 2c-1 .7-1.500 1.200-1.500 2.300M12 16.800v.2"/>',
  dark: '<path d="M19.500 14.500A8 8 0 019.500 4.500a8 8 0 1010 10z"/>', light: '<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.600 5.600L7 7M17 17l1.400 1.400M18.400 5.600L17 7M7 17l-1.400 1.400"/>',
  full: '<path d="M3.500 5h17v14h-17zM3.500 9h17M9.500 9v10"/>', more: '<path d="M5.500 9.500L12 16l6.500-6.500"/>', less: '<path d="M5.500 15L12 8.500l6.500 6.500"/>', close: '<path d="M6 6l12 12M18 6L6 18"/>', restore: '<path d="M4 5v5h5"/><path d="M4.500 10A8 8 0 1112 20"/>',
  canvas: '<path d="M3.500 4.500h17v15h-17z"/><path d="M6.500 8h4v8h-4z"/>', tap: '<path d="M9.500 13V5.500a1.500 1.500 0 013 0V11l5 1.200c1 .3 1.500 1 1.300 2L18 19.500h-7L7 14.500c1-1 2-.5 2.500.500"/>', sheet: '<path d="M3.500 4.500h17v15h-17zM14 4.500v15M16.500 8.500H18M16.500 12H18M16.500 15.500H18"/>',
  drawing: '<path d="M4 20V9.500A14 14 0 0114.500 20z"/><path d="M4 4a16 16 0 0116 16"/>', results: '<path d="M5 20v-7M12 20V5M19 20v-10"/>', field: '<circle cx="12" cy="12" r="3"/><path d="M5.500 7a9 9 0 000 10M18.500 7a9 9 0 010 10M8 4.500a14 14 0 018 0M8 19.500a14 14 0 008 0"/>', plots: '<path d="M4 4v16h16"/><path d="M7 14c2-8 4-8 6-3s4 4 6-3"/>',
  pole: '<path d="M12 20L4.500 8.500a13.500 13.500 0 0115 0z"/>', ring: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/>', fit: '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>', vector: '<path d="M5 19C5 9 19 15 19 5"/><path d="M3 17h4v4H3zM17 3h4v4h-4z"/>',
  run: '<path d="M8 5l11 7-11 7z" fill="currentColor"/>', done: '<path d="M5.500 12.500l4.500 4.500L18.500 8"/>', stop: '<path d="M7 7h10v10H7z" fill="currentColor"/>', pause: '<path d="M8 5v14M16 5v14"/>', lines: '<path d="M4 7c5-4 11 4 16 0M4 12c5-4 11 4 16 0M4 17c5-4 11 4 16 0"/>', pin: '<path d="M9 4h6l-1 6 3 3H7l3-3zM12 13v7"/>', table: '<path d="M4 5h16v14H4zM4 10h16M10 5v14"/>', warn: '<path d="M12 4l9 16H3z"/><path d="M12 10v4.500M12 17v.2"/>',
};
const icon = (n) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICON[n]}</svg>`;
function dress(e, name, tip) { e.innerHTML = icon(name); if (tip) { e.dataset.tip = tip; e.setAttribute("aria-label", tip); } return e; }
const iconButton = (name, tip, onclick, props = {}) => dress(el("button", { onclick, ...props }), name, tip);
document.querySelectorAll("[data-icon]").forEach((e) => dress(e, e.dataset.icon, e.dataset.tip));

const STEP = { Topology: "topology", Geometry: "geometry", Windings: "winding", Materials: "materials", "Operating Point": "operating", Cooling: "cooling", Analyses: "analyses", "Loss Models": "losses", Calibration: "calibration", Mesh: "mesh" };
// the inputs shown at first (all others behind the arrow at the end of the list)
const MAIN = new Set(`slot_shape stator_outer_radius stator_inner_radius air_gap pole_pairs slots stack_length slot_opening_width slot_depth tooth_width slot_width rotor_outer_radius v_angle magnet_width magnet_thickness bridge_width center_web_width pole_width pole_height barrier_count sleeve_thickness
  turns_per_coil coil_span conductor_shape strands_in_hand parallel_paths connection copper_fill_factor field_turns_per_pole field_copper_fill_factor stator_steel_grade rotor_steel_grade magnet_grade winding_conductor field_conductor
  speed dc_link_voltage max_speed phase_current current_angle max_phase_current winding_temperature field_current max_field_current magnet_temperature ambient_temperature water_jacket oil_spray shaft_cooling water_jacket_flow water_jacket_inlet_temperature housing_to_ambient
  iron_loss_evaluation mechanical_losses model_extent mesh_quality rotation_steps_per_60deg`.split(/\s+/));
const M = { look: store.get("tf.look", "canvas"), all: false, part: null, at: null, show: new Set() }, small = () => innerWidth <= 820;
{ const q = new URLSearchParams(location.search).get("look"); if (["canvas", "tap", "sheet"].includes(q)) M.look = q; }
const main = (d) => MAIN.has(d.name) || M.show.has(key(d));

// ---------------------------------------------------------------------------------------------- which inputs
const PART = { stator: ["stator"], rotor: ["rotor"], winding: ["winding", "excitation"], airgap: ["stator"], magnets: ["materials.magnets", "rotor"], shaft: ["materials.shaft", "rotor"], field: ["field"] };
const MATERIAL = { stator: "stator_steel_grade", rotor: "rotor_steel_grade", magnets: "magnet_grade", winding: "winding_conductor" };
function groups() {
  if (M.part) {
    let list = PART[M.part.id].flatMap(of); const grade = [...S.inputs.values()].find((d) => d.name === MATERIAL[M.part.id] && d.active);
    if (M.part.id === "airgap") list = list.filter((d) => /air_gap/.test(d.name)); else if (M.part.id === "magnets") list = list.filter((d) => d.section !== "rotor" || /magnet|v_angle|pole_arc/.test(d.name));
    return [["", grade ? [grade, ...list.filter((d) => d !== grade)] : list]];
  }
  return steps()[S.step].sections.map((x) => [x.title, of(x.id)]).filter(([, l]) => l.length);
}
renderForm = function (keep) {
  const s = steps()[S.step], form = $("form"), active = document.activeElement, title = M.part ? M.part.title : s.title;
  let list = [], hidden = 0;
  if (M.part || !["Topology", "Analyses"].includes(s.title)) {
    list = groups(); const few = list.flatMap(([, l]) => l).filter(main).length;
    if (!M.all && few) { const n = list.flatMap(([, l]) => l).length; list = list.map(([t, l]) => [t, l.filter(main)]).filter(([, l]) => l.length); hidden = n - few; }
  }
  const now = list.flatMap(([, l]) => l).map(key).join(), top = form.scrollTop;
  if (keep && now && now === form.dataset.keys) { // same inputs: only their values
    for (const [, l] of list) for (const d of l) { const i = rowOf(d)?.querySelector("input,select"); if (!i || i === active) continue; if (i.type === "checkbox") i.checked = !!d.value; else if (d.choices) i.selectedIndex = d.choices.findIndex(([v]) => String(v) === String(d.value)); else i.value = num(d.value) ?? ""; }
    return;
  }
  form.dataset.keys = now;
  $("panel-head").replaceChildren(el("h1", { textContent: title }), el("p", { textContent: M.part ? "" : ABOUT[title] || "" }), iconButton("close", "Close", close, { className: "shut" }));
  if (!M.part && s.title === "Topology") form.replaceChildren(typeList());
  else if (!M.part && s.title === "Analyses") form.replaceChildren(...analyses());
  else {
    const one = list.length < 2; form.replaceChildren(...list.flatMap(([t, l]) => [...(one || !t ? [] : [el("h2", { textContent: t })]), ...l.map(field)]));
    if (hidden || M.all) form.append(iconButton(M.all ? "less" : "more", M.all ? "Fewer inputs" : `${hidden} more inputs`, () => { M.all = !M.all; renderForm(); }, { className: "rest" }));
  }
  S.helped = null; form.scrollTop = keep ? top : 0; if (keep && active?.id) $(active.id)?.focus(); place();
};
// machine types: one row of choices per level
typeList = function () {
  const box = el("div", { className: "types" }), all = S.types.map((t) => ({ id: t.id, p: t.path.split(" › ") })), now = all.find((t) => t.id === S.status.type) || all[0], path = M.path || now.p;
  for (let k = 0, base = all; k < 6; k++) {
    const names = [...new Set(base.map((t) => t.p[k]).filter(Boolean))]; if (!names.length) break;
    const chosen = names.includes(path[k]) ? path[k] : null, row = el("div", { className: "chips" });
    for (const n of names) {
      const b = el("button", { textContent: n, onclick: async () => {
        const fit = base.filter((t) => t.p[k] === n), same = (t) => t.p.filter((x, i) => i > k && now.p[i] === x).length, best = fit.reduce((a, t) => (same(t) > same(a) ? t : a)); // the rest of the path stays where it exists
        row.classList.add("wait"); M.path = null; takeState(await editor.call("set_type", { type_id: best.id, view: S.view })); refreshResults();
      } });
      b.setAttribute("aria-pressed", n === chosen); row.append(b);
    }
    if (names.length > 1) box.append(row); base = base.filter((t) => t.p[k] === chosen);
  }
  return box;
};
const analyses0 = analyses;
analyses = function () { // options of the ticked ones only behind the arrow
  const out = analyses0(); let any = false;
  for (const a of out) { const name = a.querySelector("label span"), full = name.textContent; name.textContent = full.replace(/\s*\(.*\)$/, "").replace(/^Mechanics: /, "").replace(/^\w/, (c) => c.toUpperCase()); name.title = full; const sub = a.querySelector(".sub"), st = a.querySelector(".state"); if (st.textContent) { st.dataset.tip = st.textContent; st.textContent = ""; } if (sub) { any = true; if (!a.querySelector("input").checked) { sub.remove(); continue; } sub.hidden = !M.all; } }
  return any ? [...out, iconButton(M.all ? "less" : "more", M.all ? "Hide the options" : "Options", () => { M.all = !M.all; renderForm(); }, { className: "rest" })] : out;
};
more = ((f) => function (row, d, short) { if (document.body.classList.contains("explain") || !short) f(row, d, false); })(more);

// ---------------------------------------------------------------------------------------------- opening and closing the inputs
const picked = (la) => shapes.forEach((s, i) => s.classList.toggle("picked", !!la && G.layers[i].part === la.part && G.layers[i].title === la.title));
function close() { M.part = null; picked(); document.body.classList.add("closed"); renderRail(); place(); }
function show() { document.body.classList.remove("closed"); renderRail(); place(); }
const isOpen = () => !document.body.classList.contains("closed");
const go0 = go;
go = function (i, focus) { M.part = null; M.path = null; if (focus && !MAIN.has(focus.split("/")[1])) M.show.add(focus); document.body.classList.remove("closed"); M.at = null; go0(i, focus); document.body.dataset.pane = document.body.dataset.stage; place(); };
renderRail = function () {
  const bad = S.status.check?.length ? S.lastStep : -1, changed = new Set((S.status.differences || []).filter((x) => x.own).map((x) => stepOf(x.section)));
  $("rail").replaceChildren(...steps().map((s, i) => {
    const b = iconButton(STEP[s.title] || "materials", s.title, () => (isOpen() && S.step === i && !M.part && M.look !== "sheet" ? close() : go(i)), { className: i >= DESIGN ? "rare" : "" });
    b.dataset.step = s.title; if (i === S.step && isOpen() && !M.part) b.setAttribute("aria-current", "step");
    if (i === bad) b.append(el("i", { className: "bad" })); else if (changed.has(i)) b.append(el("i", { className: "changed" })); return b;
  }));
};
openPart = function (la) {
  const id = la.part === "airgap" ? "airgap" : /phase|coil|conductor/i.test(la.title) ? "winding" : /magnet/i.test(la.title) ? "magnets" : /shaft/i.test(la.title) ? "shaft" : PART[la.part] ? la.part : "rotor";
  const field = /field|excitation/i.test(la.title) && of("field").length; M.at = [grab?.x ?? innerWidth / 2, grab?.y ?? innerHeight / 2]; const use = field ? "field" : id;
  const list = PART[use].flatMap(of); if (!list.length) return;
  S.step = Math.max(stepOf(list[0].section), 1); M.part = { id: use, title: use === "airgap" ? "Air gap" : use === "winding" ? "Winding" : use === "magnets" ? "Magnets" : use === "field" ? "Field winding" : use[0].toUpperCase() + use.slice(1) }; M.all = false; picked(la); show(); renderForm();
};
$("drawing").addEventListener("pointerup", (e) => { if (M.look !== "sheet" && isOpen() && grab && !grab.moved && !grab.target?.dataset?.i) close(); });
function place() { // tap: the inputs beside the part
  const p = $("panel"); p.style.left = p.style.top = ""; if (M.look !== "tap" || small() || !isOpen() || !M.part || !M.at) return;
  const r = p.getBoundingClientRect(), [x, y] = M.at; p.style.left = `${x + 24 + r.width > innerWidth - 12 ? Math.max(12, x - r.width - 24) : x + 24}px`; p.style.top = `${Math.min(Math.max(64, y - 60), Math.max(64, innerHeight - r.height - 84))}px`;
}

// ---------------------------------------------------------------------------------------------- few words
renderPlan = function () {
  const st = S.status, p = $("plan"), n = st.solutions || 0; if (S.running) return; const t = 1.5 + n * store.get("tf.pace", 0.18);
  p.textContent = !S.ready ? "…" : st.check?.length ? "" : n ? `≈ ${seconds(t)}` : ""; $("run").dataset.tip = !S.ready ? "Starting" : st.check?.length ? "The inputs cannot be solved yet" : n ? `Run ${st.pending.join(", ")} – ${n} solutions (F5)` : st.stored && !st.outdated ? "Everything ticked is solved" : "Tick an analysis first";
  $("run").disabled = !S.ready || !!st.check?.length || !n; const ok = !!(S.ready && !n && st.stored && !st.outdated && S.results); if (ok !== $("run").classList.contains("done")) { $("run").classList.toggle("done", ok); $("run").innerHTML = icon(ok ? "done" : "run"); }
};
onProgress = function ({ text, done, total }) {
  if (!(total > 0)) return; const t = (performance.now() - S.t0) / 1000, b = $("stop"); b.style.setProperty("--p", `${done / total * 360}deg`); b.dataset.tip = `Stop – ${text}`; $("plan").textContent = done > 2 ? seconds(t / done * (total - done)) : "…";
};
renderAlert = function () {
  const st = S.status, a = $("alert"); a.hidden = true; a.replaceChildren(); a.className = "";
  if (st.check?.length) { a.hidden = false; a.className = "bad"; a.append(el("span", { textContent: st.check[0].replace(/^Geometry error: /, "") }), iconButton("undo", "Undo", () => undoRedo("undo"))); return; }
  const own = (st.differences || []).filter((x) => x.own);
  if (st.stored && st.outdated && own.length) { const t = (x, v) => x.choices?.find(([c]) => c === v)?.[1] ?? num(v), text = own.slice(0, 6).map((x) => `${plain(x.label)} ${t(x, x.old)} → ${t(x, x.new)} ${x.unit || ""}`).join(" · "); a.hidden = false; a.className = "old"; a.append(el("span", { textContent: "Outdated" }), iconButton("restore", `Back to the inputs of these results: ${text}`, async () => { takeState(await editor.call("restore", { view: S.view })); refreshResults(); })); return; }
  if (st.advice?.length) { a.hidden = false; a.className = "note"; a.append(iconButton("warn", st.advice[0], () => { a.classList.toggle("open"); }), el("span", { textContent: st.advice[0] })); }
};
const showResults0 = showResults;
showResults = function (r) {
  showResults0(r); renderPlan(); const out = $("results"), t = out.querySelector(".tools"); out.querySelectorAll("details").forEach((d) => { d.open = false; }); if (!t) return;
  for (const b of t.querySelectorAll("button")) { const [n, tip] = { Excel: ["table", "All tables as Excel workbook"], CSV: ["save", "All tables as CSV files"], Unpin: ["close", "Remove the reference"] }[b.textContent] || ["pin", S.pinned ? "Compare with these instead" : "Keep as reference for the next run"]; dress(b, n, tip); }
  for (const x of [...t.childNodes]) if (x.nodeType === 3) x.remove();
};
const setStage0 = setStage;
setStage = function (s) { s = s === "split" ? "results" : s; document.body.dataset.pane = s; setStage0(s); if (small() && isOpen() && s !== "drawing") close(); };
setTheme = function (light) { document.documentElement.classList.toggle("light", light); dress($("theme"), light ? "dark" : "light", light ? "Dark" : "Light"); store.set("tf.light", light); window.stageShown?.(); };
const setView0 = setView; setView = function (v) { return setView0(v); };
new MutationObserver(() => { const b = $("f-run"), on = b.textContent.trim(); if (on === "Pause" || on === "Animate") dress(b, on === "Pause" ? "pause" : "run", on); }).observe($("f-run"), { childList: true });
dress($("f-run"), "run", "Animate");

function setLook(l) {
  M.look = l; store.set("tf.look", l); document.body.dataset.look = l; const next = { canvas: "tap", tap: "sheet", sheet: "canvas" }[l]; dress($("look"), l, `Layout: ${{ canvas: "canvas", tap: "tap a part", sheet: "list" }[l]} – click for the next one`);
  M.part = null; if (l === "sheet" && !small()) { if (S.step === 0 && S.ready !== undefined) S.step = 1; show(); } else close(); $("look").onclick = () => setLook(next); if (S.steps.length) renderForm(); setTimeout(() => { fit(); window.stageShown?.(); }, 30);
}
$("help").onclick = () => { const on = document.body.classList.toggle("explain"); $("help").setAttribute("aria-pressed", on); S.helped = null; if (!on) document.querySelectorAll(".more").forEach((m) => m.remove()); };
$("help").onpointerdown = (e) => e.preventDefault(); // (the input stays active: its explanation follows at once)
$("help").addEventListener("click", () => { const row = document.activeElement?.closest?.(".field"), d = row && S.inputs.get(row.dataset.key); if (d?.help) { S.helped = row; more(row, d, true); } });
$("machine").onclick = () => (isOpen() && S.step === 0 ? close() : go(0));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && isOpen() && M.look !== "sheet" && !$("palette").open) close(); });

// ---------------------------------------------------------------------------------------------- names of the icons
const tipbox = $("tipbox"); let tipTimer = 0;
document.addEventListener("pointerover", (e) => {
  const b = e.target.closest?.("[data-tip]"); clearTimeout(tipTimer); tipbox.hidden = true; if (!b || e.pointerType === "touch") return;
  tipTimer = setTimeout(() => { if (!b.isConnected) return; tipbox.textContent = b.dataset.tip; tipbox.hidden = false; const r = b.getBoundingClientRect(), t = tipbox.getBoundingClientRect(), side = b.closest("#rail") && document.body.dataset.look === "canvas" && !small();
    tipbox.style.left = `${side ? r.right + 10 : Math.min(Math.max(8, r.left + r.width / 2 - t.width / 2), innerWidth - t.width - 8)}px`; tipbox.style.top = `${side ? r.top + r.height / 2 - t.height / 2 : r.bottom + 8 + t.height > innerHeight ? r.top - t.height - 8 : r.bottom + 8}px`; }, 250);
});
document.addEventListener("pointerdown", () => { clearTimeout(tipTimer); tipbox.hidden = true; });

setTheme(store.get("tf.light", true)); setStage("drawing"); setLook(M.look); showResults(S.results); if (S.steps.length) { renderRail(); renderAlert(); renderPlan(); }
