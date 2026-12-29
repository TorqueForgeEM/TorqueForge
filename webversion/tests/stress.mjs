// Random use of the full version (app.html) in a browser without a window: real mouse and key events, every error is collected.
//   node tests/stress.mjs <seed> <minutes> [port=8793] [actions.json]   ->  out/stress/<seed>.jsonl (+ pictures)
// The page must be served from this computer (serve.py <port>). The browser gets a profile of its own (temporary folder).
import { spawn } from "child_process"; import fs from "fs"; import os from "os"; import path from "path";
const [seed = "1", minutes = "5", port = "8793", start = ""] = process.argv.slice(2), dir = "out/stress"; fs.mkdirSync(dir, { recursive: true });
const exe = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"].find(f => fs.existsSync(f));
const prof = fs.mkdtempSync(path.join(os.tmpdir(), "tfstress-")), out = fs.createWriteStream(`${dir}/${seed}.jsonl`);
let r = [...seed].reduce((a, c) => a * 31 + c.charCodeAt(0) | 0, 7) >>> 0; const rnd = () => { r = r + 0x6D2B79F5 >>> 0; let t = Math.imul(r ^ r >>> 15, 1 | r); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const int = (n) => Math.floor(rnd() * n), pick = (l) => l[int(l.length)], sleep = (ms) => new Promise(ok => setTimeout(ok, ms));
const br = spawn(exe, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${prof}`, "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1500,950", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const url = await new Promise((ok, bad) => { let s = ""; br.stderr.on("data", d => { s += d; const m = /ws:\/\/\S+/.exec(s); if (m) ok(m[0]); }); br.on("exit", () => bad(Error("browser: " + s))); });
const ws = new WebSocket(url); await new Promise(ok => ws.onopen = ok); let no = 0; const wait = new Map(), trace = []; let step = 0, errors = 0; const seen = new Map();
const send = (method, params = {}, sessionId = S) => new Promise((ok, bad) => { const id = ++no; wait.set(id, [ok, bad, method]); ws.send(JSON.stringify({ id, method, params, sessionId })); });
let S; const log = (o) => out.write(JSON.stringify({ step, t: Math.round(performance.now() / 1000), ...o }) + "\n");
let shots = 0; async function shot(name) { try { const p = await Promise.race([send("Page.captureScreenshot", { format: "jpeg", quality: 60 }), sleep(5000)]); if (p) fs.writeFileSync(`${dir}/${seed}_${name}.jpg`, Buffer.from(p.data, "base64")); } catch { /* gone */ } }
function error(kind, text) { const key = kind + text.replace(/\d+/g, "#").split("\n").slice(-3).join("|"), n = (seen.get(key) || 0) + 1; seen.set(key, n); errors++; if (n > 2) return; log({ error: kind, text: text.slice(0, 6000), before: trace.slice(-12) }); if (shots++ < 25) shot(`e${step}`); }
let py = []; const text = (a) => a.map(x => x.value !== undefined ? String(x.value) : x.description || JSON.stringify(x.preview?.properties?.map(p => [p.name, p.value]) ?? x.type)).join(" ");
let tb = null; function line(t) { py.push(t); if (t.startsWith("HANDLED")) return log({ handled: t.slice(8), before: trace.slice(-4) }); if (/Traceback|^\s+File |^\s+[\^~]|During handling|direct cause/.test(t) || tb) { tb = tb || []; tb.push(t); if (/^[\w.]+(Error|Exception|Interrupt|Exit|Warning)\b/.test(t) && !/^\s/.test(t)) { const s = tb.join("\n"); tb = null; if (!/RuntimeError: Cancelled/.test(s)) error("python", s); } else if (tb.length > 120) { error("python", tb.join("\n")); tb = null; } } else if (/Warning/.test(t)) error("warning", t); }
ws.onmessage = ({ data }) => { const m = JSON.parse(data); if (m.id) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w[1](Error(w[2] + ": " + m.error.message)) : w[0](m.result); return; }
  const p = m.params; if (m.method === "Runtime.consoleAPICalled") { const t = text(p.args); if (t.startsWith("py ")) for (const l of t.slice(3).split("\n")) line(l); else if (p.type === "error" || p.type === "warning") error("page " + p.type, t); }
  else if (m.method === "Runtime.exceptionThrown") error("page exception", p.exceptionDetails.exception?.description || p.exceptionDetails.text);
  else if (m.method === "Inspector.targetCrashed") { error("crash", "the page crashed"); finish(1); } else if (m.method === "Page.javascriptDialogOpening") send("Page.handleJavaScriptDialog", { accept: true }).catch(() => {});
  else if (m.method === "Page.fileChooserOpened") chooser = p;
  else if (m.method === "Target.targetCreated" && p.targetInfo.type === "page" && S && p.targetInfo.targetId !== tid) { log({ tab: p.targetInfo.url.slice(0, 80) }); setTimeout(() => send("Target.closeTarget", { targetId: p.targetInfo.targetId }, undefined).catch(() => {}), 1500); } }; // (a PDF in a tab of its own hides the program)
let chooser = null, tid;
const { targetInfos } = await send("Target.getTargets", {}, undefined), _t = tid = targetInfos.find(t => t.type === "page").targetId; S = (await send("Target.attachToTarget", { targetId: tid, flatten: true }, undefined)).sessionId;
await send("Target.setDiscoverTargets", { discover: true }, undefined); for (const d of ["Runtime", "Page", "Inspector"]) await send(d + ".enable"); fs.mkdirSync(`${prof}/dl`); await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: path.join(prof, "dl") }, undefined); await send("Page.setInterceptFileChooserDialog", { enabled: true });
await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 900, deviceScaleFactor: 1, mobile: false });
const js = async (code, ms = 120000) => { const q = send("Runtime.evaluate", { expression: code, awaitPromise: true, returnByValue: true }); const v = await Promise.race([q, sleep(ms).then(() => null)]); if (!v) throw Error("no answer of the page"); if (v.exceptionDetails) throw Error(v.exceptionDetails.exception?.description || v.exceptionDetails.text); return v.result.value; };
// the program answers a line of Python: how long it took [ms], or -1
const ping = (code = "pass", ms = 90000) => js(`(async()=>{const t=performance.now(),n=logs.length;emit(0,"app",["py",${JSON.stringify(code)}]);while(performance.now()-t<${ms}){await new Promise(r=>setTimeout(r,8));for(let i=n;i<logs.length;i++)if(logs[i]==="ok")return performance.now()-t;}return -1})()`, ms + 20000);
const mouse = (type, x, y, o = {}) => send("Input.dispatchMouseEvent", { type, x, y, button: "none", ...o });
const click = async (x, y, n = 1, button = "left", modifiers = 0) => { await mouse("mouseMoved", x, y); for (let i = 1; i <= n; i++) { await mouse("mousePressed", x, y, { button, clickCount: i, modifiers, buttons: 1 }); await mouse("mouseReleased", x, y, { button, clickCount: i, modifiers }); } };
const VK = { Enter: 13, Escape: 27, Tab: 9, ArrowUp: 38, ArrowDown: 40, ArrowLeft: 37, ArrowRight: 39, PageUp: 33, PageDown: 34, Home: 36, End: 35, Delete: 46, Backspace: 8, F1: 112, F2: 113, F4: 115, F5: 116, " ": 32 };
const key = async (k, modifiers = 0) => { const code = VK[k] || k.toUpperCase().charCodeAt(0), t = k === "Enter" ? "\r" : k.length === 1 && !(modifiers & 6) ? k : undefined; await send("Input.dispatchKeyEvent", { type: t ? "keyDown" : "rawKeyDown", key: k, windowsVirtualKeyCode: code, text: t, modifiers }); await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, windowsVirtualKeyCode: code, modifiers }); };
const type = (t) => send("Input.insertText", { text: t });
let ended = false; async function finish(code) { if (ended) return; ended = true; log({ done: 1, errors, kinds: [...seen].map(([k, n]) => [n, k.slice(0, 200)]) }); out.end(); try { ws.close(); } catch { /* gone */ } br.kill(); await sleep(1500); try { fs.rmSync(prof, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 }); } catch { /* the browser still ends */ } console.log(`seed ${seed}: ${step} steps, ${errors} errors, ${seen.size} kinds`); process.exit(code); }
process.on("unhandledRejection", async (e) => { error("harness", String(e.stack || e)); await finish(2); });
// ---- the program
await send("Page.navigate", { url: `http://127.0.0.1:${port}/app.html?test=${pick(["light", "dark"])}&workers=2` });
async function boot() {
for (let i = 0; i < 180; i++) { await sleep(1000); if (await js("typeof started!=='undefined'&&started&&typeof runPy==='function'").catch(() => false)) break; }
if (await ping("import app_window; app_window._go_on(w); m=type(w); u=m._update_modified; m._update_modified=lambda s:(u(s),app_window._keep_soon())[0]\nimport torqueforge.gui.window_common as wc, sys\nfor mod in list(sys.modules.values()):\n    if getattr(mod,'log_exception',None) is wc.log_exception: mod.log_exception=lambda e: print('HANDLED', type(e).__name__, str(e)[:200].replace(chr(10),' ')) or ''") < 0) { error("start", "no answer"); await finish(1); }
}
await boot();
// what can be used right now: [kind, what it says, x, y, name, more]
const LIST = `(()=>{const o=[],see=(e)=>{const r=e.getBoundingClientRect(),x=Math.max(r.left,0)+(Math.min(r.right,innerWidth)-Math.max(r.left,0))/2,y=Math.max(r.top,0)+(Math.min(r.bottom,innerHeight)-Math.max(r.top,0))/2;if(r.width<3||r.height<3||x<0||y<0||x>innerWidth||y>innerHeight)return null;const h=document.elementFromPoint(x,y);return h&&(e.contains(h)||h.contains(e)&&h.wd===e.wd)?[x,y,r.width,r.height]:null};
for(const e of document.querySelectorAll(".menu .x-item:not(.off),.drop>div:not(.off):not(.sep)")){const p=see(e);if(p)o.push(["item",e.textContent.slice(0,60),...p,"",0])}
if(o.length)return o;for(const w of all.values()){if(!/^(button|check|radio|line|spin|combo|slider|table|list|tree|tabbar|text|gl|toolbar|group|w|label|split)$/.test(w.k)||!w.el.isConnected||w.el.closest(".disabled"))continue;
if(w.k==="tabbar"){for(const e of w.el.querySelectorAll(".x-tab:not(.off)")){const p=see(e);if(p)o.push(["tab",e.textContent||e.getAttribute("aria-label")||"",...p,w.s.n||"",0])}continue}
if(w.k==="toolbar"){for(const e of w.el.querySelectorAll(".act:not(.off)")){const p=see(e);if(p)o.push(["act",e.dataset.tip||e.textContent,...p,"",0])}continue}
if(w.k==="split"){for(const e of w.hs||[]){const p=see(e);if(p)o.push(["handle","",...p,"",0])}continue}
if((w.k==="w"||w.k==="label")&&!(w.s.ev&&/[mMdw]/.test(w.s.ev)))continue;const p=see(w.el);if(p)o.push([w.k==="w"||w.k==="label"?"canvas":w.k,(w.s.t||w.s.aria||w.s.tip||w.s.items?.[w.s.cur_]?.[0]||"").toString().slice(0,60),...p,w.s.n||"",w.id])}
return o})()`;
const WEIGHT = { item: 5, button: 3, check: 2, radio: 3, line: 1, spin: 2.2, combo: 3, slider: 1, table: 2, list: 2, tree: 1.5, tab: 5, text: .3, gl: 1.5, act: 2, group: .5, canvas: 1.5, handle: .3 };
const NUM = ["0", "-1", "1", "2", "3", "7", "12", "1e9", "abc", "", "12,5", "0.0001", "-0", "99999999999999", "1.5.2", "50", "150", " 8 ", "+4", "1e-12", "nan", "inf", "\u0665", "100"], TXT = ["", "a", "Name <b>x</b> & \"q\"", "\u00e4\u00f6\u00fc\u00df \u4e2d \ud83d\ude00", "../../x", "x".repeat(300), "3*4", "CON", "m1.tqf", "%s {0} \\n"];
const rows = async (id, cls) => js(`(()=>{const w=W(${id});if(!w)return null;const l=[...w.sc.querySelectorAll("${cls}")].map(e=>{const r=e.getBoundingClientRect(),v=w.sc.getBoundingClientRect();return[r.left+Math.min(r.width/2,60),r.top+r.height/2,r.top>=v.top-2&&r.bottom<=v.bottom+2]}).filter(r=>r[2]);return l})()`);
async function act() {
  const l = await js(LIST); const runs = l.filter(e => /^(Run|Run Analyses|▶ Run|Stop|Results)$/.test(e[1].trim())); if (runs.length && rnd() < .03) { const e = pick(runs); trace.push(`${e[0]} "${e[1]}"`); return click(e[2], e[3]); } if (!l.length) { trace.push("nothing to click: Escape"); return key("Escape"); }
  if (l[0][0] !== "item" && rnd() < .13) return special();
  const kinds = [...new Set(l.map(e => e[0]))]; let q = rnd() * kinds.reduce((a, k) => a + (WEIGHT[k] || 1), 0), k; for (k of kinds) if ((q -= WEIGHT[k] || 1) < 0) break;
  const e = pick(l.filter(e => e[0] === k)); let [kind, t, x, y, wd, hg, name, id] = e, how = "";
  if (kind === "item" && rnd() < .12) { trace.push("Escape in the list"); return key("Escape"); }
  const note = (s) => trace.push(`${kind} "${t}" ${name} ${s}`.trim());
  switch (kind) {
    case "spin": { const v = pick(NUM); how = int(6); if (how < 2) { const kk = pick(["ArrowUp", "ArrowDown", "PageUp", "PageDown"]); const n = 1 + int(6); note(`${kk} x${n}`); await click(x - wd / 5, y); for (let i = 0; i < n; i++) await key(kk); return key(pick(["Enter", "Tab"])); }
      if (how === 2) { note("wheel"); return mouse("mouseWheel", x, y, { deltaX: 0, deltaY: pick([-120, 120]) }); }
      let val = v; if (how >= 4 && parseFloat(t)) val = String(+(parseFloat(t) * pick([.5, .8, .95, 1.05, 1.2, 2])).toFixed(2)); note(`= ${val}`); await click(x - wd / 5, y, 3); await key("a", 2); await type(val); const end = pick(["Enter", "Tab", "", "Escape"]); return end && key(end); }
    case "line": { const v = pick(rnd() < .5 ? NUM : TXT); note(`= ${v.slice(0, 40)}`); await click(x, y); await key("a", 2); if (v) await type(v); else await key("Delete"); const end = pick(["Enter", "Tab", ""]); return end && key(end); }
    case "text": { note("text"); await click(x, y); if (rnd() < .3) await type(pick(TXT)); return mouse("mouseWheel", x, y, { deltaX: 0, deltaY: pick([-600, 600]) }); }
    case "combo": if (rnd() < .3) { const kk = pick(["ArrowDown", "ArrowUp", "End", "a", "s"]); note(kk); await js(`W(${id})?.el.focus()`); return key(kk); } note("open"); return click(x, y);
    case "slider": { const a = x - wd / 2 + 8 + rnd() * (wd - 16), b = x - wd / 2 + 8 + rnd() * (wd - 16); note("drag"); await mouse("mousePressed", a, y, { button: "left", clickCount: 1, buttons: 1 }); for (let i = 1; i <= 6; i++) await mouse("mouseMoved", a + (b - a) * i / 6, y, { button: "left", buttons: 1 }); return mouse("mouseReleased", b, y, { button: "left", clickCount: 1 }); }
    case "table": { const c = await rows(id, "tbody td"); if (!c?.length) return click(x, y); const [cx, cy] = pick(c); how = int(6); if (how < 2) { const v = pick(NUM); note(`cell = ${v}`); await click(cx, cy, 2); await type(v); return key(pick(["Enter", "Tab", "Escape"])); } if (how === 2) { note("drag over cells"); const [dx, dy] = pick(c); await mouse("mousePressed", cx, cy, { button: "left", clickCount: 1, buttons: 1 }); await mouse("mouseMoved", dx, dy, { button: "left", buttons: 1 }); await mouse("mouseReleased", dx, dy, { button: "left", clickCount: 1 }); return key(pick(["Delete", "c", "v"]), 2); } if (how === 3) { note("right click"); return click(cx, cy, 1, "right"); } note("cell"); await click(cx, cy); return rnd() < .3 ? key(pick(["Delete", "ArrowDown", "Tab", "F2"])) : 0; }
    case "list": case "tree": { const c = await rows(id, ".row"); if (!c?.length) return click(x, y); const [cx, cy] = pick(c), n = 1 + int(2); note(`row x${n}`); return click(cx, cy, n); }
    case "gl": case "canvas": { const a = x + (rnd() - .5) * wd * .8, b = y + (rnd() - .5) * hg * .8; how = int(5); note(["click", "drag", "wheel", "dbl", "right"][how]); if (how === 0) return click(a, b); if (how === 3) return click(a, b, 2); if (how === 4) return click(a, b, 1, "right"); if (how === 2) { for (let i = 0; i < 4; i++) await mouse("mouseWheel", a, b, { deltaX: 0, deltaY: pick([-120, 120, 480]) }); return; }
      const bt = pick(["left", "left", "middle", "right"]); await mouse("mousePressed", a, b, { button: bt, clickCount: 1, buttons: 1 }); for (let i = 1; i <= 8; i++) await mouse("mouseMoved", a + i * 12, b + i * (int(20) - 10), { button: bt, buttons: 1 }); return mouse("mouseReleased", a + 96, b, { button: bt, clickCount: 1 }); }
    case "handle": { note("drag"); const d = int(400) - 200; await mouse("mousePressed", x, y, { button: "left", clickCount: 1, buttons: 1 }); for (let i = 1; i <= 5; i++) await mouse("mouseMoved", x + d * i / 5, y, { button: "left", buttons: 1 }); return mouse("mouseReleased", x + d, y, { button: "left", clickCount: 1 }); }
    default: { const n = rnd() < .06 ? 2 : rnd() < .03 ? 5 : 1; note(n > 1 ? `x${n}` : ""); if (kind === "button" && rnd() < .02) return click(x, y, 1, "right"); return click(x, y, n); }
  }
}
async function special() {
  const k = int(12); const name = ["undo", "undo x4", "redo", "resize", "key", "new", "save", "click storm", "theme", "wheel", "hover", "tab chain"][k]; trace.push("* " + name);
  switch (k) {
    case 0: return key("z", 2); case 1: for (let i = 0; i < 4; i++) await key("z", 2); return; case 2: return key("y", 2);
    case 3: { const [w, h] = pick([[1500, 900], [1100, 700], [700, 500], [2300, 1300], [375, 700], [1500, 900], [1500, 900]]); trace.push(`${w}x${h}`); return send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: pick([1, 1, 1.25, 2]), mobile: false }); }
    case 4: { const s = pick([["F1", 0], ["F5", 0], ["Enter", 0], ["Escape", 0], ["Tab", 0], ["Tab", 8], ["PageDown", 2], ["Home", 0], [" ", 0]]); trace.push(s.join()); return key(...s); }
    case 5: return rnd() < .4 ? key("n", 2) : 0; case 6: return key("s", 2 + pick([0, 8]));
    case 7: { const l = (await js(LIST)).filter(e => /button|check|tab|radio/.test(e[0])); for (let i = 0; i < 8 && l.length; i++) { const e = pick(l); trace.push(`  ${e[0]} "${e[1]}"`); await click(e[2], e[3]); } return; }
    case 8: return js(`emit(0,"theme","${pick(["dark", "light"])}")`); case 9: return mouse("mouseWheel", 200 + int(900), 200 + int(500), { deltaX: 0, deltaY: pick([-900, 900]) });
    case 10: { for (let i = 0; i < 12; i++) await mouse("mouseMoved", int(1400), int(850)); return sleep(800); } case 11: for (let i = 0; i < 15; i++) await key("Tab"); return;
  }
}
const files = () => fs.readdirSync(`${prof}/dl`).filter(f => f.endsWith(".tqf")).map(f => path.join(prof, "dl", f));
// ---- instead of random use: every machine type looked at ("types k/n") or solved ("runs k/n"), see tour.py
if (start) {
  const [what, part] = start.split(" "), [k, n] = part.split("/").map(Number), src = fs.readFileSync("tests/tour.py", "utf8");
  await ping(`import types, sys\nm=types.ModuleType("tour"); exec(${JSON.stringify(src)}, m.__dict__); sys.modules["tour"]=m\nprint("TYPES", " ".join(m.${what === "flux3d" ? "flux3d" : "types"}()))`);
  const only = start.split(" ")[2], l = only ? only.split(",") : py.find(q => q.startsWith("TYPES")).split(" ").slice(1).filter((_, i) => i % n === k - 1);
  const say = (m) => { for (const q of py.splice(0)) if (/^(TOUR|DIALOG|RUN|SIZE|MEM)/.test(q)) { log({ say: q }); if (/^TOUR|NOT STARTED|failed/.test(q)) error("tour", q); } };
  for (const t of l) { step++; trace.push(t); const t0 = performance.now(); say();
    if (what === "types") { if (await ping(`import tour; tour.one(w, "${t}")`, 150000) < 0) { error("the program hangs", t); await shot("hang"); await finish(1); } }
    else { await ping(`import tour; tour.${what === "flux3d" ? "one3d" : "start"}(w, "${t}")`, 200000); let r = 0; for (; r < 1200; r++) { await sleep(1000); py.length > 400 && say(); const c = py.length; await ping(`print("BUSY", int(w._femm_worker is not None or w.session.derived.job is not None or bool(w.extension.flux3d and w.extension.ws.running)))`); if (py.slice(c).includes("BUSY 0")) break; } if (r >= 1200) { error("a run does not end", t); await shot(t); await ping("w._femm_worker and w._femm_worker.cancel.cancel()"); await sleep(5000); }
      if (what === "runs") { await ping(`w.main_tabs.setCurrentWidget(w.results_panel); w.results_panel.tabs.setCurrentIndex(w.results_panel._graph_tabs["thermal"])`); await sleep(1500); await shot(t + "_thermal"); }
      if (await ping(`import tour; tour.after${what === "flux3d" ? "3d" : ""}(w, "${t}")`, 900000) < 0) { error("the program hangs", t); await shot("hang"); await finish(1); } await shot(t); }
    await ping("import gc, pyodide_js; from PySide6 import QtWidgets as _w; print('MEM', round(pyodide_js._module.HEAP8.length/2**20), len(_w._mounted), len(gc.get_objects()))"); say(); log({ type: t, s: Math.round((performance.now() - t0) / 1000) }); }
  await finish(0);
}
// the page loaded anew: "Continue Last Project" brings back the same inputs and analyses done
const SUM = `import json\nprint("KEPT", json.dumps({k: v for k, v in w._collect_inputs().items() if k != "result_inputs"}, sort_keys=True, default=str))`;
const differs = (a, b, p) => /view3d|r_iron_out/.test(p) ? [] : a && b && typeof a === "object" && typeof b === "object" ? [...new Set([...Object.keys(a), ...Object.keys(b)])].flatMap(k => differs(a[k], b[k], p + "." + k)) : JSON.stringify(a) === JSON.stringify(b) ? [] : [`${p}: ${String(JSON.stringify(a)).slice(0, 60)} -> ${String(JSON.stringify(b)).slice(0, 60)}`];
async function again() {
  py.length = 0; await ping(`x = Q.QApplication.activeModalWidget()\nwhile x is not None and x.isVisible(): x.reject(); x = None\nprint("CAN", int(w._femm_worker is None and not (w.extension.flux3d and w.extension.ws.running) and bool(w._project_path or w.is_modified())))`);
  if (!py.includes("CAN 1")) return; await ping("import app_window, os; [os.remove(f) for f in ['/files/kept/now.tqf'] if os.path.exists(f)]; app_window._keep_now(); os.path.exists('/files/kept/now.tqf') and print('SIZE', os.path.getsize('/files/kept/now.tqf'))"); await ping(SUM); const a = py.find(q => q.startsWith("KEPT")); if (!a || !py.some(q => q.startsWith("SIZE"))) return; for (let i = 0; i < 60 && await js("work.then(()=>kept()).then(u=>u?u.length:0)") !== +(py.find(q => q.startsWith("SIZE")) || "SIZE 0").slice(5); i++) await sleep(500);
  trace.push("* page loaded anew"); await js("started=false").catch(() => {}); await send("Page.reload"); await sleep(1500); await boot(); py.length = 0;
  await ping(`bs=[b for b in w.findChildren(Q.QToolButton) if b.text()=="Continue Last Project"]\nprint("OFFERED", len(bs))\nif bs: bs[0].click()`, 60000); await ping(SUM); const b = py.find(q => q.startsWith("KEPT"));
  if (!py.includes("OFFERED 1")) return error("reload", "the last project is not on offer"); const diff = differs(JSON.parse(a.slice(5)), JSON.parse((b || "KEPT {}").slice(5)), ""); log({ again: diff.length ? "differs: " + diff.slice(0, 12).join(" | ") : "same" }); if (diff.length) error("reload", "other inputs after Continue Last Project: " + diff.slice(0, 12).join(" | "));
}
const end = performance.now() + 60000 * +minutes; let slow = 0;
while (performance.now() < end) {
  step++; if (step % 60 === 0) { trace.push("* close windows"); await ping("for x in list(Q._windows):\n    if x is not w and not getattr(x,'_q_modal',False): x.close()"); }
  if (rnd() < .035) { const i = int(12), j = int(8); trace.push(`* step ${i}, view ${j}`); await ping(`if not Q.QApplication.activeModalWidget():\n    w.tabs.setCurrentIndex(${i} % w.tabs.count()); w.main_tabs.setCurrentIndex(${j} % w.main_tabs.count())`); }
  if (step % 150 === 0) await again();
  try { await act(); } catch (e) { if (/no answer/.test(e.message)) { error("page hangs", trace.slice(-8).join("\n")); await finish(1); } error("harness", String(e.stack)); }
  if (chooser) { const f = files(), c = chooser; chooser = null; const use = f.length && rnd() < .8 ? [pick(f)] : []; trace.push("file: " + (use[0] ? path.basename(use[0]) : "cancel")); try { if (use.length) await send("DOM.setFileInputFiles", { files: use, backendNodeId: c.backendNodeId }); else await js(`emit(0,"picked",[])`); } catch (e) { error("harness", e.message); } }
  if (rnd() < .25) continue;                      // (sometimes the next step comes before the program is ready)
  const fatal = await js(`(()=>{const s=document.getElementById("start");return started&&s.style.display!=="none"?s.innerText:""})()`); if (fatal) { error("the program ended", fatal); await finish(1); }
  const ms = await ping(); if (ms < 0) { error("the program hangs", trace.slice(-15).join("\n")); await shot("hang"); await finish(1); }
  if (ms > 6000) { log({ slow: Math.round(ms), before: trace.slice(-4) }); slow++; }
  if (step % 100 === 0) { py.length = 0; await ping("import gc, pyodide_js; from PySide6 import QtCore as _c, QtWidgets as _w; print('MEM', round(pyodide_js._module.HEAP8.length/2**20), len(_w._mounted), len(gc.get_objects()), len(_c._q_timers), len(_w._windows))"); const p = await js("[all.size,document.querySelectorAll('*').length,Math.round((performance.memory?.usedJSHeapSize||0)/2**20),pix.size,wins.length]"); log({ mem: (py.find(l => l.startsWith("MEM")) || "").slice(4), page: p }); }
  if (step % 50 === 0) { log({ at: trace.slice(-3) }); if (step % 200 === 0) await shot("last"); }
}
await shot("last"); await finish(0);
