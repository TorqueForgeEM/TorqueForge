// Starts the workers: the one with the program's window (app_worker.js) and, with the first run, the solver with its workers.
"use strict";
const say = (t, k) => { document.getElementById("say").textContent = t; if (k !== undefined) document.getElementById("part").style.width = 100 * k + "%"; };
const fail = (t) => { const s = document.getElementById("start"); s.hidden = false; s.style.display = ""; s.querySelector("pre")?.remove(); say(window.startMs ? "TorqueForge has stopped. Reload the page and choose “Continue Last Project” to go on with your work." : "TorqueForge could not start."); $("pre", "", s).textContent = t; };
if (!window.crossOriginIsolated) fail("This page needs shared memory between its workers. It must be opened over https (or on this computer itself) from a server that sends the headers COOP and COEP.");
const sab = { head: new SharedArrayBuffer(64), bytes: new SharedArrayBuffer(8 << 20), ans: new SharedArrayBuffer(32 << 20) };
line.head = new Int32Array(sab.head); line.bytes = new Uint8Array(sab.bytes); line.ans = new Uint8Array(sab.ans);
const ui = new Worker("app_worker.js", { type: "module" });
let started = false, work = Promise.resolve();
const busy = document.getElementById("busy");
setInterval(() => {   // the worker has not taken the last events for a while: say so
  const on = started && Atomics.load(line.head, 0) === 1; if (!on) busy.t = 0; else if (!busy.t) busy.t = performance.now(); busy.classList.toggle("on", on && performance.now() - busy.t > 350); push();
}, 100);
ui.onerror = (e) => fail(e.message || "The worker did not start.");
ui.onmessage = ({ data: m }) => {
  if (m.ops) work = work.then(() => { const [ack, ops] = JSON.parse(m.ops); if (!started && ops.some(o => o[0] === "show")) { started = true; document.getElementById("start").style.display = "none"; window.startMs = performance.now(); } apply(ack, ops, m.bufs); }).catch((e) => console.error("page", e.stack || String(e)));
  else if (m.ask) work = work.then(async () => { const [k, ...a] = JSON.parse(m.ask); let r = null; try { r = await ASK[k](...a); } catch (e) { console.error("ask", k, e); } const b = enc.encode(JSON.stringify(r ?? null)); line.ans.set(b); Atomics.store(line.head, 5, b.length); Atomics.store(line.head, 4, 1); Atomics.notify(line.head, 4); });
  else if (m.log) console.log("py", m.log);
  else if (m.more) push();
  else if (m.say) say(m.say, m.part);
  else if (m.fatal) fail(m.fatal);
  else if (m.save) saveFile(m.name, m.save);
  else if (m.show) showFile(m.name, m.show);
  else if (m.keep) keep(m.keep);
  else if (m.job) solve(m);
  else if (m.cancel) Atomics.store(stop, 0, 1);
};
// ---- files
function saveFile(name, bytes) { const a = $("a"); a.href = URL.createObjectURL(new Blob([bytes])); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); }
function showFile(name, bytes) { const type = { pdf: "application/pdf", png: "image/png", jpg: "image/jpeg" }[name.split(".").pop().toLowerCase()]; if (!type) return saveFile(name, bytes); const u = URL.createObjectURL(new Blob([bytes], { type })); if (!open(u, "_blank")) saveFile(name, bytes); setTimeout(() => URL.revokeObjectURL(u), 600000); }
function b64(u) { let s = ""; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode(...u.subarray(i, i + 32768)); return btoa(s); }
function sendBytes(tag, name, u) { const n = 3 << 20; for (let i = 0; i === 0 || i < u.length; i += n) emit(0, "app", [tag, name, b64(u.subarray(i, i + n)), i === 0, i + n >= u.length]); }
window.sendFiles = async (l) => { const names = []; for (const f of l) { const n = f.name.replace(/[\\/]/g, "_"); names.push("/files/in/" + n); sendBytes("file", n, new Uint8Array(await f.arrayBuffer())); } emit(0, "picked", names); };
window.dropFiles = async (l) => { const f = l.find(x => /\.tqf$/i.test(x.name)); if (f) { sendBytes("file", f.name, new Uint8Array(await f.arrayBuffer())); emit(0, "app", ["open", "/files/in/" + f.name]); } };
// ---- the work of this visit, kept in the browser
const store = () => new Promise((ok, bad) => { const r = indexedDB.open("torqueforge-app", 1); r.onupgradeneeded = () => r.result.createObjectStore("work"); r.onsuccess = () => ok(r.result); r.onerror = () => bad(r.error); });
async function keep(u) { try { (await store()).transaction("work", "readwrite").objectStore("work").put(u, "project"); } catch (e) { console.warn("not kept", e); } }
async function kept() { try { const db = await store(); return await new Promise((ok) => { const r = db.transaction("work").objectStore("work").get("project"); r.onsuccess = () => ok(r.result); r.onerror = () => ok(null); }); } catch { return null; } }
// ---- the solver
const WORKERS = (location.hostname === "127.0.0.1" && +new URLSearchParams(location.search).get("workers")) || Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 2)); // (solver workers; ?workers=n to try others)
const stopB = new SharedArrayBuffer(4), stop = new Int32Array(stopB); let solver = null;
function startSolver() {
  return solver = (async () => {
    const get = async (f) => { const r = await fetch(f); if (!r.ok) throw Error(f); return r; }, files = {}, code = await (await get("tfcore_box.js")).text();
    await Promise.all(["tfcore.js", "tfcore.wasm"].map(async (f) => { files[f] = f.endsWith(".js") ? await (await get(f)).text() : new Uint8Array(await (await get(f)).arrayBuffer()); }));
    const n = WORKERS, w = new Worker("app_worker.js?solve", { type: "module" });
    const pool = await Promise.all(Array.from({ length: n }, () => new Promise((ok, bad) => { const x = new Worker("solver_worker.js"), ctrl = new SharedArrayBuffer(64), data = new SharedArrayBuffer(24 << 20); (window.solverWorkers ??= []).push(x); x.onerror = () => bad(Error("A solver worker did not start.")); x.onmessage = (e) => e.data === "ready" ? ok({ ctrl, data }) : bad(Error(e.data)); x.postMessage({ code, files, ctrl, data }); })));
    w.n = n; await new Promise((ok, bad) => { w.onmessage = ({ data: m }) => m.ready ? ok() : m.fatal && bad(Error(m.fatal)); w.postMessage({ start: 1, pool, stop: stopB }); });
    w.onmessage = ({ data: m }) => { if (m.event) emit(0, "app", ["event", m.job, m.event]); else if (m.part) sendBytes("part", m.job, m.part); else if (m.result) sendBytes("result", m.job, m.result); else if (m.log) console.log("py", m.log); };
    return w;
  })();
}
async function solve(m) { try { Atomics.store(stop, 0, 0); const w = await (solver || startSolver()); w.postMessage({ job: m.job, call: m.call }); } catch (e) { solver = null; emit(0, "app", ["event", m.job, "failed:" + e.message]); } }
(async () => {
  const work = await kept(); let set = {}; try { set = JSON.parse(localStorage.getItem("torqueforge") || "{}"); } catch { /* none */ }
  ui.postMessage({ start: 1, ...sab, settings: JSON.stringify(set), dark: matchMedia("(prefers-color-scheme: dark)").matches, screen: [innerWidth, innerHeight, devicePixelRatio], test: location.hostname === "127.0.0.1" ? new URLSearchParams(location.search).get("test") : null, work, cores: WORKERS });
})();
// ---- tests from this computer's console: a line of Python in the program
if (location.hostname === "127.0.0.1") { window.logs = []; const ol = console.log; console.log = (...a) => { logs.push(a[0] === "py" ? a[1] : a.join(" ")); ol(...a); }; window.runPy = async (c) => { const n = logs.length; emit(0, "app", ["py", c]); for (let i = 0; i < 1100 && !logs.slice(n).some(l => l === "ok"); i++) await new Promise(r => setTimeout(r, 25)); return logs.slice(n); }; }
if (window.runPy) { window.errs = []; const oe = console.error; console.error = (...a) => { errs.push(a.map(x => x && x.stack || (typeof x === "object" ? JSON.stringify(x).slice(0, 300) : String(x))).join(" ")); oe(...a); }; window.go = async (i, j) => { const l = await runPy((i >= 0 ? `w.tabs.setCurrentIndex(${i});` : "") + (j >= 0 ? `w.main_tabs.setCurrentIndex(${j})` : "")); await new Promise(r => setTimeout(r, 500)); return [...l.slice(0, -1), ...errs.splice(0)]; }; }
