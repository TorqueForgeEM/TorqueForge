// Python in a worker: with the window of the program (its event loop runs here and waits in shared memory) or, ?solve, as solver.
import { loadPyodide } from "./pyodide/pyodide.mjs";
const solver = location.search === "?solve", td = new TextDecoder(), te = new TextEncoder();
let py, S, pool = [];
const got = new Promise((ok) => { onmessage = ({ data }) => { if (data.start) ok(data); }; });
const get = async (f) => { const r = await fetch(f); if (!r.ok) throw Error(f + ": " + r.status); return new Uint8Array(await r.arrayBuffer()); };
const step = (say, part) => { if (!solver) postMessage({ say, part }); };
async function start() {
  const app = {}, names = ["torqueforge.zip", "qtweb.zip", "solver_shim.py", "own_shim.py", "tfcore_box.js", "tfcore.js", "tfcore.wasm", "speed.py", "app_start.py"], files = Promise.all(names.map(async (f) => { app[f] = await get(f); }));
  step("Loading Python …", 0.15); const out = (log) => postMessage({ log }); py = await loadPyodide({ indexURL: new URL("./pyodide/", location.href).href, stdout: out, stderr: out });
  step("Loading the numerical libraries …", 0.4); await py.loadPackage(["numpy", "scipy", "shapely", "matplotlib", "cryptography"], { messageCallback() {} });
  await files; S = await got; step("Starting TorqueForge …", 0.75);
  if (solver) {
    for (const f of S.pool) pool.push({ ctrl: new Int32Array(f.ctrl), data: new Uint8Array(f.data) }); const stop = new Int32Array(S.stop);
    globalThis.runCancelled = () => Atomics.load(stop, 0);
  } else {
    const head = new Int32Array(S.head), bytes = new Uint8Array(S.bytes), ans = new Uint8Array(S.ans), cx = new OffscreenCanvas(8, 8).getContext("2d");
    globalThis.qtPost = (text, bufs) => { const l = []; for (const b of bufs) { const v = b.toJs ? b.toJs() : b; l.push(v.slice ? v.slice() : new Uint8Array(v)); } postMessage({ ops: text, bufs: l }, l.map((b) => b.buffer)); };
    globalThis.qtWait = (ms) => { if (!Atomics.load(head, 0) && ms !== 0) Atomics.wait(head, 0, 0, ms < 0 ? Infinity : ms); if (!Atomics.load(head, 0)) return ""; const t = td.decode(bytes.slice(0, head[1])), more = Atomics.exchange(head, 2, 0); Atomics.store(head, 0, 0); if (more) postMessage({ more: 1 }); return t; };
    globalThis.qtAsk = (q) => { Atomics.store(head, 4, 0); postMessage({ ask: q }); Atomics.wait(head, 4, 0); return td.decode(ans.slice(0, head[5])); };
    globalThis.qtTextWidth = (f, t) => { cx.font = f; return cx.measureText(t).width; };
    globalThis.qtTextInk = (f, t) => { cx.font = f; const m = cx.measureText(t); return [m.actualBoundingBoxLeft, m.actualBoundingBoxAscent, m.actualBoundingBoxRight, m.actualBoundingBoxDescent]; };
    globalThis.appSave = (name, b) => { const v = b.toJs(); postMessage({ save: v, name }); }; globalThis.appShow = (name, b) => { postMessage({ show: b.toJs(), name }); }; globalThis.appKeep = (b) => { postMessage({ keep: b.toJs() }); };
    globalThis.appJob = (job, b) => { postMessage({ job, call: b.toJs() }); }; globalThis.appCancel = () => postMessage({ cancel: 1 }); globalThis.appInit = JSON.stringify({ settings: S.settings, dark: S.dark, screen: S.screen, cores: S.cores, test: S.test });
    if (S.work) { py.FS.mkdirTree("/files/kept"); py.FS.writeFile("/files/kept/work.tqf", S.work); }
  }
  globalThis.workerCount = pool.length;
  globalThis.workerPost = (k, b) => { const p = pool[k]; if (b.length > p.data.length) throw Error('The model is too large for the memory shared with the solver.'); p.data.set(b); p.ctrl[6] = b.length; Atomics.store(p.ctrl, 0, 0); Atomics.store(p.ctrl, 5, 1); Atomics.notify(p.ctrl, 5); };
  { (0, eval)(new TextDecoder().decode(app['tfcore_box.js'])); const own = new TfBox({ 'tfcore.js': new TextDecoder().decode(app['tfcore.js']), 'tfcore.wasm': app['tfcore.wasm'] }); globalThis.tfExec = (b) => own.exec(b); }
  globalThis.workerWait = (k) => { const p = pool[k]; Atomics.wait(p.ctrl, 0, 0); return p.data.slice(0, p.ctrl[1]); };
  globalThis.appSolver = solver;
  py.FS.mkdirTree("/app"); for (const f in app) py.FS.writeFile("/app/" + f, app[f]);
  py.runPython(td.decode(app["app_start.py"]));
  if (solver) {
    const run = py.globals.get("solve"); globalThis.runPart = (job, b) => { const v = b.toJs(); postMessage({ job, part: v }, [v.buffer]); }; globalThis.runEvent = (job, t) => postMessage({ job, event: t });
    onmessage = ({ data: m }) => { const r = run(m.job, m.call), v = r.toJs(); r.destroy(); postMessage({ job: m.job, result: v }, [v.buffer]); };
    postMessage({ ready: 1 });
  } else {   // files of the help and the data sheets: there by name, loaded when the program opens them
    for (const [p] of JSON.parse(py.FS.readFile("/app/torqueforge/later.json", { encoding: "utf8" }))) { const i = p.lastIndexOf("/"), d = "/app/torqueforge/" + p.slice(0, i); py.FS.mkdirTree(d); py.FS.createLazyFile(d, p.slice(i + 1), new URL("later/" + p.split("/").map(encodeURIComponent).join("/"), location.href).href, true, false); }
    globalThis.fetchNow = (f) => { const r = new XMLHttpRequest(); r.open("GET", f, false); r.responseType = "arraybuffer"; r.send(); if (r.status !== 200) throw Error(f + ": " + r.status); return new Uint8Array(r.response); };
    py.runPython("main()");
  }
}
start().catch((e) => postMessage({ fatal: String(e.message || e) }));
