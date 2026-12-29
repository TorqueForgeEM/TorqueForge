// Everything runs in this worker: Pyodide with TorqueForge, and the field solvers next to it.
import { loadPyodide } from './pyodide/pyodide.mjs';
const say = (type, data) => postMessage({ type, ...data });
const t0 = performance.now(), lap = () => (performance.now() - t0) / 1000;
let py; const pool = [];
async function start() {
  const app = {};
  const get = async (f) => { const r = await fetch(f); if (!r.ok) throw Error(f + ': ' + r.status); return r; };
  say('status', { text: 'Loading the solver, Python and TorqueForge …' });
  const wasApp = Promise.all(['torqueforge.zip', 'solver_shim.py', 'own_shim.py', 'tfcore_box.js', 'tfcore.js', 'tfcore.wasm', 'speed.py', 'setup.py', 'reference.json']
    .map(async (f) => { app[f] = new Uint8Array(await (await get(f)).arrayBuffer()); }));
  py = await loadPyodide({ indexURL: new URL('./pyodide/', location.href).href });
  await py.loadPackage(['numpy', 'scipy', 'shapely', 'matplotlib', 'cryptography'], { messageCallback() {} });
  say('status', { text: 'Python geladen' });
  await Promise.all([wasApp]);
  say('status', { text: 'Files loaded, waiting for the solver' });
  for (const f of await given) pool.push({ ctrl: new Int32Array(f.ctrl), data: new Uint8Array(f.data) });
  const count = pool.length;
  say('status', { text: 'Solver ready, loading TorqueForge' });
  globalThis.workerCount = count;
  globalThis.workerPost = (k, b) => { const p = pool[k]; if (b.length > p.data.length) throw Error('The model is too large for the memory shared with the solver.'); p.data.set(b); p.ctrl[6] = b.length; Atomics.store(p.ctrl, 0, 0); Atomics.store(p.ctrl, 5, 1); Atomics.notify(p.ctrl, 5); };
  { (0, eval)(new TextDecoder().decode(app['tfcore_box.js'])); const own = new TfBox({ 'tfcore.js': new TextDecoder().decode(app['tfcore.js']), 'tfcore.wasm': app['tfcore.wasm'] }); globalThis.tfExec = (b) => own.exec(b); }
  globalThis.workerWait = (k) => { const p = pool[k]; Atomics.wait(p.ctrl, 0, 0); return p.data.slice(0, p.ctrl[1]); };
  py.FS.mkdirTree('/app'); for (const f in app) py.FS.writeFile('/app/' + f, app[f]);
  py.runPython(new TextDecoder().decode(app['setup.py']));
  globalThis.progress = (text) => say('status', { text });
  say('ready', { seconds: lap(), count });
}
let give; const given = new Promise((r) => { give = r; });
const ready = start().catch((e) => say('error', { text: String(e.stack || e) }));
onmessage = async ({ data }) => {
  if (data.pool) return give(data.pool);  // the page starts the solver workers and hands over a line to each
  await ready;
  try {
    const sum = (i) => pool.reduce((a, p) => a + p.ctrl[i], 0), ms0 = sum(2), n0 = sum(3);
    const r = JSON.parse(py.globals.get('solve')(data.machine, py.toPy(data.analyses), data.processes));
    say('result', { ...r, solver: (sum(2) - ms0) / 1000, solves: sum(3) - n0,
      memory: py._module.HEAPU8.length / 1e6 + sum(4) });
  } catch (e) { say('error', { text: String(e.message || e).slice(-4000) }); }
};
say('lines', {});  // (messages sent to a module worker before this point can get lost)
