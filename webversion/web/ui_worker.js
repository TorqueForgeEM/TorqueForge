// Python in a worker: as editor (?edit: answers at once, never computes for long) or as solver (?solve: drives the field solvers).
import { loadPyodide } from './pyodide/pyodide.mjs';
const solver = location.search === '?solve', pool = [];
let py, call, cancel, give; const given = new Promise((r) => { give = r; });
const get = async (f) => { const r = await fetch(f); if (!r.ok) throw Error(f + ': ' + r.status); return r; };
async function start() {
  const app = {}, t0 = performance.now();
  const files = Promise.all(['torqueforge.zip', 'solver_shim.py', 'own_shim.py', 'tfcore_box.js', 'tfcore.js', 'tfcore.wasm', 'speed.py', 'setup.py', 'reference.json', 'ui_backend.py', 'ui_fields.py', 'qt_stub.py']
    .map(async (f) => { app[f] = new Uint8Array(await (await get(f)).arrayBuffer()); }));
  py = await loadPyodide({ indexURL: new URL('./pyodide/', location.href).href });
  await py.loadPackage(['numpy', 'scipy', 'shapely', 'matplotlib', 'cryptography'], { messageCallback() {} });
  await files;
  if (solver) {
    const g = await given; cancel = new Int32Array(g.cancel);
    for (const f of g.pool) pool.push({ ctrl: new Int32Array(f.ctrl), data: new Uint8Array(f.data) });
  }
  globalThis.workerCount = pool.length;
  globalThis.workerPost = (k, b) => { const p = pool[k]; if (b.length > p.data.length) throw Error('The model is too large for the memory shared with the solver.'); p.data.set(b); p.ctrl[6] = b.length; Atomics.store(p.ctrl, 0, 0); Atomics.store(p.ctrl, 5, 1); Atomics.notify(p.ctrl, 5); };
  { (0, eval)(new TextDecoder().decode(app['tfcore_box.js'])); const own = new TfBox({ 'tfcore.js': new TextDecoder().decode(app['tfcore.js']), 'tfcore.wasm': app['tfcore.wasm'] }); globalThis.tfExec = (b) => own.exec(b); }
  globalThis.workerWait = (k) => { const p = pool[k]; Atomics.wait(p.ctrl, 0, 0); return p.data.slice(0, p.ctrl[1]); };
  globalThis.runCancelled = () => (cancel ? Atomics.load(cancel, 0) : 0);
  globalThis.runProgress = (text, done, total) => postMessage({ progress: { text, done, total } });
  py.FS.mkdirTree('/app'); for (const f in app) py.FS.writeFile('/app/' + f, app[f]);
  const run = (f) => py.runPython(new TextDecoder().decode(app[f]));
  run('setup.py'); run('ui_backend.py'); call = py.globals.get('call');
  postMessage({ ready: (performance.now() - t0) / 1000 });
}
const ready = start().catch((e) => { postMessage({ fatal: String(e.stack || e) }); throw e; });
onmessage = async ({ data: m }) => {
  if (m.pool) return give(m);
  await ready;
  if (m.file) py.FS.writeFile('/tmp/in.tqf', m.file);
  const t = performance.now(), r = JSON.parse(call(m.name, JSON.stringify(m.args || {})));
  r.id = m.id; r.ms = performance.now() - t;
  if (r.ok && (m.name === 'run' || m.name === 'save')) r.ok.file = py.FS.readFile('/tmp/out.tqf');
  const bytes = r.ok && ['field', 'graph', 'export'].includes(m.name) && (m.name !== 'field' || r.ok.arrays) ? py.FS.readFile('/tmp/out.bin') : null;
  if (bytes) { r.ok.bytes = bytes; postMessage(r, [bytes.buffer]); } else postMessage(r);
};
postMessage({ lines: true });
