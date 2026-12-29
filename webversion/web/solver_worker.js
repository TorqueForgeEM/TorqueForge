// One field solver (tfcore_box.js) in its own worker, driven through shared memory only: the Python worker writes calls, this
// worker writes replies; both wait with Atomics.wait.
// ctrl: [0] 1 = reply there, [1] its bytes, [2] solver ms, [3] solutions, [4] MB, [5] 1 = calls there, [6] their bytes
onmessage = ({ data: m }) => {
  let own;
  const ctrl = new Int32Array(m.ctrl), data = new Uint8Array(m.data);
  try {
    (0, eval)(m.code);
    m.files["tfcore.wasm"] = new WebAssembly.Module(m.files["tfcore.wasm"]);
    own = new TfBox(m.files); own.M = own.start();
  } catch (e) { postMessage(String(e.stack || e)); return; }
  postMessage("ready");
  setTimeout(() => {
    for (;;) {
      Atomics.wait(ctrl, 5, 0);
      let r = own.exec(data.slice(0, ctrl[6]));
      if (r.length > data.length) { const s = new TextEncoder().encode("The solution is too large for the shared memory."); r = new Uint8Array(16 + s.length); r.set(s, 16); }
      Atomics.store(ctrl, 5, 0); data.set(r); ctrl[1] = r.length;
      ctrl[2] = own.ms; ctrl[3] = own.solves; ctrl[4] = own.M.HEAPU8.length / 1e6;
      Atomics.store(ctrl, 0, 1); Atomics.notify(ctrl, 0);
    }
  }, 0);
};
