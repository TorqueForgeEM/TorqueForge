// TorqueForge's own 2D field solver (tfcore.wasm) in this thread. exec(packet) -> reply; written by own_shim.py.
// packet: byte 0, 3 bytes free, u32 length of the header, header (JSON), then blobs, all from multiples of 8.
// header: list of calls { f, a: [...], as, free }; an argument is a number, { b: bytes } a blob to read, { o: bytes } one to
// return, { x: bytes } both, { h: key } a kept handle, { file: bytes, name } a file. as: keep the result under this key.
// reply: f64 result of the last call, f64 1 = done / 0 = the rest is the text of an error, then the returned blobs.
class TfBox {
  constructor(files) { this.files = files; this.kept = new Map(); this.ms = 0; this.solves = 0; }
  start() {
    const Module = { print() {}, printErr() {}, wasmModuleGiven: this.files["tfcore.wasm"] instanceof WebAssembly.Module ? this.files["tfcore.wasm"] : new WebAssembly.Module(this.files["tfcore.wasm"]) };
    const hook = /var instantiateWasm\s*=\s*Module\[["']instantiateWasm["']\];?/, text = this.files["tfcore.js"];
    if (!hook.test(text)) throw Error("start hook not found in tfcore.js");
    new Function("Module", text.replace(hook, "wasmModule = Module.wasmModuleGiven; return receiveInstance(new WebAssembly.Instance(wasmModule, info));"))(Module);
    return Module;
  }
  exec(p) {
    const t0 = performance.now(), M = this.M ??= this.start(), up = (n) => (n + 7) & ~7;
    try {
      const n = new DataView(p.buffer, p.byteOffset).getUint32(4, true), calls = JSON.parse(new TextDecoder().decode(p.slice(8, 8 + n)));
      let at = up(8 + n), result = 0, out = [];
      for (const c of calls) {
        const mem = [], back = []; out = [];
        const args = c.a.map((a) => {
          if (typeof a === "number") return a;
          if (a.h !== undefined) return this.kept.get(a.h) ?? 0;
          if (a.file !== undefined) { M.FS.writeFile(a.name, p.subarray(at, at + a.file)); at += up(a.file); const s = new TextEncoder().encode(a.name + "\0"), q = M._malloc(s.length); mem.push(q); M.HEAPU8.set(s, q); return q; }
          const size = a.b ?? a.o ?? a.x, q = M._malloc(size + 8); mem.push(q);
          if (a.o === undefined) { M.HEAPU8.set(p.subarray(at, at + size), q); at += up(size); } else M.HEAPU8.fill(0, q, q + size);
          if (a.b === undefined) back.push([q, size]);
          return q;
        });
        result = M["_" + c.f](...args) ?? 0;
        for (const [q, size] of back) out.push(M.HEAPU8.slice(q, q + size));
        for (const q of mem) M._free(q);
        if (c.as !== undefined) this.kept.set(c.as, result);
        if (c.free !== undefined) this.kept.delete(c.free);
        if (c.f === "tf_solve") this.solves++;
      }
      const r = new Uint8Array(16 + out.reduce((s, b) => s + up(b.length), 0)); new Float64Array(r.buffer, 0, 2).set([result, 1]);
      let k = 16; for (const b of out) { r.set(b, k); k += up(b.length); }
      this.ms += performance.now() - t0; return r;
    } catch (e) {
      const s = new TextEncoder().encode(String(e)), r = new Uint8Array(16 + s.length); r.set(s, 16); return r;
    }
  }
}
globalThis.TfBox = TfBox;
