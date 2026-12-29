// Python in the browser with more than 2 GB in use: texts and bytes still get to the page and back (patch_pyodide.py).  node tests/big_memory.mjs
import path from 'path'; import { pathToFileURL } from 'url'; import { createRequire } from 'module';
globalThis.require = createRequire(import.meta.url); globalThis.__dirname = process.cwd(); globalThis.__filename = 'x';
const dir = path.resolve('web/pyodide'), { loadPyodide } = await import(pathToFileURL(path.join(dir, 'pyodide.mjs'))), py = await loadPyodide({ indexURL: dir + path.sep });
let bad = 0;
globalThis.check = (kind, n, text, b) => {
  let v; try { v = b.toJs(); } catch (e) { v = String(e); }
  const ok = text === 'q'.repeat(n) && v.length === n && v.every(x => x === 113); if (!ok) { bad++; console.log('WRONG', kind, n, JSON.stringify(text.slice(0, 20)), String(v).slice(0, 60)); }
};
globalThis.bytes = (n) => new Uint8Array(n).fill(113);
globalThis.into = (n) => new Uint8Array(n);
py.runPython(`
import js, ctypes
def trial(kind):
    for n in (10, 100, 5000, 300000, 3000000):
        t = "q" * n
        js.check(kind, n, t, t.encode())
        b = js.bytes(n)
        assert bytes(b.to_py()) == t.encode(), (kind, "to_py", n)
        a = js.into(n); a.assign(t.encode()); assert a.to_bytes() == t.encode(), (kind, "assign", n)
        c = bytearray(n); b.assign_to(c); assert bytes(c) == t.encode(), (kind, "assign_to", n)
trial("small")
keep = [bytearray(1 << 20) for _ in range(2300)]
small = [bytes(3000) for _ in range(60000)]  # (small blocks up there too)
x = bytearray(5000000); high = ctypes.addressof(ctypes.c_char.from_buffer(x))
print("address", high / 2**31)
assert high > 2**31
trial("above 2 GB")
`);
console.log(bad ? bad + ' wrong' : 'ok', (py._module.HEAPU8.length / 1e6).toFixed(0), 'MB'); process.exit(bad ? 1 : 0);
