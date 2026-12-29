// The own solver in the browser's Python against the desktop: node tests/own_wasm.mjs <machine>  -> out/own_wasm_<machine>.json
import{start}from'./env.mjs';const{py,fs}=await start();const m=process.argv[2]??'ipmsm_v';
py.FS.writeFile('/app/own_case.py',fs.readFileSync('tests/own_case.py'));
fs.writeFileSync(`out/own_wasm_${m}.json`,py.runPython(`import own_case\nown_case.case("${m}")`));
