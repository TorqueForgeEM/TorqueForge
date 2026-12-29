// A whole run : node tests/own_run.mjs <machine> <analyses>  -> out/own_run_<machine>_<analyses>.json
import{start}from'./env.mjs';const{py,fs}=await start();const[m,a]=process.argv.slice(2);
fs.writeFileSync(`out/own_run_${m}_${a}.json`,py.runPython(`
import json, time
from torqueforge.api import Model
m = Model("${m}"); t = time.perf_counter()
m.run(*"${a}".split(","), processes=1)
json.dumps({"s": time.perf_counter() - t, "rows": [list(map(str, r)) for r in m.results.summary()]})`));process.exit(0);
