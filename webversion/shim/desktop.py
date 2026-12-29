"""The same analyses on the desktop (one process), for a like-for-like comparison. Reads TorqueForge only."""
import os
import json, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath("..")))
from torqueforge.api import Model
base = json.load(open("web/reference.json", encoding="utf-8"))["models"]
n = int(sys.argv[3]); m = Model.from_inputs(base[sys.argv[1]]["inputs"]); t = time.perf_counter()
m.run(*sys.argv[2].split(","), processes=n); s = time.perf_counter() - t
json.dump({"seconds": s, "rows": [list(map(str, r)) for r in m.results.summary()]}, open(f"out/desk_{sys.argv[1]}_{sys.argv[2].replace(',', '_')}.json", "w", encoding="utf-8"))
print("Desktop", sys.argv[1:], round(s, 1), "s")
