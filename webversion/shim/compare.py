"""Results table of a browser run against the desktop baseline, with the rule of tests/test_reference_models.py."""
import json, math, re, sys
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
nums = lambda t: [float(x) for x in NUM.findall(t.replace("\u2212", "-"))]
base = json.load(open("web/reference.json", encoding="utf-8"))["models"]
DESK = "--desk" in sys.argv; sys.argv = [a for a in sys.argv if a != "--desk"]
for f in sys.argv[2:]:
    if DESK: base[sys.argv[1]]["results"] = json.load(open(f.replace("out/", "out/desk_"), encoding="utf-8"))["rows"]
    ref = {}
    for r in base[sys.argv[1]]["results"]: ref.setdefault((r[0], r[1]), []).append(r)
    rows = json.load(open(f, encoding="utf-8"))["rows"]; same = diff = new = 0; worst = []
    for r in rows:
        c = ref.get((r[0], r[1]))
        if not c: new += 1; continue
        b = c.pop(0); q = r[1].lower()
        if "time" in q and ("run" in q or "femm" in q or "wall" in q): continue
        x, y = nums(b[2]), nums(r[2])
        e = max([abs(p - s) / max(abs(p), 1e-12) if abs(p - s) > 1e-9 else 0 for p, s in zip(x, y)], default=0) if len(x) == len(y) else math.inf
        if e <= 1e-4 and (x or b[2] == r[2]): same += 1
        else: diff += 1; worst.append((e, f"{r[0]} / {r[1]}: {b[2]} -> {r[2]} {r[3]}"))
    print(f"{f}: {same} equal (1e-4), {diff} different, {new} not in the reference")
    for e, t in sorted(worst, reverse=True)[:14]: print(f"   {e:.1e}  {t[:170]}")
