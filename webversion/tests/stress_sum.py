"""What the random-use sessions found, every kind once:  python tests/stress_sum.py out/stress/a*.jsonl"""
import glob, json, re, sys
kinds = {}
for f in (g for a in sys.argv[1:] for g in glob.glob(a)):
    for line in open(f, encoding="utf-8"):
        try: o = json.loads(line)
        except ValueError: continue
        if "error" in o:
            t = o["text"].strip().split("\n")
            key = o["error"] + " | " + re.sub(r"\d+", "#", " | ".join(x.strip() for x in t[-3:]))[-260:]
            kinds.setdefault(key, []).append((f, o))
for k, l in sorted(kinds.items(), key=lambda q: -len(q[1])):
    f, o = l[0]
    print(f"\n=== {len(l)}x {k}\n  first: {f} step {o['step']}\n  before: " + " ; ".join(o.get("before", [])[-7:]))
    t = o["text"].split("\n"); print("\n".join("    " + x for x in (t if len(t) < 24 else t[:2] + ["..."] + t[-20:])))
