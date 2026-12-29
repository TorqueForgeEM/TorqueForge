"""Names of the stand-in the program's classes would overwrite without knowing (test)."""
import ast, glob, inspect, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
from PySide6 import QtCore, QtGui, QtWidgets
import subprocess, json
real = json.loads(subprocess.run([sys.executable, "-I", "-c", "import json\nfrom PySide6 import QtCore,QtGui,QtWidgets\nprint(json.dumps(sorted({n for m in (QtCore,QtGui,QtWidgets) for c in vars(m).values() if isinstance(c,type) for n in dir(c)})))"], capture_output=True, text=True).stdout)
ours = {n for m in (QtCore, QtGui, QtWidgets) for c in vars(m).values() if isinstance(c, type) and c.__module__.startswith("PySide6") and issubclass(c, QtCore.QObject) for n in dir(c)} 
src = "\n".join(open(f, encoding="utf-8").read() for f in glob.glob(HERE + "/PySide6/Qt*.py"))
import re
ours |= set(re.findall(r"self\.(\w+)\s*(?:,[^=\n]*)?=", src)); ours -= set(real); ours -= set(dir(object))
used = {}
for f in glob.glob(ROOT + "/torqueforge/gui/**/*.py", recursive=True) + glob.glob(ROOT + "/torqueforge*/**/*.py", recursive=True):
    for c in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
        if isinstance(c, ast.ClassDef) and c.bases:
            for x in ast.walk(c):
                n = x.name if isinstance(x, ast.FunctionDef) else x.attr if isinstance(x, ast.Attribute) and isinstance(x.ctx, ast.Store) and isinstance(x.value, ast.Name) and x.value.id == "self" else None
                if n in ours: used.setdefault(n, set()).add(f"{os.path.basename(f)}:{c.name}")
print({k: sorted(v)[:4] for k, v in used.items()})
