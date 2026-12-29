"""The engine (``torqueforge.engine``) is UI-free: importing it and running a session's input logic loads neither Qt
nor the GUI package nor a matplotlib GUI backend – the condition for batch workers, servers and optimisers."""

from __future__ import annotations

import subprocess
import sys

CODE = r"""
import sys
from torqueforge.engine import Session
s = Session("ipmsm_v")
s.set("stator_outer_radius", 125.0)
s.schema(); s.check(); s.plan(); s.femm_model(); s.to_dict()
bad = sorted(m for m in sys.modules if m.split(".")[0] in ("PySide6", "PyQt5", "PyQt6", "pyqtgraph")
             or m.startswith("torqueforge.gui") or m.startswith("torqueforge3d")
             or m.startswith("matplotlib.backends.backend_qt"))
print("BAD:" + ",".join(bad))
"""


def test_engine_imports_no_ui():
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=120, check=True)
    line = next(x for x in out.stdout.splitlines() if x.startswith("BAD:"))
    assert line == "BAD:", line


def test_engine_package_has_no_ui_imports():
    """No module of the package names Qt or the GUI at all (not even lazily)."""
    from pathlib import Path

    import torqueforge.engine as eng

    for f in Path(eng.__file__).parent.glob("*.py"):
        imports = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()
                   if ln.strip().startswith(("import ", "from "))]
        for ln in imports:
            for bad in ("PySide6", "torqueforge.gui", "..gui", "pyqtgraph", "torqueforge3d"):
                assert bad not in ln, f"{f.name}: {ln}"
