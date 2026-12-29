"""Magnetisation formulas are read as arithmetic, never run as code (they may come from a project file)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from torqueforge.femm.demag import _direction_deg
from torqueforge.femm.formula import evaluate
from torqueforge.geometry.rotors.extra import halbach_expression


def test_arithmetic_with_arrays():
    th = np.array([0.0, 30.0, 90.0])
    assert evaluate("theta+180", {"theta": th}) == pytest.approx(th + 180)
    assert evaluate("-2*(theta - 5)/4 + 7 % 3 + 2**3", {"theta": th}) == pytest.approx(-2 * (th - 5) / 4 + 1 + 8)
    assert evaluate(45, {}) == 45.0
    assert evaluate("sin(pi/2) + sqrt(9)", {"pi": math.pi}) == pytest.approx(4.0)


def test_the_formulas_of_the_rotor_builders():
    x, y = np.array([10.0, 0.0, -7.0]), np.array([0.0, 12.0, 3.0])
    th = np.degrees(np.arctan2(y, x))
    for args in ((4, 12.5, 0.0), (-3, -7.25, 180.0)):
        text = halbach_expression(*args)
        assert _direction_deg(text, x, y) == pytest.approx(np.broadcast_to(eval(text, {}, {"theta": th}), x.shape))
    assert _direction_deg("theta+180", x, y) == pytest.approx(th + 180)


@pytest.mark.parametrize("bad", [
    "__import__('os').system('echo x')", "().__class__", "theta.__class__", "[c for c in (1, 2)]", "(lambda: 1)()",
    "'a'", "open", "exec('1')", "sin(x=1)", "unknown", "1 if 1 else 2", "", "9.0**9.0**9.0**9.0", "1/0", "a:=1",
    "(" * 3000 + "1" + ")" * 3000])
def test_anything_else_is_refused(bad):
    with pytest.raises(ValueError, match="Magnetisation direction"):
        evaluate(bad, {"theta": 1.0})


def test_no_module_evaluates_text_as_code():
    import re

    root = Path(__file__).resolve().parent.parent
    for package in ("torqueforge", "torqueforge3d", "torqueforge_transient"):
        for f in (root / package).rglob("*.py"):
            assert not re.search(r"(?<![\w.])(?<!def )(?:eval|exec)\(", f.read_text(encoding="utf-8")), f
