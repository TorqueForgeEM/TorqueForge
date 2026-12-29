"""The reference models give the results of the baseline (``tests/reference/baseline/*.json``).

The baseline was written by ``tests/reference/run_reference.py``: its inputs are solved
again and every number of the results table is compared. Runs FEMM for minutes, so it runs only on request::

    uv run pytest tests/test_reference_models.py --reference

When the API changes, only ``_solve`` has to follow it: the baseline is plain data (inputs dict,
table rows as text).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

BASELINE_DIR = Path(__file__).parent / "reference" / "baseline"
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
REL, ABS = 1e-4, 1e-9  # FEMM on the same mesh is reproducible; formatted values carry their own rounding

pytestmark = [pytest.mark.femm, pytest.mark.reference]


def _baseline() -> dict:
    files = sorted(BASELINE_DIR.glob("*.json"))
    if not files:
        pytest.skip("no baseline in tests/reference/baseline")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def _solve(inputs: dict, analyses: list[str], processes: int) -> list[list[str]]:
    from torqueforge.api import Model

    m = Model.from_inputs(inputs)
    m.run(*analyses, processes=processes)
    return [list(r) for r in m.results.summary()]


def _numbers(text: str) -> list[float]:
    return [float(x) for x in NUM.findall(text.replace("\u2212", "-"))]


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL, abs_tol=ABS) or (round(a, 6) == round(b, 6))



def _is_timing(quantity: str, unit: str) -> bool:
    """A row of the results table that states a run time (it varies from run to run)."""
    q = quantity.lower()
    return "time" in q and ("run" in q or "femm" in q or "wall" in q) and unit in ("s", "")


def _models():
    try:
        return list(_baseline()["models"])
    except BaseException:  # noqa: BLE001 – (skip during collection)
        return []


@pytest.mark.parametrize("name", _models())
def test_reference_model_results(name):
    base = _baseline()
    entry = base["models"][name]
    rows = _solve(entry["inputs"], entry["analyses"], base["femm_processes"])
    got: dict[tuple, list] = {}  # several rows can share section and quantity ("Note"): matched in order
    for r in rows:
        got.setdefault((r[0], r[1]), []).append(r)
    missing, differ = [], []
    for sec, q, v, u in entry["results"]:
        same = got.get((sec, q))
        if not same:
            missing.append(f"{sec} / {q}")
            continue
        r = same.pop(0)
        if _is_timing(q, u):  # run times of the table: compared by run_reference.py, not here
            continue
        a, b = _numbers(v), _numbers(r[2])
        zero = "should be ≈ 0" in q  # zero in theory: what is left is the solver tolerance (FEMM's baseline: 0.14 mNm)
        if len(a) != len(b) or not all(_close(x, y) or (zero and abs(x - y) < 1e-5) for x, y in zip(a, b)) or (not a and v != r[2]) or u != r[3]:
            differ.append(f"{sec} / {q}: {v} {u} -> {r[2]} {r[3]}")
    assert not missing and not differ, "\n".join(["missing:", *missing, "different:", *differ])
