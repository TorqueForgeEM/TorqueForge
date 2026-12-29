"""Areas of every polygon of the machine types (sector and full machine) against the stored values of
``data/geometry_areas.json``: a change of the geometry kernel must not move them unnoticed.

    python -m tests.test_geometry_areas      # writes the values anew (after an intended change)
"""

import json
from pathlib import Path

import pytest

from torqueforge.geometry import generate_machine

from .legacy import legacy_params

FILE = Path(__file__).parent / "data" / "geometry_areas.json"
TYPES = ("eesm", "eesm_non_salient", "ipmsm_double_v", "ipmsm_spoke", "ipmsm_v", "spmsm", "synrm")


def areas(type_id: str, view: str) -> dict:
    m = generate_machine(type_id, legacy_params(type_id), full_machine=(view == "full"))
    assert m.valid
    out = {"airgap": m.airgap.area}
    for side in ("stator", "rotor"):
        out |= {f"{side} {k}": g.area for k, g in getattr(m, side).items() if hasattr(g, "area")}
    return {k: round(float(v), 6) for k, v in out.items()}


@pytest.mark.parametrize("type_id", TYPES)
@pytest.mark.parametrize("view", ["sector", "full"])
def test_areas(type_id, view):
    ref = json.loads(FILE.read_text(encoding="utf-8"))[type_id][view]
    assert areas(type_id, view) == pytest.approx(ref, rel=1e-6, abs=1e-4)


if __name__ == "__main__":
    FILE.write_text(json.dumps({t: {v: areas(t, v) for v in ("sector", "full")} for t in TYPES}, indent=1) + "\n",
                    encoding="utf-8")
