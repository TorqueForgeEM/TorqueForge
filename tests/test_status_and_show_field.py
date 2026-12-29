"""The status line while a run solves (what and its step – the details in the log) and "Show Field" of the graphs:
the field plot of the analysis a graph comes from. No FEMM run."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from torqueforge.gui.results_panel import (VIEW_AS, VIEW_DM, VIEW_FM, VIEW_LOSS, VIEW_MECH, VIEW_OC, VIEW_PM,
                                           VIEW_ROTATION,
                                           field_view_of, short_status)


@pytest.mark.parametrize("text, short", [
    ("Efficiency map: 120/1008 solutions on 2 FEMM instances – Î = 120 A, γ = 30° (≈ 85 s left)",
     "Solving Efficiency map · 120/1008 solutions (≈ 85 s left)"),
    ("Rotation: 12/36 solutions – position 12 (≈ 20 s left)", "Solving Rotation · 12/36 solutions (≈ 20 s left)"),
    ("Single Position, 2.5D (FEMM): FEMM: 5/5 slices solved – 2 s",
     "Solving Single Position, 2.5D (FEMM) · 5/5 slices solved"),
    ("Short-circuit map: transient 3/12 at 3000 rpm / 40.0 Nm", "Solving Short-circuit map · transient 3/12"),
    ("Demagnetisation: short-circuit transient at 3000 rpm…", "Solving Demagnetisation · short-circuit transient"),
    ("Drawing model…", "Drawing model…"),
])
def test_the_status_line_says_what_is_solved_and_its_step(text, short):
    assert short_status(text) == short


def test_a_graph_leads_to_the_field_of_its_analysis():
    views = [VIEW_ROTATION, VIEW_OC, VIEW_FM, VIEW_LOSS, VIEW_PM, VIEW_DM + "Overcurrent (−i_d)"]
    assert field_view_of("Losses: Total Breakdown (Copper, Iron, Rotor)", views) == VIEW_LOSS
    assert field_view_of("Magnet Losses: Harmonics and Magnets", views) == VIEW_PM
    assert field_view_of("Rotation: Torque", views) == VIEW_ROTATION
    assert field_view_of("Open Circuit: Cogging Torque", views) == VIEW_OC
    assert field_view_of("Current Angle Sweep at Î_max (from the Flux Maps)", views) == VIEW_FM
    assert field_view_of("Torque–Speed: Torque and Power", views + [VIEW_AS]) == VIEW_AS
    assert field_view_of("Demagnetisation: demagnetised share vs. current", views).startswith(VIEW_DM)
    assert field_view_of("Mechanics: centrifugal stress vs. speed", views + [VIEW_MECH]) == VIEW_MECH
    assert field_view_of("Rotation: Torque", [VIEW_OC]) is None  # (no field results of it: no button)
    assert field_view_of("Simulation model: tables", views) is None
