import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from torqueforge.geometry import MACHINE_TYPES
from torqueforge.gui.topology_selector import FAMILY_OF, TopologySelector, base_type


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_every_type_is_reachable_in_exactly_one_family_list(app):
    sel = TopologySelector()
    found = [c.itemData(i) for c in sel.combos.values() for i in range(c.count()) if c.itemData(i)]
    assert sorted(found) == sorted(MACHINE_TYPES)
    assert {base_type(t) for t in MACHINE_TYPES} == set(FAMILY_OF)


def test_arrangement_keeps_the_design_and_family_recalls_the_last_design(app):
    sel = TopologySelector()
    seen = []
    sel.changed.connect(seen.append)
    sel.set_type("synrm_u", silent=True)
    sel.buttons["outer"].click()
    sel.buttons["double"].click()
    assert seen == ["outer_synrm_u", "double_synrm_u"]
    assert sel.currentData() == "double_synrm_u"
    sel.family_buttons["pmsm"].click()  # the PM design last used: the single V shown at startup
    assert seen[-1] == "double_ipmsm_v" and sel.family_buttons["pmsm"].isChecked()
    sel.family_buttons["synrm"].click()  # back: the design used last in that family
    assert seen[-1] == "double_synrm_u"
    sel.set_type("ipmsm_v", silent=True)  # e.g. a declined topology change: no signal
    assert seen[-1] == "double_synrm_u" and sel.buttons["inner"].isChecked()


def test_outer_runner_eesm_is_isotropic_when_first_chosen(app):
    sel = TopologySelector()
    sel.set_type("eesm", silent=True)  # salient pole inner runner
    sel.buttons["outer"].click()
    assert sel.currentData() == "outer_eesm_non_salient"
    sel.set_type("outer_eesm", silent=True)  # chosen by hand: kept
    sel.buttons["inner"].click()
    sel.buttons["outer"].click()
    assert sel.currentData() == "outer_eesm"
    sel = TopologySelector()  # family chosen in the outer runner
    sel.buttons["outer"].click()
    sel.family_buttons["eesm"].click()
    assert sel.currentData() == "outer_eesm_non_salient"


def test_arrangement_there_and_back_keeps_the_design_of_each_arrangement(app):
    """Salient-pole EESM → Outer (isotropic, the pair default) → Inner: the salient-pole EESM again."""
    sel = TopologySelector()
    sel.set_type("eesm", silent=True)
    sel.buttons["outer"].click()
    assert sel.currentData() == "outer_eesm_non_salient"
    sel.buttons["inner"].click()
    assert sel.currentData() == "eesm"
    sel.buttons["double"].click()
    sel.buttons["inner"].click()
    assert sel.currentData() == "eesm"


def test_declined_change_does_not_count_as_seen(app):
    """A topology change the window declines (restored silently) does not use up the pair default;
    New / Open forget the designs chosen so far."""
    sel = TopologySelector()
    sel.set_type("eesm", silent=True)
    decline = lambda tid: sel.set_type("eesm", silent=True)  # e.g. "discard the results? – No"
    sel.changed.connect(decline)
    sel.buttons["outer"].click()
    assert sel.currentData() == "eesm"
    sel.changed.disconnect(decline)
    sel.buttons["outer"].click()
    assert sel.currentData() == "outer_eesm_non_salient"
    sel.set_type("outer_eesm", silent=True)
    sel.reset_memory()
    sel.set_type("eesm", silent=True)
    sel.buttons["outer"].click()
    assert sel.currentData() == "outer_eesm_non_salient"
