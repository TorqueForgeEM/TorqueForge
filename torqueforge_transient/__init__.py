"""Transient (time-stepping) 2D solver of TorqueForge – the alternative to the multistatic FEMM rotation.

The rotor turns at constant speed, the currents (or the phase voltages) follow the time, and the eddy currents in
magnets, sleeve, wedges, shaft and solid iron are part of the solution, with their field reaction. The result of a
run is a :class:`TransientSweep`: a ``SweepResult`` of the last (steady-state) electrical period, so torque,
back-EMF, dq quantities, iron losses and every other evaluation of TorqueForge work with it; the eddy-current
losses come from the solved currents (:mod:`.losses`).

Stack (commercially usable): Netgen (LGPL-2.1) for the mesh, NumPy/SciPy (BSD) for the FE assembly, MKL Pardiso
(Intel Simplified Software License) or SciPy's SuperLU as direct solver. No FEMM in the loop.

Script use::

    from torqueforge.api import Model
    import torqueforge_transient as tt

    m = Model("spmsm")
    sw = tt.transient_rotation(m, speed_rpm=3000)          # current feed, eddy currents from the Materials tab
    sw.torque, sw.flux_linkage, sw.transient.eddy_mean
    tt.losses.magnet_losses(sw, data)                        # MagnetLossResult (2D + labelled end correction)

AC winding losses next to the multistatic analyses (the Analyses card *AC Winding Losses*): :mod:`.ac_multistatic`.
See ``README.md`` of this package for the method and the limits.
"""

from __future__ import annotations

from .machine import ConductorData, build_conductors, build_machine
from .study import (
    TransientInfo,
    TransientSettings,
    TransientSweep,
    auto_substeps,
    conductor_data,
    conductor_data_from_materials,
    run_rotation,
)

__all__ = ["ConductorData", "TransientInfo", "TransientSettings", "TransientSweep", "auto_substeps",
           "build_conductors", "build_machine", "conductor_data", "conductor_data_from_materials", "run_rotation",
           "transient_rotation"]


def transient_rotation(model, *, speed_rpm: float | None = None, steps_per_60: int | None = None,
                       open_circuit: bool = False, settings: TransientSettings | None = None, progress=None,
                       should_stop=None) -> TransientSweep:
    """Transient rotation of a ``torqueforge.api.Model`` with its own inputs: speed (Operating Point), positions
    per 60° el. (Analyses), conductivities and segmentation (Materials), phase resistance and connection
    (Windings). ``open_circuit``: without stator current. The loss evaluation of TorqueForge (``Model.run``
    results, ``core.losses_of``) uses the transient eddy currents once :func:`losses.install` ran."""
    from torqueforge import core

    from . import losses

    inp = model._inp
    st = settings or TransientSettings()
    a = core.analysis_values(inp)
    speed = float(speed_rpm if speed_rpm is not None else a.get("speed_rpm", 3000.0))
    spp = int(steps_per_60 if steps_per_60 is not None else a.get("oc_steps_per_60" if open_circuit
                                                                  else "steps_per_60", 16))
    cu = model.copper()
    r_s = 0.0 if cu.get("error") else float(cu.get("R_s", 0.0))
    conn = model.values("winding").get("connection", "star")
    cd = conductor_data_from_materials(core.material_values(inp), st)
    losses.install()
    from .study import register_project_classes

    register_project_classes()
    return run_rotation(model.femm_model(), steps_per_60=spp, speed_rpm=speed, scale=0.0 if open_circuit else 1.0,
                        settings=st if not open_circuit else TransientSettings(**{**st.__dict__, "feed": "current"}),
                        conductors=cd, r_phase=r_s, connection=conn, progress=progress, should_stop=should_stop,
                        label="transient open circuit" if open_circuit else "transient rotation")
