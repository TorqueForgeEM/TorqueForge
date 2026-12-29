"""TorqueForge engine: the UI-free core every front end works on (Qt window, scripting API, web, batch, optimiser).

    from torqueforge.engine import Session

    s = Session("ipmsm_v")
    s.set("stator_outer_radius", 125.0)
    s.run("static", "rotation", on_event=print)
    print(s.metrics()["torque_mean"])

Axial- and transverse-flux machines: the same interface through :func:`new_session` / :func:`open_session`
(:mod:`torqueforge.engine.machine_class`).

This package never imports Qt or ``torqueforge.gui`` (checked by ``tests/test_engine_ui_free.py``).
"""

from .derived import Evaluator, evaluate
from .execution import (
    Cancelled,
    CancelToken,
    Event,
    Failed,
    Finished,
    Job,
    PartProgress,
    Progress,
    RunSpec,
    SyncExecutor,
    ThreadExecutor,
    femm_budget,
    set_femm_budget,
    total_budget,
)
from .machine_class import MACHINE_CLASSES, MachineSession, machine_types, new_session, open_session, session_class
from .results import PART_NAMES, Results
from .session import ANALYSES, Session, coerce, types

__all__ = ["ANALYSES", "MACHINE_CLASSES", "PART_NAMES", "CancelToken", "Cancelled", "Evaluator", "Event", "Failed", "Finished",
           "Job", "MachineSession", "PartProgress", "Progress", "Results", "RunSpec", "Session", "SyncExecutor",
           "ThreadExecutor", "coerce", "evaluate", "femm_budget", "machine_types", "new_session", "open_session", "session_class",
           "set_femm_budget", "total_budget", "types"]
