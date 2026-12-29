"""The machine classes: radial-, axial- and transverse-flux machines behind one interface.

    from torqueforge.engine import new_session, open_session

    s = new_session("axial", "double_rotor")      # or "radial" / "transverse"
    s.update(slots=12, pole_pairs=5)
    s = open_session("machine.tqf")                # the session of whatever class the project holds

:class:`MachineSession` is what every session offers; :data:`MACHINE_CLASSES` names the module and class of each kind.
They are imported when they are used first: the engine itself depends on none of the 3D packages.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Protocol, runtime_checkable

from .. import core

# machine class (core.machine_class) -> (module, class) of its session
MACHINE_CLASSES: dict[str, tuple[str, str]] = {
    "radial": ("torqueforge.engine.session", "Session"),
    "axial": ("torqueforge3d.session3d", "AxialSession"),
    "transverse": ("torqueforge3d.session3d", "TransverseSession"),
}


@runtime_checkable
class MachineSession(Protocol):
    """The interface of the sessions of every machine class (see :class:`torqueforge.engine.Session`)."""

    machine_class: str  # its key in MACHINE_CLASSES

    # inputs
    @property
    def type_id(self) -> str: ...
    def sections(self) -> list[str]: ...
    def keys(self, section: str | None = None) -> list[str]: ...
    def schema(self) -> list[dict]: ...
    def describe(self, name: str, section: str | None = None) -> dict: ...
    def get(self, name: str, section: str | None = None) -> Any: ...
    def set(self, name: str, value: Any, section: str | None = None) -> Any: ...
    def update(self, values: dict | None = None, section: str | None = None, **kw: Any) -> Any: ...
    def subscribe(self, fn: Any) -> Any: ...

    # geometry, checks
    def machine(self) -> Any: ...
    @property
    def valid(self) -> bool: ...
    def check(self) -> list[str]: ...

    # runs
    def select_analyses(self, *analyses: str) -> None: ...
    def pending(self, force: bool = False) -> list[str]: ...
    def run(self, *analyses: str, **options: Any) -> Any: ...

    # results
    @property
    def results(self) -> Any: ...
    @property
    def stale(self) -> list[str]: ...
    def metrics(self) -> dict[str, float]: ...
    def clear_results(self) -> Any: ...

    # plain data, project file
    def to_dict(self) -> dict: ...
    def save(self, path: str) -> str: ...
    def copy(self) -> Any: ...
    def close(self) -> None: ...


def session_class(kind: str) -> type:
    """The session class of a machine class ("radial", "axial", "transverse")."""
    if kind not in MACHINE_CLASSES:
        raise ValueError(f"Unknown machine class '{kind}'. Known: {', '.join(MACHINE_CLASSES)}")
    module, name = MACHINE_CLASSES[kind]
    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as e:
        package = module.split(".", 1)[0]
        if e.name != package:  # (a missing dependency of an installed package: its own message)
            raise
        raise RuntimeError(f"Machines of the class '{kind}' need the package {package}, which is not installed.") from e


def new_session(kind: str = "radial", type_id: str | None = None) -> MachineSession:
    """A session with the default machine of a class (``type_id``: one of ``machine_types(kind)``)."""
    cls = session_class(kind)
    return cls() if type_id is None else cls(type_id)


def machine_types(kind: str = "radial") -> dict[str, str]:
    """The machine types of a class: ``{type id: name}``."""
    if kind == "radial":
        from .session import types

        return types()
    return session_class(kind).types()


def open_session(source: dict | str | os.PathLike) -> MachineSession:
    """The session of an inputs dict (``to_dict``) or of a project file (with its stored results), whatever its machine
    class."""
    if isinstance(source, dict):
        return session_class(core.machine_class(source)).from_dict(source)
    from ..project import load

    path = os.fspath(source)
    return session_class(core.machine_class(load(path, with_results=False).inputs)).load(path)
