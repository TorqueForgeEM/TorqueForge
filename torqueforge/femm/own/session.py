"""A field-solver session with the commands of a pyfemm session, computed by TorqueForge's own solver.

Only what TorqueForge sends to FEMM is there (planar magnetostatics ``mi_``/``mo_``, planar steady heat flow
``hi_``/``ho_``); any other command raises an ``AttributeError``. Commands that return whole tables are read with
:meth:`OwnSession.table` (the counterpart of ``runner.fast_table``).

The model is written as a normal FEMM file (``mi_saveas``), so it can be opened in FEMM. A mesh and its factorisation
order are kept (:data:`_CACHE`) and shared by the sessions of a run: only the first solution of a model meshes.
"""

from __future__ import annotations

import collections
import hashlib
import math
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from ..formula import evaluate
from .native import MU0, System, curve_h, make_mesh, unknowns

_CACHE: collections.OrderedDict = collections.OrderedDict()  # meshes and systems, the last ones used
_CACHE_SIZE = 6
_LOCK = threading.Lock()
_KEY_LOCKS: dict = {}


def _cached(key, make):
    """``make()`` once per key; sessions that need the same one at the same time wait for it."""
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        lock = _KEY_LOCKS.setdefault(key, threading.Lock())
    try:
        with lock:
            with _LOCK:
                if key in _CACHE:
                    return _CACHE[key]
            value = make()
            with _LOCK:
                _CACHE[key] = value
                while len(_CACHE) > _CACHE_SIZE:
                    _CACHE.popitem(last=False)
            return value
    finally:
        with _LOCK:
            _KEY_LOCKS.pop(key, None)


def _num(x) -> str:
    return f"{float(x):.17g}"


@dataclass
class _Line:
    a: int
    b: int
    prop: str = ""
    size: float = -1.0
    group: int = 0
    angle: float = 0.0  # arcs
    step: float = 1.0


@dataclass
class _Label:
    x: float
    y: float
    prop: str = ""
    size: float = -1.0
    magdir: float = 0.0
    formula: str = ""
    group: int = 0
    turns: int = 1


@dataclass
class _Doc:
    heat: bool = False
    precision: float = 1e-8
    depth: float = 1.0
    min_angle: float = 30.0
    materials: list = field(default_factory=list)
    bounds: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    arcs: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    path: str = ""


# property numbers of mi_modifymaterial / mi_modifyboundprop
_MATERIAL = {0: "name", 1: "mu", 2: "mu_y", 3: "hc", 4: "j", 5: "sigma", 6: "d_lam", 7: "phi", 8: "fill", 9: "lam_type"}
_BOUND = {0: "name", 9: "format", 10: "ia", 11: "oa"}


class OwnSession:
    """Drop-in replacement of ``femm.FemmSession`` (see the module text)."""

    solver = "own"

    def __init__(self, **_ignored):
        self.doc = _Doc()
        self._node_at: dict = {}
        self._geometry = None  # text of the geometry (rebuilt after a drawing command)
        self._mid: dict = {}  # middle points of the lines and arcs (selection)
        self.sol = None

    def close(self) -> None:
        self.doc, self.sol = _Doc(), None

    # ------------------------------------------------------------------------------------------------ drawing
    def newdocument(self, kind: int) -> None:
        if kind not in (0, 2):
            raise ValueError("Own field solver: only magnetic (0) and heat-flow (2) problems.")
        self.__init__()
        self.doc.heat = kind == 2

    def mi_probdef(self, frequency, units, kind, precision, depth=1.0, min_angle=30.0, *_solver) -> None:
        if frequency or units != "millimeters" or kind != "planar":
            raise ValueError("Own field solver: only planar magnetostatic problems in millimetres.")
        self.doc.precision, self.doc.depth, self.doc.min_angle = float(precision), float(depth), float(min_angle)

    def hi_probdef(self, units, kind, precision, depth=1.0, min_angle=30.0, *_solver) -> None:
        self.mi_probdef(0, units, kind, precision, depth, min_angle)

    def _touch(self) -> None:
        self._geometry = None

    def mi_addnode(self, x, y) -> None:
        x, y = float(x), float(y)
        if (x, y) not in self._node_at:
            self._node_at[x, y] = len(self.doc.nodes)
            self.doc.nodes.append((x, y))
            self._touch()

    def _node(self, x, y) -> int:
        k = self._node_at.get((float(x), float(y)))
        if k is None:
            d = np.hypot(*(np.array(self.doc.nodes) - (float(x), float(y))).T)
            k = int(d.argmin())
        return k

    def mi_addsegment(self, x1, y1, x2, y2) -> None:
        self.doc.lines.append(_Line(self._node(x1, y1), self._node(x2, y2)))
        self._touch()

    def mi_addarc(self, x1, y1, x2, y2, angle, step) -> None:
        self.doc.arcs.append(_Line(self._node(x1, y1), self._node(x2, y2), angle=float(angle), step=float(step)))
        self._touch()

    def mi_addblocklabel(self, x, y) -> None:
        self.doc.labels.append(_Label(float(x), float(y)))
        self._touch()

    def hi_drawline(self, x1, y1, x2, y2) -> None:
        self._merge_node(x1, y1), self._merge_node(x2, y2)
        self.mi_addsegment(x1, y1, x2, y2)

    def hi_drawarc(self, x1, y1, x2, y2, angle, step) -> None:
        self._merge_node(x1, y1), self._merge_node(x2, y2)
        self.mi_addarc(x1, y1, x2, y2, angle, step)

    def _merge_node(self, x, y, tol: float = 1e-6) -> None:
        if self.doc.nodes:
            k = self._node(x, y)
            if math.dist(self.doc.nodes[k], (x, y)) < tol:
                self._node_at.setdefault((float(x), float(y)), k)
                return
        self.mi_addnode(x, y)

    def _middles(self, what: str) -> np.ndarray:
        d = self.doc
        if what == "lines":
            return np.array([[(d.nodes[s.a][i] + d.nodes[s.b][i]) / 2 for i in (0, 1)] for s in d.lines])
        out = []
        for s in d.arcs:
            (xa, ya), (xb, yb) = d.nodes[s.a], d.nodes[s.b]  # sagitta to the right of a -> b (counter-clockwise arc)
            h = math.tan(math.radians(s.angle) / 4) / 2
            out.append(((xa + xb) / 2 + h * (yb - ya), (ya + yb) / 2 - h * (xb - xa)))
        return np.array(out)

    def _select(self, items: list, points: np.ndarray, x, y) -> None:
        self.doc.selected.append(items[int(np.hypot(points[:, 0] - x, points[:, 1] - y).argmin())])

    def mi_selectsegment(self, x, y) -> None:
        self._select(self.doc.lines, self._middle_cache("lines"), x, y)

    def mi_selectarcsegment(self, x, y) -> None:
        self._select(self.doc.arcs, self._middle_cache("arcs"), x, y)

    def _middle_cache(self, what: str) -> np.ndarray:
        n = len(getattr(self.doc, what))
        c = self._mid
        if what not in c or len(c[what]) != n:
            c[what] = self._middles(what)
        return c[what]

    def mi_selectlabel(self, x, y) -> None:
        last = self.doc.labels[-1]
        if (last.x, last.y) == (x, y):
            self.doc.selected.append(last)
        else:
            self._select(self.doc.labels, np.array([(q.x, q.y) for q in self.doc.labels]), x, y)

    def mi_clearselected(self) -> None:
        self.doc.selected = []

    def _sel(self, kind) -> list:
        self._touch()
        return [q for q in self.doc.selected if isinstance(q, kind)]

    def mi_setsegmentprop(self, prop, size, auto, hide, group, *_conductor) -> None:
        for s in self._sel(_Line):
            s.prop, s.size, s.group = prop, (-1.0 if auto else float(size)), int(group)

    def mi_setarcsegmentprop(self, step, prop, hide, group, *_conductor) -> None:
        for s in self._sel(_Line):
            s.prop, s.step, s.group = prop, float(step), int(group)

    def mi_setblockprop(self, prop, auto, size, circuit, magdir, group, turns) -> None:
        if circuit and circuit != "<None>":
            raise ValueError("Own field solver: circuits are not supported.")
        for q in self._sel(_Label):
            q.prop, q.size, q.group, q.turns = prop, (-1.0 if auto else float(size)), int(group), int(turns)
            q.formula, q.magdir = (magdir, 0.0) if isinstance(magdir, str) else ("", float(magdir))

    def hi_setblockprop(self, prop, auto, size, group) -> None:
        self.mi_setblockprop(prop, auto, size, "", 0.0, group, 1)

    # ------------------------------------------------------------------------------------------------ properties
    def _find(self, items: list, name: str) -> dict:
        for m in items:
            if m["name"] == name:
                return m
        raise RuntimeError(f"Own field solver: there is no property '{name}'.")

    def mi_addmaterial(self, name, mu=1.0, mu_y=1.0, hc=0.0, j=0.0, sigma=0.0, d_lam=0.0, phi=0.0, fill=1.0,
                       lam_type=0, *_rest) -> None:
        if float(mu) != float(mu_y) or lam_type:
            raise ValueError(f"Own field solver: '{name}' is not isotropic (or laminated on edge) – not supported.")
        self.doc.materials.append({"name": name, "mu": float(mu), "mu_y": float(mu_y), "hc": float(hc), "j": float(j),
                                   "sigma": float(sigma), "d_lam": float(d_lam), "fill": float(fill), "lam_type": 0,
                                   "bh": []})

    def mi_getmaterial(self, name) -> None:
        from ..materials import library

        m = library().get(name)
        if m is None:
            raise RuntimeError(f"Own field solver: '{name}' is not in the material library.")
        self.mi_addmaterial(name, m.mu_r, m.mu_r, m.hc, 0.0, m.sigma, m.d_lam, 0.0, m.lam_fill)
        self.doc.materials[-1]["bh"] = [(float(b), float(h)) for b, h in zip(m.b, m.h, strict=True)]

    def mi_modifymaterial(self, name, prop, value) -> None:
        if prop not in _MATERIAL:
            raise ValueError(f"Own field solver: material property {prop} is not supported.")
        self._find(self.doc.materials, name)[_MATERIAL[prop]] = value if prop == 0 else float(value)

    def mi_addbhpoint(self, name, b, h) -> None:
        bh = self._find(self.doc.materials, name)["bh"]
        if not bh:
            bh.append((0.0, 0.0))  # (as FEMM: every curve starts at the origin)
        if (float(b), float(h)) not in bh:
            bh.append((float(b), float(h)))
            if bh[-1][0] < bh[-2][0]:
                bh.sort(key=lambda p: p[0])

    def mi_clearbhpoints(self, name) -> None:
        self._find(self.doc.materials, name)["bh"] = []

    def mi_addboundprop(self, name, a0=0, a1=0, a2=0, phi=0, mu=0, sigma=0, c0=0, c1=0, kind=0, ia=0.0, oa=0.0) -> None:
        if kind == 0 and (a0 or a1 or a2) or kind not in (0, 4, 5, 6, 7):
            raise ValueError(f"Own field solver: boundary '{name}' (type {kind}) is not supported.")
        self.doc.bounds.append({"name": name, "format": int(kind), "ia": float(ia), "oa": float(oa)})
        self._touch()

    def mi_modifyboundprop(self, name, prop, value) -> None:
        if prop not in _BOUND:
            raise ValueError(f"Own field solver: boundary property {prop} is not supported.")
        self._find(self.doc.bounds, name)[_BOUND[prop]] = value if prop == 0 else float(value)

    def hi_addmaterial(self, name, kx, ky, qv=0.0, kt=0.0) -> None:
        if kx != ky:
            raise ValueError(f"Own field solver: '{name}' has a direction-dependent conductivity – not supported.")
        self.doc.materials.append({"name": name, "k": float(kx), "qv": float(qv)})

    def hi_addboundprop(self, name, kind, t=0.0, qs=0.0, t_inf=0.0, h=0.0, beta=0.0) -> None:
        if kind not in (0, 4, 5):
            raise ValueError(f"Own field solver: heat-flow boundary '{name}' (type {kind}) is not supported.")
        self.doc.bounds.append({"name": name, "format": int(kind), "t": float(t)})
        self._touch()

    # ------------------------------------------------------------------------------------------------ file
    def _geometry_text(self) -> str:
        """Nodes, lines, arcs and labels as in a FEMM file (what the mesh depends on, with the boundary types)."""
        if self._geometry is not None:
            return self._geometry
        d, heat = self.doc, self.doc.heat
        bound = {b["name"]: i + 1 for i, b in enumerate(d.bounds)}
        block = {m["name"]: i + 1 for i, m in enumerate(d.materials)}
        out = [f"[NumPoints] = {len(d.nodes)}"]
        out += [f"{_num(x)}\t{_num(y)}\t0\t0" + ("\t0\t0" if heat else "") for x, y in d.nodes]
        out.append(f"[NumSegments] = {len(d.lines)}")
        out += [f"{s.a}\t{s.b}\t{'-1' if s.size < 0 else _num(s.size)}\t{bound.get(s.prop, 0)}\t0\t{s.group}"
                + ("\t0" if heat else "") for s in d.lines]
        out.append(f"[NumArcSegments] = {len(d.arcs)}")
        out += [f"{s.a}\t{s.b}\t{_num(s.angle)}\t{_num(s.step)}\t{bound.get(s.prop, 0)}\t0\t{s.group}\t"
                + ("0\t0" if heat else "0") for s in d.arcs]
        holes = [q for q in d.labels if q.prop == "<No Mesh>"]
        out.append(f"[NumHoles] = {len(holes)}")
        out += [f"{_num(q.x)}\t{_num(q.y)}\t{q.group}" for q in holes]
        labels = self._blocks()
        out.append(f"[NumBlockLabels] = {len(labels)}")
        for q in labels:
            size = "-1" if q.size <= 0 else _num(math.sqrt(4.0 * (math.pi * q.size * q.size / 4.0) / math.pi))
            row = f"{_num(q.x)}\t{_num(q.y)}\t{block.get(q.prop, 0)}\t{size}\t"
            out.append(row + (f"{q.group}\t0" if heat else f"0\t{_num(q.magdir)}\t{q.group}\t{q.turns}\t0"
                              + (f'\t"{q.formula}"' if q.formula else "")))
        self._geometry = "\n".join(out) + "\n"
        return self._geometry

    def _blocks(self) -> list:
        return [q for q in self.doc.labels if q.prop != "<No Mesh>"]

    def _file_text(self) -> str:
        d = self.doc
        head = [f"[Format]      =  {'1' if d.heat else '4.0'}", "[Frequency]   =  0", f"[Precision]   =  {_num(d.precision)}",
                f"[MinAngle]    =  {_num(d.min_angle)}", "[DoSmartMesh] =  1", f"[Depth]       =  {_num(d.depth)}",
                "[LengthUnits] =  millimeters", "[ProblemType] =  planar", "[Coordinates] =  cartesian"]
        head += (['[Comment]     =  ""', "[ACSolver]    =  0", "[dT]          =  0", '[PrevSoln]    =  ""'] if d.heat else
                 ["[ACSolver]    =  0", "[PrevType]    =  0", '[PrevSoln]    =  ""', '[Comment]     =  ""'])
        head += ["[PointProps]   = 0", f"[BdryProps]   = {len(d.bounds)}"]
        for b in d.bounds:
            head += ["  <BeginBdry>", f'    <BdryName> = "{b["name"]}"', f"    <BdryType> = {b['format']}"]
            if d.heat:
                head += [f"    <Tset> = {_num(b['t'])}", *(f"    <{k}> = 0" for k in ("qs", "Tinf", "h", "beta", "TinfRad"))]
            else:
                head += [f"    <{k}> = 0" for k in ("A_0", "A_1", "A_2", "Phi", "c0", "c0i", "c1", "c1i", "Mu_ssd",
                                                    "Sigma_ssd")]
                head += [f"    <innerangle> = {_num(b['ia'])}", f"    <outerangle> = {_num(b['oa'])}"]
            head.append("  <EndBdry>")
        head.append(f"[BlockProps]  = {len(d.materials)}")
        for m in d.materials:
            head += ["  <BeginBlock>", f'    <BlockName> = "{m["name"]}"']
            if d.heat:
                head += [f"    <Kx> = {_num(m['k'])}", f"    <Ky> = {_num(m['k'])}", "    <Kt> = 0",
                         f"    <qv> = {_num(m['qv'])}", "    <TKPoints> = 0"]
            else:
                head += [f"    <Mu_x> = {_num(m['mu'])}", f"    <Mu_y> = {_num(m['mu'])}", f"    <H_c> = {_num(m['hc'])}",
                         "    <H_cAngle> = 0", f"    <J_re> = {_num(m['j'])}", "    <J_im> = 0",
                         f"    <Sigma> = {_num(m['sigma'])}", f"    <d_lam> = {_num(m['d_lam'])}", "    <Phi_h> = 0",
                         "    <Phi_hx> = 0", "    <Phi_hy> = 0", "    <LamType> = 0", f"    <LamFill> = {_num(m['fill'])}",
                         "    <NStrands> = 0", "    <WireD> = 0", f"    <BHPoints> = {len(m['bh'])}"]
                head += [f"      {_num(b)}\t{_num(h)}" for b, h in m["bh"]]
            head.append("  <EndBlock>")
        head.append("[ConductorProps]  = 0" if d.heat else "[CircuitProps]  = 0")
        return "\n".join(head) + "\n" + self._geometry_text()

    def mi_saveas(self, path) -> None:
        """Remembers the name; the file is written when it has to be meshed (:meth:`write_file` writes it any time)."""
        self.doc.path = os.fspath(path)

    def write_file(self, path: str | None = None) -> str:
        path = path or self.doc.path
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(self._file_text())
        return path

    # ------------------------------------------------------------------------------------------------ solution
    def _mesh(self):
        d = self.doc
        key = hashlib.sha256("\n".join([self._geometry_text(), repr([(b["name"], b["format"]) for b in d.bounds]),
                                        _num(d.min_angle), str(d.heat)]).encode()).hexdigest()
        return key, _cached(("mesh", key), lambda: make_mesh(self.write_file()))

    def _boundary_nodes(self, mesh, wanted) -> np.ndarray:
        """Nodes on the lines whose boundary property is one of ``wanted`` (numbers)."""
        out = np.zeros(len(mesh.nodes), bool)
        out[mesh.lines[np.isin(mesh.lines[:, 2], wanted), :2].ravel()] = True
        return out

    def _system(self) -> System:
        d = self.doc
        key, mesh = self._mesh()
        number = {m["name"]: i for i, m in enumerate(d.materials)}
        blocks = self._blocks()
        props = [(m["mu"], m["hc"], m["fill"], tuple(m["bh"])) for m in d.materials]
        use = [number.get(q.prop, -1) for q in blocks]

        def make() -> System:
            if min(use, default=-1) < 0:
                raise RuntimeError("Own field solver: a block label has no material.")
            mats = [{"b": [p[0] for p in m["bh"]], "h": [p[1] for p in m["bh"]], "fill": m["fill"]} if m["bh"]
                    else {"mu": m["mu"] * m["fill"] + 1.0 - m["fill"]} for m in d.materials]
            hc = np.zeros((len(mesh.tri), 2))
            centre = mesh.nodes[mesh.tri].mean(axis=1)
            for k, q in enumerate(blocks):
                h = d.materials[use[k]]["hc"]
                if h:
                    e = np.flatnonzero(mesh.label == k)
                    ang = np.radians(_direction(q, centre[e]))
                    hc[e, 0], hc[e, 1] = h * np.cos(ang), h * np.sin(ang)
            fixed = self._boundary_nodes(mesh, [i for i, b in enumerate(d.bounds) if b["format"] == 0])
            return System(mesh, fixed, np.array(use)[mesh.label], mats, hc)

        return _cached(("system", key, hash((tuple(props), tuple(use)))), make)

    def mi_analyze(self, *_window) -> None:
        s = self._system()
        d = self.doc
        number = {m["name"]: m for m in d.materials}
        j = np.array([number[q.prop]["j"] * 1e6 for q in self._blocks()])
        by_name = {b["name"]: b for b in d.bounds}
        turns = s.turns([(by_name[g.name]["ia"], by_name[g.name]["oa"]) for g in s.mesh.gaps])
        s.check_currents(j)
        a, info = s.solve(j, turns, s.nearest(j, turns))
        s.remember(j, turns, a)
        self.sol = _Solution(self, s, a, turns, info)

    def mi_loadsolution(self) -> None:
        """(the solution is there after mi_analyze)"""

    def hi_analyze(self, *_window) -> None:
        self.sol = _heat(self)

    # the heat-flow commands that are the same as the magnetic ones
    hi_addnode, hi_addsegment, hi_addarc, hi_addblocklabel = mi_addnode, mi_addsegment, mi_addarc, mi_addblocklabel
    hi_selectsegment, hi_selectarcsegment, hi_selectlabel = mi_selectsegment, mi_selectarcsegment, mi_selectlabel
    hi_clearselected, hi_setsegmentprop, hi_setarcsegmentprop = mi_clearselected, mi_setsegmentprop, mi_setarcsegmentprop
    hi_saveas, hi_loadsolution = mi_saveas, mi_loadsolution

    # ------------------------------------------------------------------------------------------------ results
    def table(self, command: str, columns: int) -> np.ndarray:
        """Result of a command that reads a whole table, ``columns`` values per row."""
        return np.asarray(getattr(self, command.split("(")[0])(), float).reshape(-1, columns)

    def mo_getallnodes(self) -> np.ndarray:
        return self.sol.mesh.nodes.copy()

    def mo_getallelements(self) -> np.ndarray:
        """Per element: its three nodes (from 1), centroid x, y, area [mm²], group of its block label."""
        s = self.sol
        return np.column_stack([s.mesh.tri + 1, s.centroid, s.area, s.groups])

    ho_getallnodes, ho_getallelements = mo_getallnodes, mo_getallelements

    def ho_getallt(self) -> np.ndarray:
        return self.sol.a.copy()

    def mo_numelements(self) -> int:
        return len(self.sol.mesh.tri)

    def mo_getallb(self) -> np.ndarray:
        return self.sol.b.copy()

    def mo_getalla(self) -> np.ndarray:
        return self.sol.a_mean.copy()

    def mo_groupselectblock(self, group) -> None:
        self.sol.selected.add(int(group))

    def mo_clearblock(self) -> None:
        self.sol.selected.clear()

    def mo_blockintegral(self, kind) -> float:
        if kind == 1:
            return sum(self.sol.a_integral(g) for g in self.sol.selected)
        if kind == 18:
            return self.sol.force_x()
        raise ValueError(f"Own field solver: block integral {kind} is not supported.")

    def mo_gapintegral(self, name, kind) -> float:
        if kind != 0:
            raise ValueError(f"Own field solver: air-gap integral {kind} is not supported.")
        return self.sol.gap_torque(name)

    def mo_getgapb(self, name, angle) -> tuple[float, float]:
        return self.sol.gap_b(name, float(angle))

    def mo_getb(self, x, y) -> tuple[float, float]:
        return self.sol.smooth_b(float(x), float(y))

    def mo_smooth(self, _mode) -> None:
        """(H and J per element are always the element values)"""

    def element_hj(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(H_x, H_y) [A/m], J_z [A/mm²] and μ_r per element."""
        return self.sol.hj()


def _direction(q: _Label, centre: np.ndarray) -> np.ndarray:
    """Direction of the magnetisation [deg] per element: a number or a formula in x, y, r and theta [deg]."""
    if not q.formula:
        return np.full(len(centre), q.magdir)
    x, y = centre.T
    r = np.hypot(x, y)
    names = {"x": x, "y": y, "r": r, "R": r, "theta": np.degrees(np.arctan2(y, x))}
    return np.broadcast_to(np.asarray(evaluate(q.formula, names), float), (len(centre),))


class _Solution:
    """A solved magnetostatic problem and the quantities read from it."""

    def __init__(self, session: OwnSession, system: System, a: np.ndarray, turns: np.ndarray, info: dict):
        self.system, self.mesh, self.a, self.turns, self.info = system, system.mesh, a, turns, info
        self.depth = session.doc.depth * 1e-3
        blocks = session._blocks()
        self.materials = [dict(m) for m in session.doc.materials]
        number = {m["name"]: i for i, m in enumerate(self.materials)}
        self.block_material = np.array([number[q.prop] for q in blocks])
        self.blocks = [(q.group, q.magdir, q.formula, q.size) for q in blocks]
        self.groups = np.array([q.group for q in blocks])[self.mesh.label]
        self.area = system.area2 / 2
        self.centroid = system.centroid
        self.selected: set = set()
        self._gap: dict = {}
        self._b = self._mean = self._sums = None

    @property
    def b(self) -> np.ndarray:
        if self._b is None:
            self._b = self.system.b_field(self.a)
        return self._b

    @property
    def a_mean(self) -> np.ndarray:
        if self._mean is None:
            v = self.a[self.mesh.tri]
            self._mean = (v[:, 0] + v[:, 1] + v[:, 2]) / 3
        return self._mean

    def a_integral(self, group: int) -> float:
        """∫ A dV over the blocks of a group [Wb·m²] (stack length included)."""
        if self._sums is None:
            low = int(self.groups.min())
            self._sums = low, np.bincount(self.groups - low, self.a_mean * self.area) * 1e-6 * self.depth
        low, v = self._sums
        return float(v[group - low]) if 0 <= group - low < len(v) else 0.0

    # ---- air gap
    def _harmonics(self, name: str) -> dict:
        if name not in self._gap:
            k = next((i for i, g in enumerate(self.mesh.gaps) if g.name == name), None)
            if k is None:
                raise RuntimeError(f"Own field solver: there is no air gap '{name}'.")
            g = self.mesh.gaps[k]
            br, bt = self.system.gap_field(k, self.turns, self.a)
            self._gap[name] = {"g": g, "br": br, "bt": bt}
        return self._gap[name]

    def gap_torque(self, name: str) -> float:
        """Torque of the full machine on what lies inside the air gap [Nm]: Maxwell stress on the mean radius, the sum
        over the harmonics of B_r · B_t (Parseval; the first and the highest order need a word of their own)."""
        q = self._harmonics(name)
        g, br, bt = q["g"], q["br"], q["bt"]
        s = 2 * float(br @ bt) / g.n
        if g.anti:
            if g.n % 2:  # the highest order counts twice in each factor
                alt = np.where(np.arange(g.n) % 2, -1.0, 1.0)
                s += 2 * float(br @ alt) * float(bt @ alt) / g.n ** 2
        else:
            s -= br.mean() * bt.mean()
            if g.n % 2 == 0:
                alt = np.where(np.arange(g.n) % 2, -1.0, 1.0)
                s -= float(br @ alt) * float(bt @ alt) / g.n ** 2
        r = (g.r_in + g.r_out) / 2 * 1e-3
        return math.pi * r * r * self.depth / MU0 * s

    def gap_b(self, name: str, angle: float) -> tuple[float, float]:
        """(B_r, B_t) on the mean radius at an angle [deg]: Fourier series of the element values."""
        q = self._harmonics(name)
        if "series" not in q:
            g = q["g"]
            n, pitch = g.n, math.radians(g.arc_deg / g.n)
            count = (n + 1) // 2 if g.anti else n // 2 + 1
            order = (round(180.0 / g.arc_deg) * (2 * np.arange(count) + 1) if g.anti
                     else round(360.0 / g.arc_deg) * np.arange(count))
            div = np.full(count, n / 2.0)
            div[order == 0] = n
            if not g.anti and n % 2 == 0:
                div[-1] = n
            arg = np.outer(order, (np.arange(n) + 1.5) * pitch)  # (element k lies between the pitches k + 1 and k + 2)
            c, s = np.cos(arg), np.sin(arg)
            q["series"] = order, *(m @ v / div for v in (q["br"], q["bt"]) for m in (c, s))
        order, rc, rs, tc, ts = q["series"]
        c, s = np.cos(order * math.radians(angle)), np.sin(order * math.radians(angle))
        return float(rc @ c + rs @ s), float(tc @ c + ts @ s)

    # ---- H, J, μ per element
    def hj(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b, mat = self.b, self.block_material[self.mesh.label]
        bm = np.hypot(b[:, 0], b[:, 1])
        mu = np.ones(len(b))
        for i, m in enumerate(self.materials):
            e = mat == i
            if not e.any():
                continue
            c = self.system.curves[i]
            if c is None:
                mu[e] = m["mu"] * m["fill"] + 1.0 - m["fill"]
            else:
                h = curve_h(c, bm[e])
                raw = m["bh"][1]
                mu[e] = np.where(bm[e] < 1e-20, raw[0] / (MU0 * raw[1]), bm[e] / (MU0 * np.where(h > 0, h, 1.0)))
        h = b / (MU0 * mu)[:, None]
        for k, (_group, magdir, formula, _size) in enumerate(self.blocks):
            hc = self.materials[self.block_material[k]]["hc"]
            if hc:
                e = np.flatnonzero(self.mesh.label == k)
                t = np.radians(_direction(_Label(0, 0, magdir=magdir, formula=formula), self.centroid[e]))
                h[e, 0] -= hc * np.cos(t)
                h[e, 1] -= hc * np.sin(t)
        j = np.array([m["j"] for m in self.materials])[mat]
        return h.astype(np.float32), j.astype(np.float32), mu

    # ---- force and field at a point (2.5D slices of the axial-flux machines)
    def _air(self) -> np.ndarray:
        """Per block: nothing that carries a force (μ_r = 1, no B–H curve, no magnet, no current)."""
        free = np.array([m["mu"] == 1 and not m["bh"] and m["hc"] == 0 and m["j"] == 0 for m in self.materials])
        return free[self.block_material]

    def _mask(self) -> np.ndarray:
        """Weight per node (1: on the selected blocks, 0: on every other solid part and the outer boundary; in the air
        between them 0 or 1, on either side of the middle of a potential solved there – Henrotte's weighting)."""
        from scipy.sparse import coo_matrix, csc_matrix
        from scipy.sparse.linalg import splu

        tri, label, n = self.mesh.tri, self.mesh.label, len(self.mesh.nodes)
        chosen = np.isin(np.array([q[0] for q in self.blocks]), list(self.selected))[label]
        solid = ~self._air()[label]
        v = np.full(n, -1.0)
        e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1).astype(np.int64)
        key, count = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
        edge = key[count == 1]
        v[edge // n] = v[edge % n] = 0
        v[tri[solid & ~chosen]] = 0.0
        v[tri[chosen]] = 1.0  # (parts that touch each other are refused below)
        if (v[tri[chosen]] == 0).any() or (v[tri[solid & ~chosen]] != 0).any():
            raise RuntimeError("Own field solver: the parts the force acts on are not surrounded by air.")
        size = np.array([q[3] for q in self.blocks])[label]
        w = np.where(size > 0, np.sqrt(np.pi * np.maximum(size, 0) ** 2 / 4), np.sqrt(self.area))
        b, c = self.system.gb, self.system.gc
        ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) * (w / self.area)[:, None, None]
        m = csc_matrix(coo_matrix((ke.ravel(), (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
                                  shape=(n, n)))
        free, known = np.flatnonzero(v < 0), np.flatnonzero(v >= 0)
        if len(free):
            v[free] = splu(m[free][:, free], permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(
                -(m[free][:, known] @ v[known]))
        return (v > 0.5).astype(float)

    def force_x(self) -> float:
        """x component of the force on the selected blocks [N] (weighted Maxwell stress, model depth included)."""
        w = self._mask()[self.mesh.tri]
        gx = -np.einsum("ij,ij->i", w, self.system.gb) / self.system.area2 * 1e3
        gy = -np.einsum("ij,ij->i", w, self.system.gc) / self.system.area2 * 1e3
        bx, by = self.b.T
        return float(np.sum(((bx * bx - by * by) * gx + 2 * bx * by * gy) * self.area)
                     * 1e-6 * self.depth / (2 * MU0))

    def smooth_b(self, x: float, y: float) -> tuple[float, float]:
        """B at a point [T], linear between corner values like FEMM's smoothed field: around a corner the mean over the
        elements of the same material, at a material border from the field along the border."""
        if not hasattr(self, "_corner"):
            p = self.mesh.nodes[self.mesh.tri]
            self._corner = {}
            self._reach = ((p - self.centroid[:, None]) ** 2).sum(axis=2).max(axis=1)
            order = np.argsort(self.mesh.tri.ravel(), kind="stable")
            self._at = order // 3, np.searchsorted(self.mesh.tri.ravel()[order], np.arange(len(self.mesh.nodes) + 1))
            self._row = None, None, None, None, None
        if self._row[0] != y:  # the elements that reach this height (the points of a line follow each other)
            dy2, limit = (self.centroid[:, 1] - y) ** 2, self._reach * (1 + 1e-9)
            k = np.flatnonzero(dy2 <= limit)
            self._row = y, k, self.centroid[k, 0], dy2[k], limit[k]
        _y, near, cx, dy2, limit = self._row
        near = near[(cx - x) ** 2 + dy2 <= limit]
        if not len(near):
            return 0.0, 0.0
        q = self.mesh.nodes[self.mesh.tri[near]]
        gb, gc = self.system.gb[near], self.system.gc[near]
        lam = np.stack([(gb[:, i] * (x - q[:, (i + 1) % 3, 0]) + gc[:, i] * (y - q[:, (i + 1) % 3, 1]))
                        for i in range(3)], 1) / self.system.area2[near][:, None]
        k = int(lam.min(axis=1).argmax())
        if lam[k].min() < -1e-6:
            return 0.0, 0.0
        e = int(near[k])
        v = sum(lam[k, i] * self._corner_b(e, i) for i in range(3))
        return float(v[0]), float(v[1])

    def _corner_b(self, e: int, i: int) -> np.ndarray:
        def first_mu(m: dict) -> float:  # (a nonlinear material: of its first point; its "mu" is a placeholder, 1)
            return m["bh"][1][0] / (MU0 * abs(m["bh"][1][1])) if len(m["bh"]) > 1 else m["mu"]

        tri, node = self.mesh.tri, int(self.mesh.tri[e, i])
        lab = self.mesh.label
        key = (node, int(lab[e]))
        if key in self._corner:
            return self._corner[key]
        ring = self._at[0][self._at[1][node]:self._at[1][node + 1]]

        def same(a: int, b: int) -> bool:
            if lab[a] == lab[b]:
                return True
            (ma, mb), (qa, qb) = (self.block_material[lab[[a, b]]], (self.blocks[lab[a]], self.blocks[lab[b]]))
            m, k = self.materials[ma], self.materials[mb]
            return qa[1] == qb[1] and (ma == mb or (first_mu(m) == first_mu(k) and m["hc"] == k["hc"]))

        xy, b = self.mesh.nodes, self.b
        if all(same(e, j) for j in ring):
            z = 1.0 / np.hypot(*(self.centroid[ring] - xy[node]).T)
            out = (b[ring] * z[:, None]).sum(axis=0) / z.sum()
            self._corner[key] = out
            return out
        total, weight, along = np.zeros(2), 0.0, []
        for turn in (-1, 1):  # to both sides around the corner up to the border of the block
            k = e
            for _ in range(len(ring)):
                side = int(tri[k, (list(tri[k]).index(node) + turn) % 3])
                nxt = [j for j in ring if j != k and side in tri[j]]
                if not nxt:  # edge of the mesh: the value of this element
                    return b[k].copy()
                if lab[nxt[-1]] != lab[e]:
                    t = xy[side] - xy[node]
                    ln = math.hypot(*t)
                    t = t / ln
                    bn, bt = (self.a[side] - self.a[node]) / (ln * 1e-3), float(b[k] @ t)
                    total += 0.5 / ln * np.array([t[0] * bt + t[1] * bn, t[1] * bt - t[0] * bn])
                    weight += 0.5 / ln
                    along.append(t)
                    break
                k = nxt[-1]
        if len(along) == 2 and -float(along[0] @ along[1]) <= 0.985:  # a corner of the border: the largest |B| there
            big = max(float(np.hypot(*b[j])) for j in ring if lab[j] == lab[e])
            size = float(np.hypot(*b[e]))
            return b[e] * big / size if size else np.zeros(2)  # (differs from element to element: not kept)
        out = total / weight if weight else np.zeros(2)
        self._corner[key] = out
        return out


class _HeatSolution:
    def __init__(self, session, mesh, t, groups):
        self.mesh, self.a, self.groups = mesh, t, groups
        p = mesh.nodes[mesh.tri]
        self.centroid = p.mean(axis=1)
        u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        self.area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2


def _heat(session: OwnSession) -> _HeatSolution:
    """Steady heat flow: −div(k grad T) = q_v with fixed temperatures and periodic sides (linear: one solution)."""
    from scipy.sparse import coo_matrix, csc_matrix
    from scipy.sparse.linalg import splu

    d = session.doc
    _key, mesh = session._mesh()
    blocks = session._blocks()
    number = {m["name"]: m for m in d.materials}
    k = np.array([number[q.prop]["k"] for q in blocks])[mesh.label]
    qv = np.array([number[q.prop]["qv"] for q in blocks])[mesh.label]
    n = len(mesh.nodes)
    fixed, value = np.zeros(n, bool), np.zeros(n)
    for i, b in enumerate(d.bounds):
        if b["format"] == 0:
            on = session._boundary_nodes(mesh, [i])
            fixed |= on
            value[on] = b["t"]
    per = mesh.periodic.copy()
    # periodic pairs with one fixed node: both are fixed (nothing to merge)
    dof, sign, nd = unknowns(n, per, np.zeros(n, bool))
    p = mesh.nodes[mesh.tri]
    gb = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
    gc = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
    a2 = gb[:, 0] * gc[:, 1] - gb[:, 1] * gc[:, 0]
    ke = (gb[:, :, None] * gb[:, None, :] + gc[:, :, None] * gc[:, None, :]) * (k / (2 * a2))[:, None, None]
    sg = sign[mesh.tri]
    ke = ke * sg[:, :, None] * sg[:, None, :]
    t = dof[mesh.tri]
    rows, cols = np.repeat(t, 3, axis=1).ravel(), np.tile(t, (1, 3)).ravel()
    ok = (rows >= 0) & (cols >= 0)
    m = csc_matrix(coo_matrix((ke.ravel()[ok], (rows[ok], cols[ok])), shape=(nd, nd)))
    f = np.zeros(nd)
    np.add.at(f, t.ravel(), (sg * (qv * a2 / 6 * 1e-6)[:, None]).ravel())
    x, known = np.zeros(nd), np.zeros(nd, bool)
    on = np.flatnonzero(fixed & (dof >= 0))
    known[dof[on]], x[dof[on]] = True, value[on]
    free = np.flatnonzero(~known)
    if not known.any():
        raise RuntimeError("Own field solver: the heat-flow problem has no fixed temperature.")
    x[free] = splu(m[free][:, free], permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(
        f[free] - m[free][:, np.flatnonzero(known)] @ x[known])
    groups = np.array([q.group for q in blocks])[mesh.label]
    return _HeatSolution(session, mesh, np.where(dof >= 0, sign * x[dof], 0.0), groups)
