"""2.5D model of an axial-flux machine: planar FEMM models of circumferential sections at several radii.

The active radial range R_i … R_o is split into ``n`` rings of equal width Δr. The ring at the mean radius r_k is cut
out of every layer (:func:`.section.layer_intervals`) and unrolled: x = r_k·θ along the circumference, y = z along the
axis; a planar FEMM problem of depth Δr. Its sides x = 0 and x = r_k·θ_sector are (anti-)periodic, the ends of the
model (beyond the end air) have A = 0.

* currents flow radially, i.e. out of the plane (+r = the out-of-plane direction of (x, y) = (θ, z)); a coil side
  carries J = ± N_c·i/(a·A_side) with its own cross-section A_side at that radius (all ampere-turns of the coil);
* magnets along ±y (= ±z);
* per slice: the circumferential force F_x on the rotor parts (weighted stress tensor, FEMM block integral 18) and the
  flux linkage per phase from the mean A of the coil sides (as the radial-flux models);
* machine: T = repeats · Σ_k r_k F_x,k, ψ = repeats · Σ_k ψ_k (the coil end turns and the radial edges of the discs
  are not modelled – the 3D model has them).
"""

from __future__ import annotations

import contextlib
import itertools
import math
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from torqueforge.femm.model import DEFAULT_SOLVER
from torqueforge.femm.sketch import Sketch

from ..progress import StepText
from .geometry import COIL, GAP, MAGNET, RIRON, SIRON, TOOTH, AfmModel, build_afm, operating_currents
from .materials import material_specs
from .section import coil_side_area, coil_side_sign, model_section

ROTOR_IRON_GROUP, MAGNET_GROUP, STATOR_GROUP = 4, 5, 3
SIDE_GROUP = 100  # coil sides with their own current density: groups 100, 101, …
MESH_FACTOR = {"coarse": 1.0, "normal": 0.6, "fine": 0.35}


def coil_group(phase: int, sign: int) -> int:
    return 10 + 2 * phase + (0 if sign > 0 else 1)


@dataclass
class SliceModel:
    """FEMM description of one slice (the interface :func:`write_slice` draws)."""

    sketch: Sketch
    materials: dict  # name -> {"library"} | {"bh": (B, H)} | {"mu", "Hc", "J"}, optional "lam_fill"
    boundaries: dict  # name -> {"format": 4 | 5}
    depth_mm: float
    radius: float
    length: float  # x extent [mm]
    side_area_mm2: float  # cross-section of one coil side in this slice
    gaps: list  # (y_mid, gap_rotor) of every air gap
    precision: float = 1e-8
    min_angle: float = 30.0
    coil_groups: list = field(default_factory=list)  # (group, phase, sign, area of the whole side) of every side
    # (empty: the groups of coil_group with the common side area ``side_area_mm2``)
    magnets: list = field(default_factory=list)  # (x0, x1, z0, z1, ±1 along z) of every magnet piece [mm]


MAX_SEGMENT_MM = 10.0  # longest segment of the layer interfaces in a slice
FIELD_NU = 400  # field pictures: sample points along the sector


def slice_radii(p: dict, n: int) -> tuple[np.ndarray, float]:
    """Mean radii and width of the n slices over the teeth R_i … R_o. A magnet overhang beyond them is not in the
    2.5D model (its flux reaches the teeth in 3D; slices over it, teeth assumed, overestimate the torque by ~8 % at
    3 mm): the 3D and the hybrid model include it."""
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    dr = (r_o - r_i) / n
    return r_i + dr * (np.arange(n) + 0.5), dr


def _mesh_size(kind: str, thickness: float, g: float, q: float) -> float:
    if kind == GAP:
        return q * g / 2
    return q * min(max(thickness / 4, g / 2), 4.0)


def build_slice(m: AfmModel, r: float, depth: float, quality: str = "normal", currents=None) -> SliceModel:
    """Planar FEMM model of the section of ``m`` at radius ``r`` (depth Δr = ``depth``)."""
    p = m.params
    q = MESH_FACTOR.get(quality, 0.6)
    g = float(p["g"])
    a_hi = 360.0 if m.full else m.sector_deg
    k = math.pi / 180 * r
    length = a_hi * k
    sec = [_without_slivers(ivs, k) for ivs in model_section(m, r)]
    sk = Sketch(tol=1e-6)
    mats = material_specs(p)
    if not p.get("nonlinear", True):  # linear iron: the initial permeability of the B–H curves
        mats = {k: _linear(v) for k, v in mats.items()}
    materials = {"Air": {"mu": 1.0, "Hc": 0.0, "J": 0.0}, "Rotor iron": mats["Rotor iron"],
                 "Stator iron": mats["Stator iron"],
                 "Magnet": {"mu": mats["Magnet"]["mu"], "Hc": mats["Magnet"]["Hc"], "J": 0.0}}
    currents = m.currents if currents is None else currents
    side_area = None
    sides = []  # coil sides: (x, y, mesh size, coil, current direction, area of the piece, area of the whole side)
    magnets = []
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    gaps = []
    # horizontal lines at every layer interface, vertical lines at every interval boundary
    zs = sorted({la.z0 for la in m.layers} | {m.layers[-1].z1})
    for z in zs:
        sk.line((0.0, z), (length, z))
    # every interface line in pieces of at most MAX_SEGMENT_MM: FEMM's mesher puts no points on the segments, and a
    # long segment between the corners of two layers (a magnet edge below, a tooth-shoe edge above) can make it fail
    # ("meshing failed", e.g. a double rotor at some rotor positions) – the new nodes lie between the corners
    for z in zs:
        xs = {0.0, length}
        for la, ivs in zip(m.layers, sec, strict=True):
            if abs(la.z0 - z) < 1e-9 or abs(la.z1 - z) < 1e-9:
                xs |= {iv.a0 * k for iv in ivs} | {iv.a1 * k for iv in ivs}
        for xa, xb in itertools.pairwise(sorted(xs)):
            n = math.ceil((xb - xa) / MAX_SEGMENT_MM - 1e-9)
            for j in range(1, n):
                sk.node((xa + (xb - xa) * j / n, z))
    for li, (la, ivs) in enumerate(zip(m.layers, sec, strict=True)):
        if la.kind == GAP:
            gaps.append((0.5 * (la.z0 + la.z1), la.gap_rotor))
        for x in sorted({0.0, length, *(iv.a0 * k for iv in ivs), *(iv.a1 * k for iv in ivs)}):
            sk.line((x, la.z0), (x, la.z1))
        h = _mesh_size(la.kind, la.thickness, g, q)
        for iv in ivs:
            x0, x1 = iv.a0 * k, iv.a1 * k
            xm, ym = 0.5 * (x0 + x1), 0.5 * (la.z0 + la.z1)
            f = iv.face
            hh = min(h, max((x1 - x0) / 2, 0.05))
            if f is None:
                sk.label(xm, ym, "Air", mesh_size=hh)
            elif f.kind == MAGNET:
                sk.label(xm, ym, "Magnet", mesh_size=hh, magdir=90.0 if f.mag > 0 else 270.0, group=MAGNET_GROUP)
                magnets.append((x0, x1, la.z0, la.z1, 1 if f.mag > 0 else -1))
            elif f.kind == RIRON:
                sk.label(xm, ym, "Rotor iron", mesh_size=hh, group=ROTOR_IRON_GROUP)
            elif f.kind in (SIRON, TOOTH):
                sk.label(xm, ym, "Stator iron", mesh_size=hh, group=STATOR_GROUP)
            elif f.kind == COIL and not r_i - 1e-9 <= r <= r_o + 1e-9:  # an end turn (outside the teeth): no current
                sk.label(xm, ym, "Air", mesh_size=hh)
            elif f.kind == COIL:
                c = next(c for c in m.coils if c.layer == li and c.tooth == f.coil)
                s = c.sign * coil_side_sign(m, iv)
                piece = (x1 - x0) * la.thickness
                sides.append((xm, ym, hh, c, s, piece, coil_side_area(m, iv, la.thickness)))
    # the coil sides: one material per phase and direction when all sides are alike (the plain machine); else (skewed
    # or cut coils, single-layer slots) every side its own current density N·i/(a·A) with A of the whole side
    alike = sides and all(abs(full - sides[0][6]) <= 1e-3 * sides[0][6] and abs(piece - full) <= 1e-3 * full
                          for *_x, piece, full in sides)
    coil_groups = []
    for n, (xm, ym, hh, c, s, _piece, full) in enumerate(sides):
        j = s * int(p["turns"]) * currents[c.phase] / int(p["parallel_paths"]) / full  # A/mm² = MA/m²
        if alike:
            name, group = f"Coil {'ABC'[c.phase]}{'+' if s > 0 else '-'}", coil_group(c.phase, s)
            side_area = full
        else:
            name, group = f"Coil {'ABC'[c.phase]}{'+' if s > 0 else '-'} {n}", SIDE_GROUP + n
            coil_groups.append((group, c.phase, s, full))
        materials[name] = {"mu": 1.0, "Hc": 0.0, "J": j}
        sk.label(xm, ym, name, mesh_size=hh, group=group)
    sk.finalize()
    boundaries = {}
    left = sorted((s for s in sk.segments if abs(s.a[0]) < 1e-9 and abs(s.b[0]) < 1e-9),
                  key=lambda s: min(s.a[1], s.b[1]))
    right = {round(min(s.a[1], s.b[1]), 6): s for s in sk.segments
             if abs(s.a[0] - length) < 1e-9 and abs(s.b[0] - length) < 1e-9}
    fmt = 5 if m.antiperiodic else 4
    for n, s0 in enumerate(left):
        s1 = right.get(round(min(s0.a[1], s0.b[1]), 6))
        if s1 is None:
            raise ValueError(f"No periodic partner for the side segment at z = {min(s0.a[1], s0.b[1]):.3f} mm.")
        name = f"side{n + 1}"
        s0.boundary = s1.boundary = name
        boundaries[name] = {"format": fmt}
    if len(left) != len(right):
        raise ValueError("Periodic sides of the slice have a different number of segments.")
    return SliceModel(sk, materials, boundaries, depth, r, length, side_area or 0.0, gaps,
                      precision=float(p.get("precision", 1e-8)), min_angle=float(p.get("min_angle", 30.0)),
                      coil_groups=coil_groups, magnets=magnets)


MIN_INTERVAL_MM = 0.01  # narrower pieces of a slice (an edge crossing the sector side just beside the slice radius)


def _without_slivers(ivs: list, k: float) -> list:
    """The intervals of a layer with every piece narrower than :data:`MIN_INTERVAL_MM` given to its wider neighbour
    (FEMM cannot mesh a region of a few µm: "a region has no material assigned")."""
    out = list(ivs)
    while len(out) > 1:
        i = next((j for j, iv in enumerate(out) if (iv.a1 - iv.a0) * k < MIN_INTERVAL_MM), None)
        if i is None:
            break
        left = out[i - 1] if i > 0 else None
        right = out[i + 1] if i + 1 < len(out) else None
        if right is None or (left is not None and left.a1 - left.a0 >= right.a1 - right.a0):
            left.a1 = out[i].a1
        else:
            right.a0 = out[i].a0
        del out[i]
    return out


def _linear(spec: dict) -> dict:
    """A nonlinear iron spec as linear material with its initial permeability (FEMM lamination fill kept)."""
    if "bh" not in spec:
        return spec
    from torqueforge3d.fem.materials import NU0, initial_nu

    b, h = spec["bh"]
    return {"mu": NU0 / initial_nu(np.asarray(b), np.asarray(h)), "Hc": 0.0, "lam_fill": spec.get("lam_fill", 1.0)}


def write_slice(f, sm: SliceModel) -> None:
    """Draw a slice into an open FEMM session (new magnetics document)."""
    f.newdocument(0)
    f.mi_probdef(0, "millimeters", "planar", sm.precision, sm.depth_mm, sm.min_angle)
    for name, spec in sm.materials.items():
        if "library" in spec:
            f.mi_getmaterial(spec["library"])
            if name != spec["library"]:
                f.mi_modifymaterial(spec["library"], 0, name)
            if "lam_fill" in spec:
                f.mi_modifymaterial(name, 8, float(spec["lam_fill"]))
        elif "bh" in spec:
            f.mi_addmaterial(name, 1, 1, 0, 0, 0, 0, 0, float(spec.get("lam_fill", 1.0)), 0, 0, 0)
            b, h = spec["bh"]
            for bb, hh in zip(b, h, strict=True):
                f.mi_addbhpoint(name, float(bb), float(hh))
        else:
            f.mi_addmaterial(name, spec["mu"], spec["mu"], spec["Hc"], spec.get("J", 0.0), 0, 0, 0,
                             float(spec.get("lam_fill", 1.0)), 0, 0, 0)
    for name, b in sm.boundaries.items():
        f.mi_addboundprop(name, 0, 0, 0, 0, 0, 0, 0, 0, b["format"], 0, 0)
    sk = sm.sketch
    for x, y in sk.nodes:
        f.mi_addnode(x, y)
    for s in sk.segments:
        f.mi_addsegment(s.a[0], s.a[1], s.b[0], s.b[1])
    for s in sk.segments:
        if s.boundary:
            f.mi_selectsegment((s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2)
            f.mi_setsegmentprop(s.boundary, 0, 1, 0, s.group)
            f.mi_clearselected()
    for lb in sk.labels:
        f.mi_addblocklabel(lb.x, lb.y)
        f.mi_selectlabel(lb.x, lb.y)
        f.mi_setblockprop(lb.material, 0 if lb.mesh_size > 0 else 1, lb.mesh_size, "", lb.magdir, lb.group, 1)
        f.mi_clearselected()


@dataclass
class SliceResult:
    radius: float
    depth: float
    force_x: float  # [N] on the rotor parts of the modelled sector
    psi: np.ndarray  # (3,) flux linkage of the slice, full machine [Wb]
    gap_x: np.ndarray  # x of the gap samples [mm]
    gap_b: list  # per air gap: (B_x, B_y) arrays [T]
    n_elements: int
    seconds: float
    field: np.ndarray | None = None  # (3, nz, nu) float16: B_x, B_y [T], A [Wb/m] on the grid of :func:`field_grid`
    mesh: tuple | None = None  # the FEMM mesh: nodes (N, 2) float32 [mm] (x along the slice, y = z), triangles int32
    hpar: np.ndarray | None = None  # H along the magnetisation [A/m] at the probe points (NaN: not in a magnet)


def magnet_h(f, sm: SliceModel, points: np.ndarray) -> np.ndarray:
    """H along the magnetisation [A/m] at ``points`` (K, 2) [mm] of the solved slice (the element that contains the
    point; linear magnets: H_∥ = ±B_y/(μ0·μr) − H_c, the sign of the magnet piece there); NaN outside the magnets."""
    from torqueforge.femm.runner import fast_table, read_b_vectors

    from .fieldmath import locate

    nodes = fast_table(f, "mo_getallnodes()", 2)
    nodes = np.array(f.mo_getallnodes(), dtype=float) if nodes is None else nodes
    elems = fast_table(f, "mo_getallelements()", 7)
    elems = np.array(f.mo_getallelements(), dtype=float) if elems is None else elems
    b = np.asarray(read_b_vectors(f), dtype=float)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.full(len(pts), np.nan)
    if not len(pts) or len(b) != len(elems):
        return out
    tri = elems[:, :3].astype(np.int64) - 1
    k, _lam, _inside = locate(nodes[:, :2], tri, pts)
    mag = sm.materials["Magnet"]
    sign = np.zeros(len(pts))
    for x0, x1, z0, z1, s in sm.magnets:
        hit = (pts[:, 0] >= x0 - 1e-9) & (pts[:, 0] <= x1 + 1e-9) & (pts[:, 1] >= z0 - 1e-9) & (pts[:, 1] <= z1 + 1e-9)
        sign[hit] = s
    ok = (sign != 0) & (elems[k, 6].astype(int) == MAGNET_GROUP)
    mu0 = 4e-7 * math.pi
    out[ok] = sign[ok] * b[k[ok], 1] / (mu0 * float(mag["mu"])) - float(mag["Hc"])
    return out


def field_grid(m: AfmModel, nu: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Sample points of the stored field of a slice: ``u`` – the fraction of the sector length (0 … 1, cell
    centres), ``z`` [mm] – over the whole axial range of the model, about as fine as ``u`` at the mean radius."""
    nu = nu or FIELD_NU
    p = m.params
    r_mid = 0.5 * (float(p["R_i"]) + float(p["R_o"]))
    length = (360.0 if m.full else m.sector_deg) * math.pi / 180 * r_mid
    z0, z1 = m.z_range
    nz = int(min(max(round(nu * (z1 - z0) / length), 40), 400))
    u = (np.arange(nu) + 0.5) / nu
    z = z0 + (z1 - z0) * (np.arange(nz) + 0.5) / nz
    return u, z


def _read_field(f, sm: SliceModel, grid: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray | None, tuple | None]:
    """B and A of the solved slice on the grid ``(u, z)``, smooth like FEMM's own plots (:mod:`.fieldmath`): B
    averaged onto the nodes per material group (the jumps at iron / air interfaces stay sharp), A onto the nodes, both
    interpolated linearly inside the FEMM triangle that contains the grid point. Returns the field and the mesh
    (nodes, triangles) for the mesh display."""
    from torqueforge.femm.runner import fast_table, read_a_elements, read_b_vectors

    from .fieldmath import corner_average, locate

    nodes = fast_table(f, "mo_getallnodes()", 2)
    nodes = np.array(f.mo_getallnodes(), dtype=float) if nodes is None else nodes
    elems = fast_table(f, "mo_getallelements()", 7)
    elems = np.array(f.mo_getallelements(), dtype=float) if elems is None else elems
    b = np.asarray(read_b_vectors(f), dtype=np.float32)
    a = read_a_elements(f)
    tri = elems[:, :3].astype(np.int64) - 1
    mesh = (np.asarray(nodes, dtype=np.float32), tri.astype(np.int32))
    if len(b) != len(elems):
        return None, mesh
    area = elems[:, 5]
    u, z = grid
    xx, zz = np.meshgrid(u * sm.length, z)
    k, lam, _inside = locate(nodes, tri, np.column_stack([xx.ravel(), zz.ravel()]))
    bc = corner_average(tri, elems[:, 6].astype(np.int64), b, area)  # (M, 3, 2)
    out = np.empty((3, len(z), len(u)), dtype=np.float32)
    for j in range(2):
        out[j] = np.einsum("ni,ni->n", bc[k, :, j], lam).reshape(xx.shape)
    if a is not None and len(a) == len(elems):
        ac = corner_average(tri, None, a, area)[:, :, 0]
        out[2] = np.einsum("ni,ni->n", ac[k], lam).reshape(xx.shape)
    else:
        out[2] = np.nan
    return out.astype(np.float16), mesh


def _solve_slice(f, sm: SliceModel, m: AfmModel, fem: str, gap_points: int = 0, grid=None,
                 probe: np.ndarray | None = None) -> SliceResult:
    t0 = time.time()
    write_slice(f, sm)
    f.mi_saveas(fem)
    f.mi_analyze(1)
    f.mi_loadsolution()
    f.mo_groupselectblock(ROTOR_IRON_GROUP)
    f.mo_groupselectblock(MAGNET_GROUP)
    fx = float(np.real(f.mo_blockintegral(18)))
    f.mo_clearblock()
    p = m.params
    psi = np.zeros(3)
    for group, ph, s, area in sm.coil_groups:  # ψ = N/a · Σ ± (mean A of the whole side)
        f.mo_groupselectblock(group)
        psi[ph] += s * float(np.real(f.mo_blockintegral(1))) / (area * 1e-6)
        f.mo_clearblock()
    if sm.side_area_mm2 > 0 and not sm.coil_groups:
        for ph in range(3):
            for s in (1, -1):
                name = f"Coil {'ABC'[ph]}{'+' if s > 0 else '-'}"
                if name not in sm.materials:
                    continue
                f.mo_groupselectblock(coil_group(ph, s))
                psi[ph] += s * float(np.real(f.mo_blockintegral(1))) / (sm.side_area_mm2 * 1e-6)
                f.mo_clearblock()
    psi *= m.repeats * int(p["turns"]) / int(p["parallel_paths"])
    xs = np.linspace(0.0, sm.length, gap_points) if gap_points else np.zeros(0)
    gap_b = []
    for y, _side in sm.gaps:
        if gap_points:
            vals = np.array([np.real(f.mo_getb(float(x), y)) for x in xs])
            gap_b.append((vals[:, 0], vals[:, 1]))
    try:
        n_el = int(f.mo_numelements())
    except Exception:  # noqa: BLE001
        n_el = 0
    fld, mesh = None, None
    if grid is not None:
        try:
            fld, mesh = _read_field(f, sm, grid)
        except Exception:  # noqa: BLE001 – the field picture is optional
            fld, mesh = None, None
    hpar = magnet_h(f, sm, probe) if probe is not None else None
    return SliceResult(sm.radius, sm.depth_mm, fx * m.repeats, psi, xs, gap_b, n_el, time.time() - t0, fld, mesh,
                       hpar)


@dataclass
class SlicesResult:
    """2.5D result at one rotor position."""

    rotor_angle: float
    torque: float  # [Nm]
    psi: np.ndarray  # (3,) [Wb]
    currents: tuple
    slices: list[SliceResult] = field(default_factory=list)
    psi_dq: tuple = (0.0, 0.0)

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.slices)


class FemmPool:
    """FEMM sessions in worker threads; jobs are (key, callable(session, fem_path))."""

    def __init__(self, instances: int = 1, headless: bool = True, workdir: str | None = None, solver: str = DEFAULT_SOLVER):
        from torqueforge.femm.runner import default_workdir

        self.n = max(1, int(instances))
        self.headless = headless
        self.solver = solver  # "femm" or "own" (torqueforge.femm.runner.open_session)
        self.workdir = workdir or default_workdir()
        self._sessions: list = []

    def run(self, jobs: list, progress: Callable[[str], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> dict:
        from torqueforge.femm.runner import open_session

        q: queue.Queue = queue.Queue()
        for j in jobs:
            q.put(j)
        results, errors = {}, []
        lock = threading.Lock()
        total = len(jobs)
        interrupted = threading.Event()  # Ctrl-C in the calling thread: no further jobs

        def worker(k: int) -> None:
            f = None
            fem = os.path.join(self.workdir, f"afm_{os.getpid()}_{id(self)}_{k}.fem").replace("\\", "/")
            try:
                while not errors:
                    if interrupted.is_set() or (should_stop and should_stop()):
                        return
                    try:
                        key, fn = q.get_nowait()
                    except queue.Empty:
                        return
                    if f is None:
                        f = open_session(self.headless, self.solver)
                    res = fn(f, fem)
                    with lock:
                        results[key] = res
                        if progress:
                            progress(StepText(f"FEMM: {len(results)}/{total} slices solved", len(results), total))
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors.append(e)
            finally:
                if f is not None:
                    with contextlib.suppress(Exception):
                        f.close()
                for ext in (".fem", ".ans"):
                    try:
                        os.remove(os.path.splitext(fem)[0] + ext)
                    except OSError:
                        pass
                ended[k].set()

        # (events, not Thread.join: a join that Ctrl-C interrupts takes its thread for ended – Python 3.12)
        ended = [threading.Event() for _ in range(min(self.n, total))]
        for k in range(len(ended)):
            threading.Thread(target=worker, args=(k,), daemon=True).start()
        try:
            for e in ended:
                while not e.wait(0.2):  # (a wait without timeout would hold Ctrl-C back until every job is done)
                    pass
        except KeyboardInterrupt:  # the solutions running now end (seconds), then the sessions close, the files go
            interrupted.set()
            for e in ended:
                e.wait()
            raise
        if errors:
            raise errors[0]
        return results


def solve_slices(p: dict, rotor_angles=None, *, n_slices: int | None = None, quality: str | None = None,
                 current: float | None = None, gamma: float | None = None, instances: int | None = None,
                 gap_points: int = 0, progress=None, should_stop=None, field: bool = False,
                 probes: tuple | None = None) -> list[SlicesResult]:
    """2.5D FEMM solution at every rotor position (default: the position of ``p``). Currents follow the rotor
    (current vector at γ from the q-axis); ``current`` overrides Î (0: no load). ``field``: every slice also keeps
    B and A on the grid of :func:`field_grid` (field pictures). ``probes``: (rotor angle a0 [deg mech.], per slice the
    points (K, 2) of the magnets at a0) – every slice keeps H along the magnetisation at these points carried with the
    rotor (x + r·(a − a0), continued over the periodic sides; ``SliceResult.hpar``)."""
    n = int(n_slices or p.get("n_slices", 5))
    quality = quality or p.get("slice_mesh", "normal")
    angles = [float(p.get("rotor_angle", 0.0))] if rotor_angles is None else [float(a) for a in rotor_angles]
    radii, dr = slice_radii(p, n)
    models = {}
    jobs = []
    for ia, ang in enumerate(angles):
        m = build_afm(p, rotor_angle=ang)
        cur = operating_currents(m, current, gamma)
        m.currents = cur
        models[ia] = m
        for ir, r in enumerate(radii):
            sm = build_slice(m, float(r), dr, quality, cur)
            grid = field_grid(m) if field else None
            pr = None
            if probes is not None:  # the magnet points carried with the rotor, wrapped into the slice
                a0, pts = probes
                pr = np.array(pts[ir], dtype=float, copy=True).reshape(-1, 2)
                pr[:, 0] = np.mod(pr[:, 0] + math.radians(ang - float(a0)) * float(r), sm.length)
            jobs.append(((ia, ir), lambda f, fem, sm=sm, m=m, g=grid, pr=pr: _solve_slice(f, sm, m, fem, gap_points,
                                                                                          g, pr)))
    from torqueforge.femm.runner import femm_instances

    pool = FemmPool(femm_instances(int(instances or p.get("instances", 4)), len(jobs)),
                    headless=bool(p.get("headless", True)), solver=p.get("field_solver") or DEFAULT_SOLVER)
    res = pool.run(jobs, progress, should_stop)
    out = []
    for ia, ang in enumerate(angles):
        sl = [res[(ia, ir)] for ir in range(len(radii)) if (ia, ir) in res]
        if len(sl) < len(radii):
            break  # stopped
        m = models[ia]
        torque = sum(s.force_x * s.radius * 1e-3 for s in sl)
        psi = np.sum([s.psi for s in sl], axis=0)
        out.append(SlicesResult(ang, torque, psi, m.currents, sl, m.dq(psi)))
    return out
