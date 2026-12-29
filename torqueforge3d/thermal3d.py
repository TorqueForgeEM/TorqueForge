"""Temperature field of a radial-flux machine in 3D, from the thermal model (``torqueforge.thermal``).

The thermal model solves the cross-section by FE in axial slices (Thermal › Cross-section: hybrid): per slice the
nodal temperatures of the FE mesh of one sector (:attr:`OperatingTemps.slice_temps`), from the heat of the regions
and the port temperatures of that slice. :class:`ThermalField3d` evaluates them at any point of the 3D model:

* **in the cross-section** – the point is turned into the FE sector (the thermal field repeats from sector to
  sector; a skewed rotor segment is turned back by its skew angle first) and the FE field of a slice is interpolated
  linearly in the triangle that holds it (exact for the linear elements);
* **along the axis** – the slice fields hold at the slice centres and change linearly between them; from the first
  (last) slice centre to the stack end every region changes by the difference between its end node (``r.DE`` /
  ``r.NDE`` of the network's axial chain, the temperature of the region at the end face) and its slice mean;
* **shaft** (not meshed in the FE section): the shaft nodes of the network per slice, uniform over its section.

Points outside the FE mesh (beyond a small tolerance for the different arc discretisations) and outside the shaft
are NaN (drawn grey).

The parts beyond the active length (:mod:`torqueforge3d.frame3d`) take their temperatures from the nodes of the
network (:func:`extra_values`, :func:`face_values`):

* **end windings** – the parabola of the network's end-winding T-element along the conductor (from the slot exits
  to the apex, mean = the end-winding node), starting from the FE field at the slot exits (no step at the stack end);
* **housing / hub, shaft, coolant** – linear along the axis between their nodes (the slices over the stack, the
  overhang and shaft-end nodes beyond it; the coolant from the inlet through the jacket slices);
* **end caps** – linear over the radius between the nodes of their rings (Geometry › Thermal);
* **bearings** – their node (uniform).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TOL_MM = 1.0  # a point outside the FE mesh but this close to a node takes its temperature (arc discretisation) –
# or closer than 0.6 times the longest boundary edge of the mesh, if that is more


def _sector_start(nodes: np.ndarray, sector_deg: float) -> float:
    """Start angle [deg] of the sector the nodes lie in: just after the largest angular gap between them."""
    keep = np.hypot(nodes[:, 0], nodes[:, 1]) > 1e-9
    ang = np.sort(np.degrees(np.arctan2(nodes[keep, 1], nodes[keep, 0])) % 360.0)
    if not len(ang) or sector_deg >= 359.999:
        return 0.0
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    return float(ang[(int(np.argmax(gaps)) + 1) % len(ang)])


@dataclass
class ThermalField3d:
    """The temperature field of a thermal operating point in the coordinates of the 3D model [mm, °C] (stator
    centred at z = 0, slice 0 at the DE end z = −L/2)."""

    nodes: np.ndarray  # (N, 2) FE nodes of the sector [mm]
    tri: np.ndarray  # (E, 3)
    elem_role: np.ndarray  # (E,) role name index into roles
    roles: list
    slices: np.ndarray  # (S, N) nodal temperatures per slice [°C]
    end_delta: np.ndarray  # (2, len(roles)) end node − slice mean of every role at DE / NDE [K]
    shaft: np.ndarray | None  # (S,) shaft temperature per slice, or None
    r_shaft: float  # [mm] shaft radius (inner rotor; 0: none)
    length: float  # stack length [mm]
    sector_deg: float
    a0: float  # sector start angle [deg]
    label: str = ""

    def __post_init__(self):
        from matplotlib.tri import Triangulation
        from scipy.spatial import cKDTree

        # interface nodes are doubled in the FE (contact resistances): one point per position for the point search
        key = np.round(self.nodes / 1e-6).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        self._xy = self.nodes[first]
        self._finder = None
        try:
            self._finder = Triangulation(self._xy[:, 0], self._xy[:, 1], inv.reshape(-1)[self.tri]).get_trifinder()
        except Exception:  # noqa: BLE001 – an invalid triangulation: the nearest node everywhere
            self._finder = None
        self._tree = cKDTree(self.nodes)
        # the boundary edges of the mesh (once in a triangle of the merged points): their longest gives the tolerance
        t = inv.reshape(-1)[self.tri]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        uniq, cnt = np.unique(e, axis=0, return_counts=True)
        b = uniq[cnt == 1]
        longest = float(np.linalg.norm(self._xy[b[:, 0]] - self._xy[b[:, 1]], axis=1).max()) if len(b) else 0.0
        self.tol = max(TOL_MM, 0.6 * longest)
        self._node_elem = np.full(len(self.nodes), -1)
        self._node_elem[self.tri.ravel()] = np.repeat(np.arange(len(self.tri)), 3)

    # ------------------------------------------------------------------------------------------------ evaluation
    def _locate(self, xy: np.ndarray):
        """Element and barycentric weights (m, 3) of every point; element −1: outside (beyond the tolerance)."""
        m = len(xy)
        elem = np.full(m, -1)
        w = np.zeros((m, 3))
        if self._finder is not None:
            elem = np.asarray(self._finder(xy[:, 0], xy[:, 1]), int)
        inside = elem >= 0
        if inside.any():
            p = self.nodes[self.tri[elem[inside]]]  # (k, 3, 2)
            a, b, c = p[:, 0], p[:, 1], p[:, 2]
            q = xy[inside]
            det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
            det = np.where(np.abs(det) < 1e-30, 1e-30, det)
            l1 = ((q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1])) / det
            l2 = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (q[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
            w[inside] = np.column_stack([1 - l1 - l2, l1, l2])
        out = ~inside
        nearest = np.full(m, -1)
        if out.any():
            d, k = self._tree.query(xy[out])
            near = d <= self.tol
            idx = np.flatnonzero(out)[near]
            nearest[idx] = k[near]
            elem[idx] = self._node_elem[k[near]]
        return elem, w, nearest

    def values(self, pts: np.ndarray, turn: np.ndarray | None = None) -> np.ndarray:
        """Temperature [°C] at the points ``pts`` (m, 3) [mm]; ``turn`` (m,) [deg]: the skew angle of the body each
        point lies in (turned back before the point is mapped into the sector). NaN: outside the thermal model."""
        pts = np.asarray(pts, float)
        xy = pts[:, :2]
        if turn is not None and np.any(turn):
            t = -np.radians(np.asarray(turn, float))
            c, s = np.cos(t), np.sin(t)
            xy = np.column_stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]])
        r = np.hypot(xy[:, 0], xy[:, 1])
        if self.sector_deg < 359.999:
            th = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
            th = np.radians(self.a0 + np.mod(th - self.a0, self.sector_deg))
            xy = np.column_stack([r * np.cos(th), r * np.sin(th)])
        elem, w, nearest = self._locate(xy)
        n_s = len(self.slices)
        # section field of every slice at the points (S, m)
        f = np.full((n_s, len(pts)), np.nan)
        ok = (elem >= 0) & (nearest < 0)
        if ok.any():
            f[:, ok] = np.einsum("smk,mk->sm", self.slices[:, self.tri[elem[ok]]], w[ok])
        nn = nearest >= 0
        if nn.any():
            f[:, nn] = self.slices[:, nearest[nn]]
        # axial: linear between the slice centres, to the end values beyond them
        z = pts[:, 2]
        ls = self.length / n_s
        u = np.clip((z + self.length / 2) / ls - 0.5, 0.0, n_s - 1.0)  # position in slice centres
        i0 = np.minimum(np.floor(u).astype(int), n_s - 1)
        i1 = np.minimum(i0 + 1, n_s - 1)
        lam = u - i0
        cols = np.arange(len(pts))
        val = (1 - lam) * f[i0, cols] + lam * f[i1, cols]
        has = elem >= 0
        role = np.where(has, self.elem_role[np.maximum(elem, 0)], 0)
        de = np.clip((-self.length / 2 + ls / 2 - z) / (ls / 2), 0.0, 1.0)  # 0 at the first centre, 1 at the end
        nde = np.clip((z - self.length / 2 + ls / 2) / (ls / 2), 0.0, 1.0)
        val = val + np.where(has, de * self.end_delta[0, role] + nde * self.end_delta[1, role], 0.0)
        # shaft
        if self.shaft is not None and self.r_shaft > 0:
            sh = r < self.r_shaft  # inside the shaft (its surface points lie 0.05 mm inside)
            if sh.any():
                val[sh] = (1 - lam[sh]) * self.shaft[i0[sh]] + lam[sh] * self.shaft[i1[sh]]
        return val


def thermal_field_of(th, length_mm: float) -> tuple[ThermalField3d | None, str]:
    """The 3D temperature field of the thermal operating point of ``th`` (a ``ThermalResult``) for a stack of
    ``length_mm``, or (None, why not)."""
    from torqueforge.thermal.plots import section_field_missing

    why = section_field_missing(th)
    op, sec = getattr(th, "point", None), getattr(th, "section", None)
    if not why and getattr(op, "slice_temps", None) is None:
        why = "The thermal result holds no slice fields: Run Analysis again."
    if why:
        return None, why
    roles = list(sec.roles)
    temps = op.temps
    n_s = len(op.slice_temps)
    end_delta = np.zeros((2, len(roles)))
    for k, role in enumerate(roles):
        node = "winding" if role == "slot_fill" else role  # (the impregnation between meshed conductors: as theirs)
        for j, (side, s) in enumerate((("DE", 0), ("NDE", n_s - 1))):
            a, b = f"{node}.{side}", f"{node}.{s}"
            if a in temps and b in temps:
                end_delta[j, k] = temps[a] - temps[b]
    shaft = None
    if all(f"shaft.{s}" in temps for s in range(n_s)):
        shaft = np.array([temps[f"shaft.{s}"] for s in range(n_s)])
    r_shaft = float(sec.port_radii.get("rotor_back", 0.0)) if sec.rotor_inside else 0.0
    nodes = np.asarray(sec.nodes, float)
    speed = getattr(op, "speed_rpm", float("nan"))
    torque = getattr(op, "torque", float("nan"))
    label = f"thermal operating point {speed:.0f} rpm" + (f", {torque:.1f} Nm" if math.isfinite(torque) else "")
    return ThermalField3d(nodes=nodes, tri=np.asarray(sec.tri, int), elem_role=np.asarray(sec.elem_region, int),
                          roles=roles, slices=np.asarray(op.slice_temps, float), end_delta=end_delta, shaft=shaft,
                          r_shaft=r_shaft, length=float(length_mm), sector_deg=float(sec.sector_deg),
                          a0=_sector_start(nodes, float(sec.sector_deg)), label=label), ""


def surface_temperatures(field: ThermalField3d, mesh) -> np.ndarray:
    """Temperatures at :func:`torqueforge3d.surface.field_points` of ``mesh`` (3 per triangle of its first sector
    copy)."""
    from .surface import field_points

    pts = field_points(mesh)
    turn = np.repeat(mesh.turn[:mesh.per_copy], 3) if len(mesh.turn) else None
    return field.values(pts, turn)


# ------------------------------------------------------------------------------------------------ parts beyond
def _spec_values(spec: dict, pts: np.ndarray, temps: dict) -> np.ndarray:
    """Temperatures [°C] of a frame part at the points (m, 3) from the nodes of the network (NaN: node missing)."""
    if spec["kind"] == "node":
        return np.full(len(pts), float(temps.get(spec["node"], np.nan)))
    if spec["kind"] == "axial":  # linear between the nodes at their axial positions, constant beyond
        prof = [(z, float(temps[n])) for z, n in spec["profile"] if n in temps]
        if not prof:
            return np.full(len(pts), np.nan)
        z, t = (np.array(v, float) for v in zip(*sorted(prof), strict=True))
        return np.interp(pts[:, 2], z, t)
    if spec["kind"] == "radial":  # linear between the ring nodes at their radii, constant beyond (end caps)
        prof = [(r, float(temps[n])) for r, n in spec["profile"] if n in temps]
        if not prof:
            return np.full(len(pts), np.nan)
        r, t = (np.array(v, float) for v in zip(*sorted(prof), strict=True))
        return np.interp(np.hypot(pts[:, 0], pts[:, 1]), r, t)
    return np.full(len(pts), np.nan)


def _end_turn_values(spec: dict, s: np.ndarray, xa: np.ndarray, xb: np.ndarray, field: ThermalField3d,
                     temps: dict) -> np.ndarray:
    """End winding: the T-element of the network – uniform heat along the conductor, conduction to both slot exits –
    gives a parabola over the conductor length s (0 … 1): T = T_exit + 6·(T_mean − T_exit)·s·(1 − s) (mean T_mean,
    apex 1.5 × the mean excess). Its exit value follows the FE field at the two ends of each conductor (the face of
    the stack), so that the end winding continues the slot without a step: T = (1 − s)·F(a) + s·F(b) + 6·ΔT·s·(1 − s)."""
    side, wnd = spec["side"], spec["winding"]
    mean = temps.get(f"{'end_winding' if wnd == 'winding' else 'field_end'}.{side}")
    exit_ = temps.get(f"{wnd}.{side}")
    if mean is None or exit_ is None:
        return np.full(len(s), np.nan)
    z = np.full((len(s), 1), spec["z"])
    fa = field.values(np.hstack([xa, z]))
    fb = field.values(np.hstack([xb, z]))
    fa = np.where(np.isfinite(fa), fa, exit_)
    fb = np.where(np.isfinite(fb), fb, exit_)
    return (1 - s) * fa + s * fb + 6.0 * (float(mean) - float(exit_)) * s * (1 - s)


def extra_values(field: ThermalField3d, temps: dict, mesh) -> np.ndarray:
    """(n_extra, 3) temperatures at the corners of the triangles of the parts beyond the cross-section
    (:attr:`SurfaceMesh.extras`, in the order of the mesh)."""
    out = []
    for e in mesh.extras:
        n = len(e.tri)
        if e.temp["kind"] == "end_turn":
            c = e.corner
            v = _end_turn_values(e.temp, c["s"].reshape(-1), c["xa"].reshape(-1, 2), c["xb"].reshape(-1, 2), field,
                                 temps)
        else:
            v = _spec_values(e.temp, e.tri.reshape(-1, 3), temps)
        out.append(np.asarray(v, float).reshape(n, 3))
    return np.concatenate(out) if out else np.zeros((0, 3))


def face_values(field: ThermalField3d, temps: dict, mesh, turn_of=None):
    """The temperature on the cut faces: callable(solid index, points (m, 3)) -> values – a body of the cross-section
    from the FE field (a skewed rotor segment turned back), a round frame part from its nodes, an end winding, the
    spiral channel or a bearing ball from the values at the corners of its closed surface (the nearest four,
    inverse-distance weighted)."""
    from scipy.spatial import cKDTree

    trees: dict[int, tuple] = {}

    def values(si: int, pts: np.ndarray) -> np.ndarray:
        s = mesh.solids[si]
        pts = np.asarray(pts, float)
        if s.source < 0:
            return field.values(pts, np.full(len(pts), s.skew) if s.skew else None)
        e = mesh.extras[s.source]
        if s.polygon is not None or e.temp["kind"] != "end_turn":
            return _spec_values(e.temp, pts, temps)
        if si not in trees:
            c = e.closed_corner
            corners = e.closed.reshape(-1, 3)
            v = _end_turn_values(e.temp, c["s"].reshape(-1), c["xa"].reshape(-1, 2), c["xb"].reshape(-1, 2), field,
                                 temps)
            trees[si] = (cKDTree(corners), v)
        tree, v = trees[si]
        k = min(4, len(v))
        d, idx = tree.query(pts, k=k)
        d, idx = d.reshape(len(pts), k), idx.reshape(len(pts), k)
        w = 1.0 / np.maximum(d, 1e-6)
        return (w * v[idx]).sum(axis=1) / w.sum(axis=1)

    return values
