"""Triangle surface of a TFM for the interactive 3D view (the :class:`torqueforge3d.surface.SurfaceMesh` of the radial-
and axial-flux models, so :class:`torqueforge3d.gui.View3D` shows it with opacity per category and the exploded view).

Every face of a layer is a polygon on the cylinder surface (u = r_g θ, z), extruded along the radius from r0 to r1,
its corners on the radial profiles at both ends (:meth:`.geometry.TfmModel.physical`: chamfers, tapers, cut-outs,
parallel-sided cores – straight flanks). Extent: one pole pair (the model), one phase
(the ring of p pole pairs) or the three-phase machine (three rings along the axis, 120° el. apart, ``phase_gap``
between them).

Exploded view (three stages, no part passes through another – :func:`_explosion`); the hoop coil stays:

1. the phase rings move apart along the axis, the rotor of every ring slides out of its stator along +z (into the
   space between its ring and the next);
2. the magnets lift off the back iron (one pole pair: radially – towards the air gap, flux-concentrating rotors
   outwards past their pole pieces), the I-cores move towards the air gap (out of the coil's way), the two halves of
   a claw-pole or toothed-disc stator slide apart along the axis;
3. the U-, E- and Z-cores move radially away from the air gap, off the coil.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.colors import to_rgba
from shapely.geometry import MultiPoint

from torqueforge3d.surface import MAX_UNITS, Body, SurfaceMesh, Unit, _body_geometry, _shade

from .geometry import AIR, COIL, GAP, MAGNET, RIRON, SIRON, TfmModel

COLORS = {SIRON: "#9aa5b1", RIRON: "#6b7785", COIL: "#c87533", "N": "#d64541", "S": "#2e9e5b"}
CATEGORY = {SIRON: "stator", RIRON: "rotor", MAGNET: "magnets", COIL: "coils"}
EXTENTS = (("pole_pair", "One pole pair (the model)"), ("phase", "One phase (ring)"),
           ("machine", "Three phases (machine)"))
ROTOR_KEYS = ("rotor_iron", "pole_pieces", "magnets", "magnets_pz", "magnets_mz", "magnets_mid")
AWAY_KEYS = ("u_cores", "e_cores", "z_cores")  # stage 3: radially away from the air gap


def _explosion(m: TfmModel, pieces: list[dict], n_pp: int, phases: int) -> tuple[float, float]:
    """Set the moves of the pieces (``rotor``: slides out with the rotor; ``s2`` / ``s3``: (kind, amount, u of the
    direction), kind "r" radial [mm, + outwards] or "z" axial) and return (rotor slide, extra distance between the
    phase rings) [mm]."""
    p = m.params
    away = -1.0 if m.stator_inner else 1.0  # radially from the air gap into the stator
    gap = m.layers[m.gap_layer()]
    r_gs = gap.r0 if m.stator_inner else gap.r1  # the stator surface
    stator = [pc for pc in pieces if pc["key"] not in ROTOR_KEYS]
    rotor = [pc for pc in pieces if pc["key"] in ROTOR_KEYS]
    half = lambda pcs: max((max(abs(pc["poly"].bounds[1]), abs(pc["poly"].bounds[3])) for pc in pcs), default=0.0)
    hs, hr = half(stator), half(rotor)
    c_z = 0.25 * max(hs, hr)
    depth = max((abs(pc[k] - r_gs) for pc in stator for k in ("r0", "r1")), default=1.0)
    c_r = max(0.5, 0.15 * depth)
    coil_far = max((abs(pc[k] - r_gs) for pc in stator if pc["key"] == "coil" for k in ("r0", "r1")), default=0.0)
    tau = m.tau

    def u_dir(pc) -> float:  # the u of the core (or magnet) that the piece belongs to: its radial direction
        if pc["key"] == "z_cores":
            zc = [q for q in stator if q["key"] == "z_cores"]
            return sum(q["poly"].centroid.x * q["poly"].area for q in zc) / sum(q["poly"].area for q in zc)
        if pc["key"] in AWAY_KEYS or pc["key"] == "i_cores":
            u = pc["uc"] if pc["uc"] is not None else pc["poly"].centroid.x
            return 0.5 * tau * round(u / (0.5 * tau))  # (an I-core split at the sides: both halves at u = ±τ)
        return pc["poly"].centroid.x

    d_h = hs + c_z if any(pc["key"] in ("half_pz", "half_mz") for pc in stator) else 0.0
    i_cores = [pc for pc in stator if pc["key"] == "i_cores"]
    d_i = (max(pc["r1"] for pc in i_cores) - min(pc["r0"] for pc in i_cores) + c_r) if i_cores else 0.0
    cores = [pc for pc in stator if pc["key"] in AWAY_KEYS]
    radial_units = n_pp * phases * len({round(u_dir(pc) % (2 * tau), 6) % round(2 * tau, 6) for pc in cores + i_cores})
    move_cores = radial_units <= MAX_UNITS - 20  # (else the cores stay: one item per moving core)
    for pc in pieces:
        pc.update(rotor=pc["key"] in ROTOR_KEYS, s2=None, s3=None)
        if pc["key"] in ("half_pz", "half_mz"):
            pc["s2"] = ("z", d_h if pc["key"] == "half_pz" else -d_h, 0.0)
        elif pc["key"] == "i_cores" and move_cores:
            pc["s2"] = ("r", -away * d_i, u_dir(pc))
        elif pc["key"] in AWAY_KEYS and move_cores:
            pc["s3"] = ("r", away * (coil_far + c_r), u_dir(pc))
        elif pc["kind"] == MAGNET and n_pp == 1:  # (a ring: the magnets stay with the rotor – one item)
            out = 1.0 if p.get("rotor_type", "sm") == "fc" else away  # FC: outwards, past the pole pieces
            pc["s2"] = ("r", out * (pc["r1"] - pc["r0"] + c_r), u_dir(pc))
    for stage in ("s2", "s3"):  # moving towards the axis the pieces close in on each other: shorten the move
        _limit_converging(m, [pc for pc in pieces if pc[stage] and pc[stage][0] == "r" and pc[stage][1] < 0], stage)
    slide = hs + d_h + c_z + hr  # the rotor out of its stator (and its +z half)
    pitch = 2 * (hs + d_h + hr + c_z)  # the rings: room for the rotor between a ring and the next
    zlen = float(p["L_ph"]) + float(p.get("phase_gap", 0.0))
    return slide, max(0.0, pitch - zlen) if phases > 1 else 0.0


def _apart(items: list[tuple], d: float, turn: float) -> bool:
    """Whether the outlines ``items`` (hull, direction, z0, z1), each moved by ``d`` along its direction, keep apart
    from each other and from the copies of the group turned by ±``turn`` [rad]."""
    from shapely import affinity

    moved = [(affinity.translate(h, *(d * e)), z0, z1) for h, e, z0, z1 in items]
    others = moved + [(affinity.rotate(h, s * turn, origin=(0, 0), use_radians=True), z0, z1)
                      for s in (-1, 1) for h, z0, z1 in moved]
    for i, (a, za0, za1) in enumerate(moved):
        for j, (b, zb0, zb1) in enumerate(others):
            if j == i or min(za1, zb1) - max(za0, zb0) <= 1e-9:
                continue
            if j < len(moved) and abs(items[i][1] @ items[j][1] - 1) < 1e-12:
                continue  # (pieces of one core moving alike: apart already)
            if a.intersection(b).area > 1e-6 * min(a.area, b.area):
                return False
    return True


def _limit_converging(m: TfmModel, movers: list[dict], stage: str) -> None:
    """Shorten the inward moves (radially, towards the axis) so that the pieces of a group – and their copies one
    pole pair on either side – keep apart: the moved outlines in the x–y plane must not overlap where their z ranges
    do."""
    groups: dict[tuple, list[dict]] = {}
    for pc in movers:
        groups.setdefault((pc["key"], pc[stage][1]), []).append(pc)
    turn = 2 * math.pi / m.pole_pairs
    for (_key, amount), pcs in groups.items():
        items = []
        for pc in pcs:
            th = pc[stage][2] / m.r_g
            hull = MultiPoint(pc["xy"]).convex_hull
            z0, z1 = pc["poly"].bounds[1], pc["poly"].bounds[3]
            items.append((hull, np.array([math.cos(th), math.sin(th)]), z0, z1))

        lo, hi = 0.0, abs(amount)
        if not _apart(items, hi, turn):
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _apart(items, mid, turn) else (lo, mid)
            for pc in pcs:
                kind, _amt, u = pc[stage]
                pc[stage] = (kind, -0.9 * lo, u)


def tfm_surface_mesh(m: TfmModel, extent: str = "pole_pair", *, outlines: bool = True, hidden=()) -> SurfaceMesh:
    """Triangles of the solid bodies of ``m`` (a whole model, not a half one); ``extent`` one of :data:`EXTENTS`;
    ``hidden``: keys of the components left out (:mod:`.components`; every phase ring)."""
    from .components import component_of

    p = m.params
    n_pp = 1 if extent == "pole_pair" else m.pole_pairs
    phases = 3 if extent == "machine" else 1
    zlen = float(p["L_ph"]) + float(p.get("phase_gap", 0.0))
    # arcs: the u-edges split so that a pole pair has 24 segments (a ring: 8 – it has p pole pairs)
    n_seg = 24 if n_pp == 1 else 8
    max_edge = 2 * m.tau / n_seg

    all_pieces, pieces = [], []
    for li, la in enumerate(m.layers):
        if la.kind in (AIR, GAP):
            continue
        for f in la.faces:
            if f.kind in (AIR, GAP):
                continue
            if f.kind == MAGNET:
                col = COLORS["N"] if f.mag > 0 else COLORS["S"]
            else:
                col = COLORS.get(f.kind, "#95a5a6")
            pc = {"poly": f.poly, "r0": la.r0, "r1": la.r1, "li": li, "col": col, "kind": f.kind,
                  "cat": CATEGORY.get(f.kind, "stator"), "key": component_of(m, f), "uc": f.uc}
            all_pieces.append(pc)  # (the explosion makes room for every component, hidden or not)
            if not (hidden and pc["key"] in hidden):
                pieces.append(pc)

    # the bodies of the pole pair at θ = 0, z = 0 (the copies: turned and shifted)
    for pc in pieces:
        poly, r0, r1, li = pc["poly"], pc["r0"], pc["r1"], pc["li"]
        caps, segs = _body_geometry(poly, max_edge)

        def xyz(uz, r, li=li):
            uu, zz = m.physical(uz[..., 0].ravel(), uz[..., 1].ravel(), r, {li})
            th = uu.reshape(uz.shape[:-1]) / m.r_g
            return np.stack([r * np.cos(th), r * np.sin(th), zz.reshape(uz.shape[:-1])], axis=-1)

        t, inw = [], []
        for r, sgn in ((r0, 1.0), (r1, -1.0)):
            cc = xyz(caps, r)
            t.append(cc)
            cen = cc.mean(axis=1)
            e_r = np.column_stack([cen[:, 0], cen[:, 1], np.zeros(len(cen))])
            inw.append(sgn * e_r / np.maximum(np.linalg.norm(e_r, axis=1, keepdims=True), 1e-12))
        a0, b0, a1, b1 = xyz(segs[:, 0], r0), xyz(segs[:, 1], r0), xyz(segs[:, 0], r1), xyz(segs[:, 1], r1)
        mid = 0.25 * (a0 + b0 + a1 + b1)
        ctr = xyz(np.asarray(poly.representative_point().coords), 0.5 * (r0 + r1))[0]
        n_in = ctr - mid
        n_in /= np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-12)
        t += [np.stack([a0, b0, b1], axis=1), np.stack([a0, b1, a1], axis=1)]
        inw += [n_in, n_in]
        pc["tri"], pc["inw"] = np.concatenate(t), np.concatenate(inw)
        pc["lines"] = np.concatenate([np.stack([a, b], axis=1).reshape(-1, 3) for a, b in ((a0, b0), (a1, b1))])
        pc["xy"] = pc["tri"].reshape(-1, 3)[:, :2]

    by_id = {id(pc["poly"]): pc for pc in pieces}
    for pc in all_pieces:  # (hidden pieces: their outline in the x–y plane from the reference frame)
        if id(pc["poly"]) not in by_id:
            u, _z = np.asarray(pc["poly"].exterior.coords).T
            th = u / m.r_g
            pc["xy"] = np.concatenate([np.column_stack([r * np.cos(th), r * np.sin(th)]) for r in (pc["r0"], pc["r1"])])
    slide, ring_gap = _explosion(m, all_pieces, n_pp, phases)

    def vec(move, dth):
        if move is None:
            return (0.0, 0.0, 0.0)
        kind, amount, u = move
        if kind == "z":
            return (0.0, 0.0, round(amount, 6))
        th = u / m.r_g + dth
        return (round(amount * math.cos(th), 6), round(amount * math.sin(th), 6), 0.0)

    index: dict[Unit, int] = {}
    tris, cols, lines, tri_unit, line_unit, inwards, bodies = [], [], [], [], [], [], []
    copies = [(k, ph) for ph in range(phases) for k in range(n_pp)]
    for k, ph in copies:
        dth = 2 * math.pi * k / m.pole_pairs + ph * (2 * math.pi / 3) / m.pole_pairs  # phase: 120° el. further
        ring = ph - (phases - 1) / 2
        dz = ring * zlen
        c, s = math.cos(dth), math.sin(dth)
        rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        for pc in pieces:
            lift = ring * ring_gap + (slide if pc["rotor"] else 0.0)
            u_k = Unit(pc["cat"], (0.0, 0.0, round(lift, 6)), vec(pc["s2"], dth), vec(pc["s3"], dth))
            u = index.setdefault(u_k, len(index))
            bodies.append(Body(u, pc["poly"], pc["r0"], pc["r1"], math.degrees(dth), True, dz, m.r_g))
            body = pc["tri"] @ rot + (0.0, 0.0, dz)
            tris.append(body)
            inwards.append(pc["inw"] @ rot)
            cols.append(np.tile(to_rgba(pc["col"]), (len(body), 1)))
            tri_unit.append(np.full(len(body), u))
            if outlines:
                lines.append(pc["lines"] @ rot + (0.0, 0.0, dz))
                line_unit.append(np.full(len(pc["lines"]) // 2, u))
    legend = {"Stator iron": COLORS[SIRON], "Rotor iron": COLORS[RIRON], "Magnet +r": COLORS["N"],
              "Magnet −r": COLORS["S"], "Hoop coil": COLORS[COIL]}
    if not tris:
        z = np.zeros(3)
        return SurfaceMesh(np.zeros((0, 3, 3)), np.zeros((0, 4)), np.zeros((0, 3)), (z, z), legend,
                           np.zeros(0, dtype=int), np.zeros(0, dtype=int), [], (1, 1), np.zeros(0), np.zeros((0, 3)), 0)
    tri = np.concatenate(tris)
    shade = _shade(tri)
    col = np.concatenate(cols)
    col[:, :3] *= shade[:, None]
    pts = tri.reshape(-1, 3)
    return SurfaceMesh(tri, col, np.concatenate(lines) if lines else np.zeros((0, 3)),
                       (pts.min(axis=0), pts.max(axis=0)), legend, np.concatenate(tri_unit),
                       np.concatenate(line_unit) if line_unit else np.zeros(0, dtype=int), list(index), (1, 1),
                       shade, np.concatenate(inwards), len(tri) // len(copies), bodies)
