"""Triangle surface of an axial-flux machine for the interactive 3D view (same :class:`SurfaceMesh` as the radial-flux
models, so :class:`torqueforge3d.gui.View3D` shows it with opacity per category and the exploded view).

Exploded view (four stages, no part passes through another – :func:`_explosion`):

1. the discs move apart along the axis, every air gap opened by what moves into it afterwards (plus a clearance);
2. the magnets lift off the back iron towards the air gap (their segments spread like the ring of magnets growing
   about the axis, so that they never close in on the next magnet), the tooth shoes lift off the teeth;
3. the coils slide axially off their teeth towards the gap of their face (beneath the shoes, which went further);
4. the magnets, coils, teeth and shoes move apart about the axis, level by level like terraces: in every disc the
   level nearest to its middle first and least far, every further level later and further out (radially outwards
   by :data:`RADIAL_BASE` + :data:`RADIAL_STEP` × its rank, times the radius of the centre of the part – the rings
   grow, every gap with them); the back irons and yokes stay; a multi-stack repeats the terraces disc by disc.
   Every level is a layer of its own, its parts of one kind, all moving alike – nothing closes in on anything.
"""

from __future__ import annotations

import itertools

import numpy as np
from matplotlib.colors import to_rgba

from torqueforge3d.surface import Body, SurfaceMesh, Unit, _body_geometry, _rot, _shade

from .geometry import AIR, COIL, COILS, GAP, MAG, MAGNET, RIRON, SHOE, TOOTH, AfmModel
from .views import coil_parts, palette

CATEGORY = {RIRON: "rotor", MAGNET: "magnets", COIL: "coils"}  # everything else: stator
SEGMENT_GROWTH = 0.2  # magnet segments: the ring of magnets grows about the axis by this fraction
RADIAL_BASE = 0.2  # last stage: the level of a disc nearest to its middle outwards by this fraction of the radius,
RADIAL_STEP = 0.22  # every further level by this much more


def _outwards(c, rank: int) -> tuple[float, float, float]:
    """The last move of a part of the level ``rank`` whose centre is ``c`` (x, y): radially outwards."""
    k = RADIAL_BASE + RADIAL_STEP * rank
    return (round(k * float(c[0]), 6), round(k * float(c[1]), 6), 0.0)


def _levels(m: AfmModel, moves: dict) -> dict[tuple[int, str], int]:
    """The rank of every level of a disc that moves apart at the end – {(layer, "magnet" | "tooth" | "coil" |
    "shoe"): rank}: 0 the level nearest to the middle of its disc (where it ends up), equal distances one rank."""
    out = {}
    for el in m.elements:
        ez0, ez1 = el.z_range(m.layers)
        zc = 0.5 * (ez0 + ez1)
        dist = {}
        for li in el.layers:
            la = m.layers[li]
            mid = 0.5 * (la.z0 + la.z1)
            dz = moves.get(li, ("", 0.0))[1]
            kinds = {f.kind for f in la.faces}
            if la.kind == MAG and MAGNET in kinds:
                dist[li, "magnet"] = abs(mid + dz - zc)
            elif la.kind == COILS:
                if TOOTH in kinds:
                    dist[li, "tooth"] = abs(mid - zc)
                if COIL in kinds:
                    dist[li, "coil"] = abs(mid + dz - zc)
            elif la.kind == SHOE:
                dist[li, "shoe"] = abs(mid + dz - zc)
        steps = sorted({round(d, 6) for d in dist.values()})
        out |= {key: steps.index(round(d, 6)) for key, d in dist.items()}
    return out


def _turned(v: tuple, ang: float) -> tuple[float, float, float]:
    """A move of the sector copy turned by ``ang`` [deg]."""
    x, y = _rot(np.array([v[:2]], dtype=float), ang)[0]
    return (round(float(x), 6), round(float(y), 6), float(v[2]))


def _explosion(m: AfmModel) -> tuple[list[float], dict[int, tuple[str, float]]]:
    """Axial lift of every disc and the move of the layers that leave their disc: {layer: (stage, dz)} – "spread"
    (magnets, shoes: stage 2) or "last" (coils: stage 3).

    Every air gap opens by what moves into it from both sides (plus a clearance ``c``): a magnet lifts by its
    thickness + c; a coil by the height of its tooth + c (it clears the tooth); a shoe in front of a coil by more
    than the coil (+ c), so that the coil stays beneath it."""
    layers, elements = m.layers, m.elements
    thick = sorted(la_hi - la_lo for la_lo, la_hi in (e.z_range(layers) for e in elements))
    g = float(m.params["g"])
    c = max(2.0 * g, 0.15 * thick[len(thick) // 2])
    z_lo, z_hi = layers[1].z0, layers[-2].z1
    zc_stack = 0.5 * (z_lo + z_hi)
    move: dict[int, tuple[str, float]] = {}
    reach = [[0.0, 0.0] for _ in elements]  # [below, above]: how far parts move beyond the disc faces
    for e, el in enumerate(elements):
        idx = el.layers
        ez0, ez1 = el.z_range(layers)
        for k, li in enumerate(idx):
            la = layers[li]
            if la.kind == MAG and len(idx) > 1:  # (a magnet disc without iron: nothing to lift off)
                side = 1 if k == len(idx) - 1 else -1 if k == 0 else 0
                if side:
                    move[li] = ("spread", side * (la.thickness + c))
            elif la.kind == COILS:
                gaps = la.gaps or tuple(j for j in (idx[0] - 1, idx[-1] + 1) if layers[j].kind == GAP)
                sides = sorted({1 if j > li else -1 for j in gaps})
                if len(sides) == 2:  # (a yokeless stator: both faces free – out of the stack's middle)
                    sides = [1 if 0.5 * (ez0 + ez1) >= zc_stack - 1e-9 else -1]
                if not sides:
                    continue
                side = sides[0]
                d = la.thickness + c
                move[li] = ("last", side * d)
                shoe = idx[k + side] if 0 <= k + side < len(idx) and layers[idx[k + side]].kind == SHOE else None
                if shoe is not None:
                    move[shoe] = ("spread", side * (d + c))
        for k, li in enumerate(idx):  # the shoes without a coil behind them
            la = layers[li]
            if la.kind == SHOE and li not in move:
                move[li] = ("spread", (1 if k == len(idx) - 1 else -1) * (la.thickness + c))
        for li in idx:
            if li in move:
                dz = move[li][1]
                if dz > 0:
                    reach[e][1] = max(reach[e][1], layers[li].z1 + dz - ez1)
                else:
                    reach[e][0] = max(reach[e][0], ez0 - (layers[li].z0 + dz))
    lift = [0.0]
    for e in range(1, len(elements)):
        lift.append(lift[-1] + reach[e - 1][1] + reach[e][0] + c)
    mid = 0.5 * (lift[0] + lift[-1])
    return [v - mid for v in lift], move


def _segments(poly, n_w: int, n_r: int, gap: float, r_i: float, r_o: float, a0: float, a1: float):
    """A magnet (annular sector) split into n_w × n_r pieces (across the width, along the radius)."""
    from .geometry import annular_sector

    if n_w <= 1 and n_r <= 1:
        return [(poly, np.asarray(poly.centroid.coords[0]))]
    out = []
    da, dr = (a1 - a0) / n_w, (r_o - r_i) / n_r
    for i, k in itertools.product(range(n_w), range(n_r)):
        s = annular_sector(r_i + k * dr, r_i + (k + 1) * dr, a0 + i * da, a0 + (i + 1) * da)
        s = s.intersection(poly) if not s.equals(poly) else s  # (a shaped or skewed magnet: its own outline)
        s = s.buffer(-gap / 2, join_style="mitre") if gap > 0 else s
        if not s.is_empty and s.geom_type == "Polygon":
            out.append((s, np.asarray(s.centroid.coords[0])))
    return out


def whole_faces(m: AfmModel, la) -> list:
    """The faces of a layer with every face that the sector sides cut (``Face.full``) replaced by its whole outline,
    each body once: in the sector that holds the centre of its outline (the pieces at the other side belong to the
    copy of the neighbouring sector)."""
    import dataclasses
    import math

    if m.full:
        return list(la.faces)
    a_hi = m.sector_deg
    out, seen = [], set()
    for f in la.faces:
        full = getattr(f, "full", None)
        if full is None:
            out.append(f)
            continue
        if f.tag in seen:
            continue
        seen.add(f.tag)
        c = full.centroid
        if math.degrees(math.atan2(c.y, c.x)) % 360.0 < a_hi:
            out.append(dataclasses.replace(f, poly=full))
    return out


def afm_surface_mesh(m: AfmModel, *, sectors: int | str = 1, outlines: bool = True,
                     magnet_segments: tuple[int, int] = (1, 1), colors: dict | None = None,
                     hidden=(), whole: bool = True) -> SurfaceMesh:
    """Triangles of the solid bodies of ``m``; ``sectors`` copies of the modelled sector (``"all"``: whole machine);
    magnet_segments: (across the width, along the radius); ``colors``: TorqueForge colour scheme (default: its
    standard colours – magnets N red / S green, coils by phase, negative coils darker); ``hidden``: keys of
    components left out (:mod:`.components`); ``whole``: coils, teeth, shoes and magnets that the sector sides cut
    are drawn whole, each once – in the sector that holds its centre (else the pieces of the FEM model)."""
    from .components import component_of
    from .shapes import rotor_radii

    hidden = set(hidden or ())
    cols_, phases = palette(colors)
    sym = m.symmetry
    n_copies = sym.repeats if sectors == "all" else max(1, min(int(sectors), sym.repeats))
    p = m.params
    r_i, r_o = rotor_radii(p)  # (the magnets)
    n_w, n_r = (max(1, int(v)) for v in magnet_segments)
    lifts, moves = _explosion(m)
    rank = _levels(m, moves)
    last_rank = max(max(rank.values(), default=0), 1)
    grow = SEGMENT_GROWTH if n_w * n_r > 1 else 0.0
    zero = (0.0, 0.0, 0.0)

    pieces = []  # (polygon, z0, z1, kind, color, unit)
    for li, la in enumerate(m.layers):
        if la.element < 0:
            continue
        lift = (0.0, 0.0, round(lifts[la.element], 6))
        stage, dz = moves.get(li, ("", 0.0))
        dz = round(dz, 6)
        for f in (whole_faces(m, la) if whole else la.faces):
            if f.kind == AIR or (hidden and component_of(m, li, f.kind) in hidden):
                continue
            if f.kind == MAGNET:
                a = np.degrees(np.arctan2(*np.asarray(f.poly.exterior.coords)[:, ::-1].T))
                a0, a1 = float(a.min()), float(a.max())
                if a1 - a0 > 180:  # crosses ±180°
                    a = np.where(a < 0, a + 360, a)
                    a0, a1 = float(a.min()), float(a.max())
                col = cols_["N"] if f.mag > 0 else cols_["S"]
                alt = cols_["S"] if f.mag > 0 else cols_["N"]  # the next sector of an anti-periodic machine
                for s, c in _segments(f.poly, n_w, n_r, max(0.1, 0.004 * r_o), r_i, r_o, a0, a1):
                    # the segments apart: the ring of magnets grows about the axis (gaps grow, never shrink)
                    spread = (*(grow * c), dz)
                    k = rank.get((li, "magnet"), 0)
                    pieces.append((s, la.z0, la.z1, "magnets", col,
                                   Unit("magnets", lift, tuple(round(float(v), 6) for v in spread), zero,
                                        _outwards(c, k), k / last_rank), alt))
                continue
            if f.kind == COIL:  # the coil sides in the colours of their current direction (as in the 2D section)
                k = rank.get((li, "coil"), 0)
                unit = Unit("coils", lift, zero, (0.0, 0.0, dz) if stage == "last" else zero,
                            _outwards(f.poly.centroid.coords[0], k), k / last_rank)
                for poly, col, alt in coil_parts(m, f, li, colors):
                    pieces.append((poly, la.z0, la.z1, "coils", col, unit, alt))
                continue
            cat = CATEGORY.get(f.kind, "stator")
            col = cols_.get(f.kind, "#95a5a6")
            spread = (0.0, 0.0, dz) if stage == "spread" else zero
            level = (li, "shoe") if la.kind == SHOE else (li, "tooth") if f.kind == TOOTH else None  # (yokes stay)
            k = rank.get(level, 0)
            radial = _outwards(f.poly.centroid.coords[0], k) if level else zero
            pieces.append((f.poly, la.z0, la.z1, cat, col,
                           Unit(cat, lift, spread, zero, radial, k / last_rank if level else 0.0), col))

    geo = {}
    index: dict[Unit, int] = {}
    tris, cols, lines, tri_unit, line_unit, inwards, bodies = [], [], [], [], [], [], []
    legend = {"Rotor iron": cols_[RIRON], "Stator iron": cols_["siron"], "Magnet N": cols_["N"],
              "Magnet S": cols_["S"], "Coil A": phases[0], "Coil B": phases[1], "Coil C": phases[2]}
    for k in range(n_copies):
        flip = sym.kind == "antiperiodic" and k % 2 == 1
        ang = k * sym.angle_deg
        for poly, z0, z1, cat, col, unit, alt in pieces:
            if flip:  # anti-periodic copy: magnets and coil currents reversed
                col = alt
            u_k = Unit(unit.category, unit.lift, _turned(unit.spread, ang), unit.last, _turned(unit.radial, ang),
                       unit.delay)
            u = index.setdefault(u_k, len(index))
            bodies.append(Body(u, poly, z0, z1, ang))
            if id(poly) not in geo:
                geo[id(poly)] = _body_geometry(poly)
            caps, segs = geo[id(poly)]
            caps_xy = _rot(caps.reshape(-1, 2), ang).reshape(-1, 3, 2)
            seg_xy = _rot(segs.reshape(-1, 2), ang).reshape(-1, 2, 2)
            t, inw = [], []
            for z, nz in ((z0, 1.0), (z1, -1.0)):
                t.append(np.concatenate([caps_xy, np.full((*caps_xy.shape[:2], 1), z)], axis=2))
                inw.append(np.tile((0.0, 0.0, nz), (len(caps_xy), 1)))
            a, b = seg_xy[:, 0], seg_xy[:, 1]
            d = b - a
            n_in = np.column_stack([-d[:, 1], d[:, 0], np.zeros(len(d))])
            n_in /= np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-12)
            za, zb = np.full((len(a), 1), z0), np.full((len(a), 1), z1)
            p00, p10, p01, p11 = np.hstack([a, za]), np.hstack([b, za]), np.hstack([a, zb]), np.hstack([b, zb])
            t += [np.stack([p00, p10, p11], axis=1), np.stack([p00, p11, p01], axis=1)]
            inw += [n_in, n_in]
            body = np.concatenate(t)
            tris.append(body)
            inwards.append(np.concatenate(inw))
            cols.append(np.tile(to_rgba(col), (len(body), 1)))
            tri_unit.append(np.full(len(body), u))
            if outlines:
                for zz in (za, zb):
                    lines.append(np.stack([np.hstack([a, zz]), np.hstack([b, zz])], axis=1).reshape(-1, 3))
                    line_unit.append(np.full(len(a), u))
    if not tris:  # every component hidden
        z = np.zeros(3)
        return SurfaceMesh(np.zeros((0, 3, 3)), np.zeros((0, 4)), np.zeros((0, 3)), (z, z), legend,
                           np.zeros(0, dtype=int), np.zeros(0, dtype=int), [], (n_w, n_r), np.zeros(0),
                           np.zeros((0, 3)), 0)
    tri = np.concatenate(tris)
    shade = _shade(tri)
    col = np.concatenate(cols)
    col[:, :3] *= shade[:, None]
    pts = tri.reshape(-1, 3)
    return SurfaceMesh(tri, col, np.concatenate(lines) if lines else np.zeros((0, 3)),
                       (pts.min(axis=0), pts.max(axis=0)), legend, np.concatenate(tri_unit),
                       np.concatenate(line_unit) if line_unit else np.zeros(0, dtype=int), list(index), (n_w, n_r),
                       shade, np.concatenate(inwards), len(tri) // n_copies, bodies)
