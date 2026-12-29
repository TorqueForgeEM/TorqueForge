"""Analytic cross-section ("network only"): the same regions and ports as the FE section, with resistances of
one-dimensional elements – exact for the idealised shapes (a radial cylinder, a slab), an approximation of the
real section (teeth as bars of constant width, a slot as a slab across its width, the rotor iron as a cylinder with
the conductivity reduced by its share of the annulus). Used without FEMM and as a cross-check of the FE section.

Every 1D element with uniform heat generation is reduced exactly like the FE section: the hybrid response
[T̄, F] = H·[Q, T_ports] of its analytic solution is inverted to a conductance block among its mean temperature and
its surfaces (for a slab this is Mellor's T-network with the −R/6 branch).
"""

from __future__ import annotations

import math

import numpy as np

from . import props
from .section_fe import PORTS, SectionModel


def _block_from_h(h_tq, h_tt, h_fq, h_ft) -> np.ndarray:
    inv = 1.0 / h_tq
    return np.block([[np.array([[inv]]), -inv * h_tt[None, :]],
                     [h_fq[:, None] * inv, h_ft - inv * np.outer(h_fq, h_tt)]])


def radial_block(a: float, b: float, k: float) -> np.ndarray:
    """Conductance block per metre among (mean, inner surface, outer surface) of a hollow cylinder a < r < b with
    uniform heat generation (exact)."""
    la = math.log(b / a)
    area = math.pi * (b * b - a * a)
    # mean of ln(r/a) over the annulus and of r²
    m_ln = (b * b * la - (b * b - a * a) / 2) / (b * b - a * a)
    m_r2 = (b ** 4 - a ** 4) / 2 / (b * b - a * a)

    def solution(q, t1, t2):  # q [W/m³]: T = −q r²/(4k) + c1 ln(r/a) + c0
        c1 = (t2 - t1 + q * (b * b - a * a) / (4 * k)) / la
        c0 = t1 + q * a * a / (4 * k)
        mean = -q * m_r2 / (4 * k) + c1 * m_ln + c0
        # radial outward heat flow Φ(r) = −2πr·k·dT/dr = −2π k (−q r²/(2k) + c1)
        phi = lambda r: -2 * math.pi * k * (-q * r * r / (2 * k) + c1)
        return mean, phi(a), -phi(b)  # heat into the domain through the inner / the outer surface

    m0, fa0, fb0 = solution(1.0 / area, 0.0, 0.0)
    m1, fa1, fb1 = solution(0.0, 1.0, 0.0)
    m2, fa2, fb2 = solution(0.0, 0.0, 1.0)
    return _block_from_h(m0, np.array([m1, m2]), np.array([fa0, fb0]), np.array([[fa1, fa2], [fb1, fb2]]))


def slab_block(length: float, area: float, k: float) -> np.ndarray:
    """Conductance block among (mean, end 0, end 1) of a bar with uniform generation (exact; Mellor's T)."""
    r = length / (k * area)
    # mean = Q·R/12 + (T0 + T1)/2; heat in at the ends: F0 = −Q/2 + (T0 − T1)/R ... (exact for the 1D bar)
    h_tq = r / 12
    h_tt = np.array([0.5, 0.5])
    h_fq = np.array([-0.5, -0.5])
    h_ft = np.array([[1 / r, -1 / r], [-1 / r, 1 / r]])
    return _block_from_h(h_tq, h_tt, h_fq, h_ft)


def series_block(names: list[str], g: np.ndarray, merge: dict[str, str]) -> tuple[list[str], np.ndarray]:
    return [merge.get(n, n) for n in names], g


def field_block(ts, area: float) -> np.ndarray:
    """Field coils → rotor iron [W/(m·K)] (per metre, all coils): every coil side a cuboid with uniform heat (Mellor's
    1D elements in both directions, joined at the mean node as in the cuboid models of lumped networks): across its
    width to the pole body (the side towards the gap between the poles adiabatic), across its depth to the yoke
    (base) and to the pole shoe where it covers the coil; every contact through the liner (``h_liner``). Coil sides
    of unknown shape: square."""
    n_c = max(ts.poles, 1) * 2
    a_c = area / n_c
    if ts.field_coil:
        w, d, cover = ts.field_coil
        f = math.sqrt(a_c / (w * d))  # clipped coils: the drawn area at the drawn proportions
        w, d, cover = w * f, d * f, cover * f
    else:
        w = d = math.sqrt(a_c)
        cover = 0.0
    k = ts.k_slot(ts.cu_fill_field, ts.field_conductor)
    h = ts.h_liner
    r_x = w / (3 * k * d) + 1.0 / (h * d)  # one cooled face: mean − face = w/(3kA)
    r_base = d / (2 * k * w) + 1.0 / (h * w)
    g_c = 1.0 / r_base + (1.0 / (d / (2 * k * w) + 1.0 / (h * cover)) if cover > 0 else 0.0)
    r_y = 1.0 / g_c - d / (6 * k * w)  # Mellor T: the centre branch −R/6 of the slab
    g = n_c * (1.0 / r_x + 1.0 / r_y)
    return np.array([[g, -g], [-g, g]])


def _contact_blocks(blocks: list, ts, region: str, k: float, port: str, n_fallback: int, areas: dict) -> None:
    """Links of a small part (wedges, pole separators, magnets) to its neighbours through the faces the geometry
    gives (:func:`~.setup.section_contacts`): per face 1/(d/(3·k·s) [+ 1/(h·s) contact] [+ d'/(3·k'·s) the coil
    behind it] [+ h_air/(k_air·s) the air to the air gap]). Without the faces: a square piece cooled on two opposite
    faces, g = 12·k per piece, to its fallback neighbour."""
    k_air = props.air(80.0).k
    h_of = {"wedge": {"winding": ts.h_liner}, "separator": {"field": ts.h_liner},
            "magnets": {"rotor_iron": ts.h_magnet, "sleeve": ts.h_magnet}}.get(region, {})
    k_of = {"winding": ts.k_slot(ts.cu_fill, ts.conductor), "field": ts.k_slot(ts.cu_fill_field, ts.field_conductor)}
    g: dict[str, float] = {}
    for role, s, d, d_o, h_air in ts.contacts.get(region, []):
        target = port if role == "gap" else ("sleeve_face" if role == "sleeve" else role)
        if role not in ("gap",) and areas.get(role, 0) <= 0:
            continue
        r = d / (3 * k * s)
        if role in h_of:
            r += 1.0 / (h_of[role] * s)
        if d_o > 0 and role in k_of:
            r += d_o / (3 * k_of[role] * s)
        if role == "gap" and h_air > 0:
            r += h_air / (k_air * s)
        g[target] = g.get(target, 0.0) + 1.0 / r
    if not g and n_fallback:
        g[{"wedge": "stator_teeth", "separator": "rotor_iron"}.get(region, port)] = 12 * k * n_fallback
    for target, gt in g.items():
        blocks.append(([region, target], np.array([[gt, -gt], [-gt, gt]])))


def analytic_section(ts, geo_extra: dict | None = None) -> tuple[SectionModel, list[tuple[list[str], np.ndarray]]]:
    """Analytic cross-section of a :class:`~.setup.ThermalSetup` as a list of conductance blocks (per metre, full
    machine) among region means, internal nodes and the ports; returns a stand-in SectionModel (regions, ports,
    areas; ``G`` empty) and the blocks."""
    a = ts.areas
    blocks: list[tuple[list[str], np.ndarray]] = []
    outer = ts.outer_rotor
    n_s = max(ts.slots, 1)
    k_lam = ts.k_lam
    # stator: yoke cylinder, teeth bars, slot slabs
    y0, y1 = (ts.yoke_band[0] * 1e-3, ts.yoke_band[1] * 1e-3)
    if outer:  # yoke inside: stator back at y0, teeth outwards
        blocks.append((["stator_yoke", "stator_back", "yoke_teeth"], radial_block(y0, y1, k_lam)))
        l_t = ts.r_bore - y1
    else:
        blocks.append((["stator_yoke", "yoke_teeth", "stator_back"], radial_block(y0, y1, k_lam)))
        l_t = y0 - ts.r_bore
    l_t = max(l_t, 1e-4)
    a_teeth = max(a.get("stator_teeth", 0.0), 1e-9)
    blocks.append((["stator_teeth", "yoke_teeth", "stator_gap"], slab_block(l_t, a_teeth / l_t, k_lam)))
    if a.get("winding", 0) > 0:
        depth = max(ts.slot_depth, 1e-4)
        w_s = a["winding"] / (n_s * depth)
        k_w = ts.k_slot(ts.cu_fill, ts.conductor)
        # slab across the slot width (walls on both sides): mean excess Q·w/(12·k·S) with S = depth per slot side
        r_in = w_s / (12 * k_w * n_s * depth)
        r_liner = 1.0 / (ts.h_liner * n_s * (2 * depth + w_s))
        g = 1.0 / (r_in + r_liner)
        blocks.append((["winding", "stator_teeth"], np.array([[g, -g], [-g, g]])))
    if a.get("wedge", 0) > 0:
        _contact_blocks(blocks, ts, "wedge", props.WEDGE_GFK.k, "stator_gap", n_s, a)
    # rotor: iron cylinder between its back and the air gap
    r_lo, r_hi = sorted((ts.r_rotor_gap, ts.r_rotor_back))
    if r_hi > r_lo:
        ann = math.pi * (r_hi ** 2 - r_lo ** 2)
        share = min(max(a.get("rotor_iron", ann) / ann, 0.05), 1.0)
        names = ["rotor_iron", "rotor_back", "rotor_gap"] if not outer else ["rotor_iron", "rotor_gap", "rotor_back"]
        blocks.append((names, radial_block(r_lo, r_hi, k_lam * share)))
    if a.get("sleeve", 0) > 0:  # a slab between the magnets (its inner face) and the air gap (exact, Mellor's T)
        t_sl = a["sleeve"] / (2 * math.pi * ts.r_rotor_gap)
        r_m = ts.r_rotor_gap - t_sl / 2 if not outer else ts.r_rotor_gap + t_sl / 2
        blocks.append((["sleeve", "sleeve_face", "rotor_gap"], slab_block(t_sl, 2 * math.pi * r_m, ts.sleeve.k)))
    if a.get("magnets", 0) > 0:
        if ts.contacts.get("magnets"):
            _contact_blocks(blocks, ts, "magnets", ts.magnet_k, "rotor_gap", 0, a)
        else:  # (no geometry: magnets of 5 mm, every face on the iron / the air gap)
            t_m = float((geo_extra or {}).get("magnet_thickness", 5e-3))
            s_face = a["magnets"] / t_m  # one face of all magnets per metre
            r_half = t_m / (6 * ts.magnet_k * s_face)
            spm = "spmsm" in ts.type_id
            g_in = 1.0 / (r_half + 1.0 / (ts.h_magnet * s_face))
            g_out = 1.0 / r_half if spm else g_in
            blocks.append((["magnets", "rotor_iron"], np.array([[g_in, -g_in], [-g_in, g_in]])))
            to = "rotor_gap" if spm else "rotor_iron"
            blocks.append((["magnets", to], np.array([[g_out, -g_out], [-g_out, g_out]])))
    if a.get("field", 0) > 0:
        blocks.append((["field", "rotor_iron"], field_block(ts, a["field"])))
    if a.get("separator", 0) > 0:
        _contact_blocks(blocks, ts, "separator", props.WEDGE_GFK.k, "rotor_gap", 2 * max(ts.poles, 1), a)
    regions = [r for r in ("stator_yoke", "stator_teeth", "winding", "wedge", "rotor_iron", "magnets", "field",
                           "sleeve", "separator") if a.get(r, 0) > 0]
    sm = SectionModel(regions=regions, ports=list(PORTS), G=np.zeros((0, 0)), areas={r: a[r] for r in regions},
                      nodes=np.zeros((0, 2)), tri=np.zeros((0, 3), int), elem_region=np.zeros(0, int), roles=[],
                      U=np.zeros((0, 0)), sector_deg=360.0, n_sectors=1.0, port_radii={},
                      rotor_inside=not outer, notes=["Cross-section: analytic network (an approximation)."])
    return sm, blocks
