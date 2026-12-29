"""CAD model of an axial-flux machine (OpenCASCADE via ``netgen.occ``) and its STEP export.

Every face of every layer (:mod:`.geometry`) becomes one prism (solid) over the axial extent of its layer: magnets,
rotor and stator iron (back irons, shoes, teeth), the tooth coils (rings around the teeth) and – with ``air=True`` – the
air of each layer (background of the layer, air gaps and the end air up to the boundary of the model domain), so that
the CAD model can be meshed for FEM as it is.

* Outlines: arcs and the rounded coil corners become true circular arcs, shared by the neighbouring faces of a layer
  (:class:`torqueforge3d.occ.EdgeCache`); the faces of a layer are glued in 2D and extruded together, all layers are
  glued in 3D: neighbouring solids share their faces (conformal, ready for meshing).
* Solid names are the domain names of the 3D FEM mesh (:func:`.fem3d.domain_name`): ``magnet/L<layer>/<face><u|d>``
  (magnetised along +z / −z), ``coil/L<layer>/c<tooth>``, ``tooth/L<layer>/c<tooth>``, ``riron/…``, ``siron/…``,
  ``air/L<layer>/bg``, ``gap/L<layer>/bg``. :func:`manifest` lists every solid with its material, magnetisation,
  coil (phase, sign) and a point inside it – for setting up the model in another FEM program.
* The model is either the simulated sector (``full=False``, the sector of :func:`.geometry.build_afm` with its
  (anti-)periodic sides) or the whole machine (``full=True``). Units: mm.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from .geometry import COIL, GAP, MAGNET, RIRON, SIRON, TOOTH, AfmModel, annular_sector, build_afm

KIND_MATERIAL = {MAGNET: "Magnet", RIRON: "Rotor iron", SIRON: "Stator iron", TOOTH: "Stator iron", COIL: "Coil",
                 "air": "Air", "gap": "Air"}
_MIN_AREA_MM2 = 1e-6  # background pieces smaller than this are numerical dust of the polygon difference
GRID_MM = 1e-9  # precision grid of the air pieces (far below the node tolerance 1e-6 mm of the CAD outlines)


def _domain(m: AfmModel) -> Polygon:
    return annular_sector(m.r_min, m.r_max, 0.0, 360.0 if m.full else m.sector_deg)


def _pieces(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom] if isinstance(geom, Polygon) else \
        [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    return [p for p in polys if p.area > _MIN_AREA_MM2]


def regions(m: AfmModel, *, air: bool = True) -> list[dict]:
    """The solids of the model: per layer its faces (and with ``air`` the air around them), each a dict with
    ``name``, ``kind``, ``layer``, ``polygon`` [mm], ``z0``/``z1`` [mm], ``mag`` (magnets: +1 / −1 along z) and
    ``coil`` (tooth index of a coil / tooth, −1 otherwise)."""
    from .fem3d import domain_name

    domain = _domain(m)
    out = []
    for li, la in enumerate(m.layers):
        for e, f in enumerate(la.faces):
            out.append({"name": domain_name(m, li, e), "kind": f.kind, "layer": li, "polygon": f.poly, "z0": la.z0,
                        "z1": la.z1, "mag": int(f.mag), "coil": int(f.coil)})
        if not air:
            continue
        # on a fine grid: a plain difference keeps hairline channels (width ~1e-12 mm) along edges that the faces
        # share with the domain (the sector sides), which join pieces of air that are apart
        rest = shapely.difference(domain, unary_union([f.poly for f in la.faces]), grid_size=GRID_MM) \
            if la.faces else domain
        for poly in _pieces(rest):
            out.append({"name": domain_name(m, li, -1), "kind": "gap" if la.kind == GAP else "air", "layer": li,
                        "polygon": poly, "z0": la.z0, "z1": la.z1, "mag": 0, "coil": -1})
    return out


def _corner_keys(polys) -> set:
    from .fem3d import _corners

    return _corners(polys)


def build_shape(m: AfmModel, *, air: bool = True):
    """All solids of ``m`` in one conformal shape (``netgen.occ``), every solid named (see the module docstring)."""
    from netgen import occ

    from torqueforge3d.occ import EdgeCache

    regs = regions(m, air=air)
    cache = EdgeCache(_corner_keys([r["polygon"] for r in regs]))
    slabs = []
    for li, la in enumerate(m.layers):
        mine = [r for r in regs if r["layer"] == li]
        if not mine:
            continue
        faces = []
        for r in mine:
            f = cache.face(r["polygon"])
            f.name = r["name"]
            faces.append(f)
        glued = occ.Glue(faces) if len(faces) > 1 else faces[0]
        h = la.z1 - la.z0
        slab = occ.Prism(glued.Move((0.0, 0.0, la.z0)), occ.Vec(0.0, 0.0, h))
        gf = glued.faces
        if len(gf) != len(mine) or len(slab.solids) != len(gf):
            raise RuntimeError(f"Layer {li}: {len(mine)} faces glued into {len(gf)}, extruded into "
                               f"{len(slab.solids)} solids.")
        for f, s in zip(gf, slab.solids, strict=True):  # the prism keeps the order of the faces
            if abs(f.mass * h - s.mass) > 1e-4 * max(s.mass, 1.0):  # (spline edges: OCC integrates to ~1e-5)
                raise RuntimeError(f"Layer {li}: the prism of {f.name} does not match its face.")
            s.name = f.name
        slabs.append(slab)
    shape = occ.Glue(slabs) if len(slabs) > 1 else slabs[0]
    _check(shape, regs)
    return shape


def _check(shape, regs: list[dict]) -> None:
    """Every region is one solid of its name and volume (a failed glue loses or merges solids)."""
    want: dict[str, float] = {}
    tol: dict[str, float] = {}
    for r in regs:
        h = r["z1"] - r["z0"]
        want[r["name"]] = want.get(r["name"], 0.0) + r["polygon"].area * h
        # the CAD faces have true arcs, the polygons chords of 0.5° (sagitta ≤ 1e-5·r): up to that strip along the
        # outline (it dominates for the small pieces of a face cut at a sector side)
        r_max = float(np.hypot(*np.asarray(r["polygon"].exterior.coords).T).max())
        tol[r["name"]] = tol.get(r["name"], 0.0) + 2e-5 * r_max * r["polygon"].length * h
    have: dict[str, float] = {}
    for s in shape.solids:
        have[s.name] = have.get(s.name, 0.0) + s.mass
    missing = sorted(set(want) - set(have))
    if missing:
        raise RuntimeError(f"CAD model without the solids {missing[:5]}{' …' if len(missing) > 5 else ''}.")
    for name, v in want.items():
        if abs(have[name] - v) > 1e-3 * v + tol[name] + 1e-6:
            raise RuntimeError(f"CAD solid {name}: volume {have[name]:.6g} mm³ instead of {v:.6g} mm³.")


def manifest(m: AfmModel, *, air: bool = True) -> dict:
    """Description of the solids of :func:`build_shape` for another FEM program: per solid its name, material class
    (``Air``, ``Coil``, ``Magnet``, ``Rotor iron``, ``Stator iron``), magnetisation (+1 / −1 along z), coil (phase
    0/1/2 = A/B/C, sign: +1 if a positive phase current flows counter-clockwise seen from +z), a point inside it [mm]
    and its volume [mm³]; plus the model (sector, symmetry, layers, coil layers)."""
    regs = regions(m, air=air)
    coils = {(c.layer, c.tooth): c for c in m.coils}
    solids = []
    for r in regs:
        pt = r["polygon"].representative_point()
        item = {"name": r["name"], "material": KIND_MATERIAL[r["kind"]], "kind": r["kind"], "layer": r["layer"],
                "point_mm": [float(pt.x), float(pt.y), 0.5 * (r["z0"] + r["z1"])],
                "volume_mm3": float(r["polygon"].area * (r["z1"] - r["z0"]))}
        if r["kind"] == MAGNET:
            item["magnetisation_z"] = r["mag"]
        if r["kind"] in (COIL, TOOTH):
            c = coils.get((r["layer"], r["coil"]))
            item["tooth"] = r["coil"]
            if c is not None and r["kind"] == COIL:
                item["phase"], item["sign"] = c.phase, c.sign
        solids.append(item)
    return {"topology": m.params["topology"], "units": "mm", "full": bool(m.full),
            "sector_deg": 360.0 if m.full else float(m.sector_deg), "antiperiodic": bool(m.antiperiodic),
            "repeats": int(m.repeats), "rotor_angle_deg": float(m.rotor_angle), "r_min_mm": float(m.r_min),
            "r_max_mm": float(m.r_max), "z_range_mm": [float(z) for z in m.z_range],
            "layers": [{"kind": la.kind, "z0": la.z0, "z1": la.z1, "gap_rotor": la.gap_rotor} for la in m.layers],
            "coil_height_mm": float(m.coil_height), "turns": int(m.params["turns"]),
            "parallel_paths": int(m.params["parallel_paths"]), "solids": solids}


def write_step(m: AfmModel, path: str, *, air: bool = False) -> str:
    """STEP file of the model ``m`` (sector or whole machine, as built); ``air``: with the air regions (FEM)."""
    build_shape(m, air=air).WriteStep(str(path))
    return str(path)


def export_step(p: dict, path: str, *, full: bool = True, air: bool = False, rotor_angle: float | None = None) -> str:
    """STEP file of the machine ``p``: the whole machine (``full``) or the simulated sector, with or without air."""
    return write_step(build_afm(p, rotor_angle=rotor_angle, full=full), path, air=air)


def solid_volumes(shape) -> dict[str, float]:
    """Volume of the solids of a shape by name [mm³] (e.g. of a STEP file read back)."""
    out: dict[str, float] = {}
    for s in shape.solids:
        out[s.name] = out.get(s.name, 0.0) + float(s.mass)
    return out


__all__ = ["build_shape", "export_step", "manifest", "regions", "solid_volumes", "write_step"]
