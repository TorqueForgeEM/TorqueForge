"""TorqueForge 3D – 3D models of the machines from the 2D cross-section.

Builds on ``torqueforge`` without changing it: the input is the 2D FEMM model (:class:`torqueforge.femm.FemmModel`,
the cross-section that a FEMM run solves), the output a 3D CAD model in which every region of the cross-section
is extruded over the axial length of its part – the rotor may be longer (or shorter) than the stator and
shifted axially. See ``docs/3d/README.md``.

Example::

    from torqueforge.api import Model
    from torqueforge3d import build_model3d

    m3 = build_model3d(Model("ipmsm_v").femm_model(), rotor_length=110.0)   # stator: the stack length
    print(m3.summary())
    m3.write_step("ipmsm_v.step")
    m3.preview("ipmsm_v.png")

The geometry kernel (OpenCASCADE via ``netgen.occ``) is needed only for :meth:`Model3D.shape` and what builds on it;
install it with ``uv sync --group 3d``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torqueforge.femm.model import FemmModel

from .layout import GAP, ROTOR, STATOR, AxialLayout, Layout3D, Region, build_layout, default_end_space

__all__ = ["GAP", "ROTOR", "STATOR", "AxialLayout", "Model3D", "Region", "build_model3d", "from_project"]


@dataclass
class Model3D:
    """A 3D model: the 2D model it comes from, the axial layout and its regions (and the CAD shape, built lazily)."""

    model2d: FemmModel
    layout: Layout3D
    _shape: object = field(default=None, repr=False)

    @property
    def axial(self) -> AxialLayout:
        return self.layout.axial

    @property
    def regions(self) -> list[Region]:
        return self.layout.regions

    def region(self, name: str) -> Region:
        """The region of a solid / mesh domain name."""
        return next(r for r in self.layout.regions if r.name == name)

    @property
    def shape(self):
        """The CAD model (``netgen.occ``): one solid per region, glued conformally, solid name = region name."""
        if self._shape is None:
            from .occ import build_shape

            self._shape = build_shape(self.layout)
        return self._shape

    def geometry(self):
        """``netgen.occ.OCCGeometry`` of the shape, for meshing (``geometry().GenerateMesh(maxh=…)``)."""
        from netgen.occ import OCCGeometry

        return OCCGeometry(self.shape)

    def write_step(self, path: str, *, air: bool = True, full: bool = False) -> str:
        """STEP file of the model [mm], solid names = region names. ``air``: with the air regions (slots, air gap, end
        region – the FEM model as it is); else only the machine parts (iron, magnets, coil sides, …). ``full``: the
        whole machine (the modelled sector turned about the axis, copies named ``…/s<k>``), else the sector."""
        from .occ import step_shape

        if air and not full:
            shape = self.shape
        else:
            sym = self.model2d.symmetry
            n = round(360.0 / sym.angle_deg) if full else 1
            shape = step_shape(self.layout, air=air, sectors=n, sector_deg=sym.angle_deg)
        shape.WriteStep(str(path))
        return str(path)

    def preview(self, path: str | None = None, **kw):
        """Picture of the model (matplotlib), see :func:`torqueforge3d.preview.plot_model`."""
        from .preview import plot_model

        return plot_model(self, path, **kw)

    def summary(self) -> str:
        ax = self.axial
        sym = self.model2d.symmetry
        lo, hi = ax.overhang
        lines = [
            f"Cross-section: {sym.description}",
            f"Stator length {ax.stator_length:g} mm, rotor length {ax.rotor_length:g} mm, "
            f"rotor offset {ax.rotor_offset:g} mm, end space {ax.end_space:g} mm"
            + (" (axially half model, z >= 0)" if ax.half else ""),
            f"Rotor overhang: {lo:g} mm (z-) / {hi:g} mm (z+)",
            (f"Domain z = {ax.domain[0]:g} ... {ax.domain[1]:g} mm in {len(ax.slices())} slices, "
            f"{len(self.regions)} regions"),
            "Volumes of the modelled section [cm³]:",
        ]
        for mat, v in sorted(self.layout.volumes().items()):
            lines.append(f"  {mat:<14s} {v / 1000:10.2f}")
        return "\n".join(lines)


def build_model3d(model: FemmModel, *, stator_length: float | None = None, rotor_length: float | None = None,
                  rotor_offset: float = 0.0, end_space: float | None = None, half: bool = False) -> Model3D:
    """3D model of a 2D FEMM model.

    stator_length: axial length of the stator [mm]; default the stack length of the 2D model.
    rotor_length:  axial length of the rotor (iron, magnets, shaft, field winding) [mm]; default the stator length.
                   Longer than the stator: the rotor overhangs (by half the difference on either side).
    rotor_offset:  axial shift of the rotor centre against the stator centre [mm].
    end_space:     air beyond the longest part at either end [mm]; default 20 % of the outer radius.
    half:          only z >= 0 (symmetry plane at z = 0); needs ``rotor_offset == 0``.
    """
    ls = float(stator_length if stator_length is not None else model.depth_mm)
    lr = float(rotor_length if rotor_length is not None else ls)
    es = float(end_space if end_space is not None else default_end_space(model))
    axial = AxialLayout(ls, lr, float(rotor_offset), es, bool(half))
    return Model3D(model, build_layout(model, axial))


def from_project(path_or_model, **kw) -> Model3D:
    """3D model of a TorqueForge project (``.tqf`` path) or of a ``torqueforge.api.Model``."""
    from torqueforge.api import Model, load

    m = path_or_model if isinstance(path_or_model, Model) else load(str(path_or_model))
    return build_model3d(m.femm_model(), **kw)
