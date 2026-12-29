"""3D field view of a transverse-flux machine – the view of the axial-flux machines
(:class:`torqueforge3d.afm.field3d_view.AfmField3dView`: the body surfaces coloured by |B|, B_z, B_r or B_θ, the
three cuts with arrows, the whole machine, the rotor positions of a rotation) on the TFM field
(:class:`.field3d.TfmField3d`).

The result shown is a :class:`.evaluation.TfmResult` with ``fields3d`` (one solved pole pair per rotor position).
The demagnetisation check is drawn as for the AFM (:meth:`AfmField3dView.set_demag`): the magnets of the 3D model
coloured by the utilisation or the field of a load case (:mod:`.demag_field`).
"Whole machine" shows the phase ring (all p pole pairs); the mirror image of a half model is always drawn.
"""

from __future__ import annotations

import numpy as np

from torqueforge3d.afm.field3d import clip, components, kept
from torqueforge3d.afm.field3d_view import CUTS, DEMAG_KEYS, MAX, MEAN, PERIOD, SURFACE_STEPS, AfmField3dView

from .field3d import TfmField3d


class TfmField3dView(AfmField3dView):
    """The 3D field of a TFM rotation (see the module docstring)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.whole_check.setText("Whole phase ring")
        self.whole_check.setToolTip("All p pole pairs around the axis (copies of the solved pole pair – the field "
                                    "repeats exactly from pole pair to pole pair)")
        self.cut_checks["theta"].setToolTip("The half-plane θ = const: an r–z section through the cores")
        self.cut_checks["r"].setToolTip("The cylinder r = const, e.g. the middle of the air gap (the unrolled air-gap "
                                        "surface)")

    # ---------------------------------------------------------------- inputs
    def _show(self, result, message: str = "", keep_view: bool = False) -> None:
        self.result = result if result is not None and getattr(result, "fields3d", None) else None
        self._fields, self._surfaces, self._edges, self._stats_cache = {}, {}, {}, {}
        self._bases, self._vis_cache = {}, {}
        if not keep_view:
            self._model0 = None
        self.play_button.setChecked(False)
        ok = self.result is not None
        for w in (self.quantity, self.position_slider, self.play_button, self.edges_check, self.cut_check,
                  self.cut_panel, self.whole_check):
            w.setEnabled(ok)
        self.range_row.setVisible(ok)
        self.components.setEnabled(ok)
        self.position_row.setVisible(False)
        if ok:
            from .components import components

            self.components.set_components(components(self._model(0)))
        if not ok:
            self._clear()
            self.message.setText(message or "No 3D field – run an analysis.")
            self.message.setVisible(True)
            self.info.setText("")
            return
        self.message.setVisible(False)
        n = len(self.result.fields3d)
        from PySide6.QtCore import QSignalBlocker

        with QSignalBlocker(self.position_slider):
            self.position_slider.setRange(0, max(n - 1, 0))
            self.position_slider.setValue(min(self.position_slider.value(), n - 1))
        self.position_slider.setEnabled(n > 1)
        self.position_row.setVisible(n > 1)
        self.play_button.setEnabled(n > 1)
        self._set_ranges()
        if not keep_view:
            self._framed = False
        self.redraw()

    def _demag_geometry(self, params: dict, res) -> dict:
        """The prism mesh of the TFM at θ = 0, where the sample points of the check are (:mod:`.points`)."""
        from .demag_field import geometry_field

        return geometry_field(params, 0.0)

    def _demag_prisms(self, geom: dict, xyz: np.ndarray, values: np.ndarray) -> np.ndarray:
        from torqueforge3d.afm.demag_field import prism_values

        return prism_values(geom, xyz, values, TfmField3d)

    def whole(self) -> bool:
        return self.whole_check.isChecked() and self.result is not None

    def _set_ranges(self) -> None:
        from .params import magnet_row_centre

        f = self._field(0)
        p = self.result.params
        old = dict(self._ranges)
        half_len = max(float(p["L_ph"]), float(p.get("L_r") or 0.0) or float(p["L_ph"]), float(p["l_m"])) / 2
        theta = f.whole_theta if self.whole() else f.theta_range
        self._ranges = {"z": (-half_len, half_len), "theta": theta, "r": f.r_range}
        defaults = {"z": -magnet_row_centre(p) if p["core"] in ("ui", "u", "e") else 0.0,
                    "theta": 0.5 * (f.theta_range[0] + f.theta_range[1]), "r": 0.5 * float(p["D_g"])}
        for key, *_ in CUTS:
            lo, hi = self._ranges[key]
            sp = self.cut_spins[key]
            v = self._cut_value(key)
            keep = old.get(key) is not None and old[key][0] <= v <= old[key][1] and lo <= v <= hi
            from PySide6.QtCore import QSignalBlocker

            with QSignalBlocker(sp):
                sp.setRange(lo, hi)
            self.set_cut(key, v if keep else defaults[key], redraw=False)

    # ---------------------------------------------------------------- data
    def _pole_pairs(self) -> int:
        return int(self.result.fields3d[0]["pole_pairs"])

    def _rotor_domains(self, f) -> np.ndarray:
        """Bool per domain number (0 … len(domains)): the layers on the rotor side of the air gap move with the
        rotor (magnets, pole pieces, back iron and the air between them)."""
        m = self._solved_model(0)
        gap = m.gap_layer()
        out = np.zeros(len(f.domains) + 1, dtype=bool)
        for d, name in enumerate(f.domains, start=1):
            parts = name.split("/")
            if len(parts) > 1 and parts[1][:1] == "L" and parts[1][1:].isdigit():
                li = int(parts[1][1:])
                out[d] = li > gap if m.stator_inner else li < gap
        return out

    def _field(self, i: int) -> TfmField3d:
        if i in (MEAN, MAX):
            return self._period_field(i)
        if i not in self._fields:
            f = TfmField3d(self.result.fields3d[i])
            f.position = i  # (the hidden components: the domains of the model of this position)
            self._fields[i] = f
        return self._fields[i]

    def _solved_model(self, i: int):
        """The model that was meshed at position ``i`` (a half model with the mirror symmetry): its domains."""
        from .geometry import build_tfm

        key = ("solved", i)
        if key not in self._vis_cache:
            f = self.result.fields3d[i]  # (a mirrored open-circuit position: the model that was solved)
            self._vis_cache[key] = build_tfm(self.result.params,
                                             theta_el=float(f.get("model_theta", f.get("theta_el", 0.0))))
        return self._vis_cache[key]

    def _model(self, i: int):
        from .geometry import build_tfm

        i = 0 if i in (MEAN, MAX) else i
        if i == 0 and self._model0 is not None:
            return self._model0
        m = build_tfm(self.result.params, theta_el=float(self.result.fields3d[i].get("theta_el", 0.0)), half=False)
        if i == 0:
            self._model0 = m
        return m

    def hidden(self) -> frozenset:
        return frozenset(self.components.shown_hidden())

    def _visibility(self, f):
        """(solved part, mirrored half): visible per domain number of ``f`` (None: nothing hidden)."""
        hidden = self.hidden()
        if not hidden:
            return None
        i = getattr(f, "position", 0)
        key = (i, hidden)
        if key not in self._vis_cache:
            from .components import domain_visibility

            self._vis_cache[key] = domain_visibility(self._solved_model(i), f.domains, hidden)
        return self._vis_cache[key]

    def _h(self) -> float:
        f = self._field(0)
        return max(0.25, (f.r_range[1] - f.r_range[0]) / SURFACE_STEPS)

    def _surface(self, i: int) -> tuple:
        key = (i, self.whole(), self.hidden())
        if key not in self._surfaces:
            from .surface import tfm_surface_mesh

            f = self._field(i)
            vis = self._visibility(f)
            solid = f.solid_domains()
            shown = None if vis is None else (vis[0] & solid, vis[1] & solid)
            self._surfaces[key] = f.surface(self.whole(), shown=shown)
            try:
                lines = tfm_surface_mesh(self._model(i), "phase" if self.whole() else "pole_pair",
                                         hidden=self.hidden()).lines
            except Exception:  # noqa: BLE001 – orientation only
                lines = np.zeros((0, 3))
            self._edges[key] = np.asarray(lines, dtype=np.float64).reshape(-1, 3)
        return self._surfaces[key]

    def _wrap(self) -> bool:
        return self.whole()

    def _stats(self, key: str) -> tuple[float, float]:
        if key in DEMAG_KEYS:  # (the demagnetisation check: lowest and highest value of the sample points)
            return self._demag["stats"] if self._demag is not None else (0.0, 1.0)
        if key in PERIOD and key not in self._stats_cache:
            self._stats_cache[key] = self._period_stats(key)
        if key not in self._stats_cache:
            vals = []
            for i in range(len(self.result.fields3d)):
                f = self._field(i)
                xyz, b = f.prism_values()
                z_lo, z_hi = self._ranges.get("z", f.z_range)
                inside = (np.abs(xyz[:, 2]) <= max(abs(z_lo), abs(z_hi)) + 1e-9)
                vals.append(np.abs(components(b[inside], xyz[inside])[key]))
            v = np.concatenate(vals) if vals else np.ones(1)
            v = v[np.isfinite(v)]
            self._stats_cache[key] = (float(np.percentile(v, 99.5)), float(v.max())) if len(v) else (1.0, 1.0)
        return self._stats_cache[key]

    def cuts(self) -> dict:
        if self.result is None:
            return {}
        f = self._field(self._index())
        active = self.active_cuts()
        out = {}
        z_lo, z_hi = self._ranges["z"]
        for key, (value, _inv) in active.items():
            cut = f.cut(key, value, self.whole())
            keep = self._shown_kinds(cut.kind) & self._visible(f, cut.dom, cut.xyz[:, :, 2].mean(axis=1))
            mk = self._shown_kinds(cut.mesh_kind) & self._visible(f, cut.mesh_dom, cut.mesh[:, :, 2].mean(axis=1))
            if key != "z":  # the end air beyond the phase only with the surrounding air
                zc = cut.xyz[:, :, 2].mean(axis=1)
                keep &= self.air_check.isChecked() | ((zc > z_lo - 1e-6) & (zc < z_hi + 1e-6))
                zm = cut.mesh[:, :, 2].mean(axis=1)
                mk &= self.air_check.isChecked() | ((zm > z_lo - 1e-6) & (zm < z_hi + 1e-6))
            mesh = cut.mesh[mk]
            cut.mesh = mesh[kept(mesh.mean(axis=1), active, self._wrap(), skip=key)]
            cut.xyz, cut.b = clip(cut.xyz[keep], cut.b[keep], active, self._wrap(), self._h(), skip=key)
            cut.kind = np.zeros(len(cut.xyz), dtype=np.int8)
            out[key] = cut
        return out
