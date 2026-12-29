"""The derived results of the session (``engine.derived``) on show, and the info texts of resistances, laminations and
temperatures."""

from __future__ import annotations

from ..engine.derived import STALE_CYCLE, STALE_EFFMAPS, copper
from ..femm.materials import B_REF_TABLE, grade_key, lamination, laminations, magnet_properties
from ..femm.runner import StudyResult
from ..femm.settings import PM_TYPES
from ..materials import soft_materials
from . import theme
from .extension import extensible
from .window_common import MAPS_BUSY, magnet_temperature_warnings


class DerivedResults:
    """Shows the derived results of the session and the info texts that go with them. A part of ``MainWindow``."""

    def _copper(self) -> dict:
        """Phase resistance and field copper-loss coefficient (estimated or manual, Windings tab)."""
        return copper(self._form_inputs())

    @extensible
    def _update_loss_info(self) -> None:
        """Phase (and field) resistance estimate under the resistance inputs (Windings tab)."""
        if not hasattr(self, "temp_form"):  # still building the window
            return
        self.loss_form.update_visibility(self.loss_values() | {"type_id": self.type_id})
        self.temp_form.update_visibility(self.loss_values() | {"type_id": self.type_id})
        self.loss_info.setText(self._copper_text())
        self._update_temp_info()
        if hasattr(self, "cal_form"):
            self._update_cal_visibility()
            self._update_cal_info()

    def _lamination_text(self, part: str) -> str:
        """Short description of a lamination: grade, B–H source and the loss coefficients."""
        vals = self.material_values()
        bh, mu_r, mat = lamination(vals, part)
        grade = grade_key(vals.get(f"{part}_steel"))
        db = soft_materials()
        name = (f"{db[grade].name} – {db[grade].manufacturer}" if grade in laminations()
                else ("linear μr" if grade == "linear" else "custom"))
        bh_txt = f"μr = {mu_r:g}" if bh is None else f"B–H {db[bh].name if bh in db else bh}"
        return (f"<b>{name}</b> ({bh_txt}) · d = {mat.thickness_mm:g} mm, σ = {mat.conductivity_ms_m:.2f} MS/m, "
                f"ρ = {mat.density:g} kg/m³, k<sub>s</sub> = {mat.stacking:g} · P = {mat.p_ref:g} W/kg at "
                f"{mat.b_ref:g} T/{mat.f_ref:g} Hz → k<sub>h</sub> = {mat.k_h:.4g}, k<sub>c</sub> = {mat.k_c:.3g}, "
                f"k<sub>e</sub> = {mat.k_e:g}, α = {mat.alpha:g}"
                + (f" (coefficients over B: the values at {B_REF_TABLE:g} T)" if getattr(mat, "kb", None) else ""))

    def _copper_text(self) -> str:
        if not hasattr(self, "winding_panel"):  # still building the window
            return ""
        cu = self._copper()
        lines = cu["info"] or ([f"R<sub>s</sub> = <b>{cu['R_s'] * 1e3:.1f} mΩ</b> (manual)"] if not cu["error"] else [])
        if cu["error"]:
            lines.append(f"<span style='color:{theme.current().status["error"][1]}'>Copper losses: {cu['error']}</span>")
        return "<br>".join(lines)

    def on_temperature_changed(self, key: str = "") -> None:
        if key in ("magnet_temp", "cu_temp_field"):  # B_r (FEMM model) / field resistance and voltage
            self._update_lamination_info()
            self.update_femm_info()
        self._update_temp_info()
        self.on_loss_settings_changed()

    @extensible
    def _update_temp_info(self) -> None:
        """Remanence at the magnet temperature (PM machines)."""
        if not hasattr(self, "temp_info"):
            return
        m = magnet_properties(self.material_values()) if self.type_id in PM_TYPES else None
        self.temp_info.setVisible(m is not None)
        if m is not None:
            vals = self.material_values()
            cal = " incl. calibration" if abs(float(vals.get("cal_br", 1.0)) - 1.0) > 1e-12 else ""
            text = (f"<b>B<sub>r</sub> = {m['br']:.3f} T</b> ({m['br_20']:.3f} T at 20 °C × {m['factor']:.4f}{cal}) · "
                    f"H<sub>c</sub> = {m['hc'] / 1e3:.0f} kA/m")
            self.temp_info.setText(text + "".join(
                f"<br><span style='color:{theme.current().status['error'][1]}'>{w}</span>"
                for w in magnet_temperature_warnings(vals, m)))

    @extensible
    def on_loss_settings_changed(self, *_) -> None:
        self._update_loss_info()
        self._refresh_derived()

    def _machine_masses(self) -> dict:
        """Active masses and rotor inertia of the inputs (kept while the inputs they use are unchanged)."""
        return self.session.derived.masses(self._form_inputs())

    def _derived(self, study: StudyResult, maps: str = "compute") -> dict:
        """The quantities derived from ``study`` for the inputs of the forms (``engine.derived``: ``maps`` "compute",
        "background" or "keep")."""
        return self.session.derived.evaluate(self._form_inputs(), study, maps)

    def _on_background_maps(self, lossmap) -> None:
        """The efficiency maps of ``lossmap``, evaluated in the background, are there: shown – if the settings changed
        meanwhile, they are stale as any maps of earlier settings (Run Analysis evaluates them again)."""
        study = self.results_panel.study
        if study is None or study.lossmap is not lossmap:  # another session or results by now
            self._end_run_maps()
            return
        rp = self.results_panel
        waiting = getattr(self, "_maps_status", None)
        self._maps_status = None
        self._refresh_derived()
        self._update_done_marks()  # (the drive-cycle losses: evaluated now)
        self._changed()
        eta = self._eta_summary()
        if waiting and eta and rp.status.text() == waiting:  # (the line of the run, not changed meanwhile)
            rp.set_status(waiting.replace(MAPS_BUSY, eta), rp.status.property("kind") or "ok")
        self._end_run_maps()

    def _end_run_maps(self) -> None:
        """The efficiency maps of a run are computed (or not needed any more): the run is done – its status line, and
        Run enabled again once the FEMM thread has ended."""
        pending = getattr(self, "_run_maps_pending", None)
        if pending is None:
            return
        self._finish_run_status(*pending)
        if self._femm_worker is None:
            self.results_panel.set_running(False)
            self._end_card_run()
            self.update_femm_info()

    def _refresh_lp_info(self) -> None:
        if hasattr(self, "lp_info") and self.lp_form.values().get("lp_on"):
            self._update_load_profile_info()

    def _refresh_derived(self, maps: str = "keep") -> None:
        self._check_results_current()  # (stored parts whose inputs changed: left out / back)
        rp = self.results_panel
        study = rp.study
        if study is not None and not self._frozen:  # (frozen: the results of earlier inputs stay as shown)
            before = rp.stale_text()
            rp.set_derived(self._keep_shown_derived(self._derived(study, maps)))
            self._refresh_lp_info()  # the torque at Î_max of the results
            self._sync_stale_overlay()
            notice = rp.stale_text()
            if notice != before:  # derived results left out (efficiency maps until Run Analysis) or back
                rp.set_status(notice, "warn") if notice else rp.set_status(
                    "The results shown belong to the current inputs.", "ok")

    def _keep_shown_derived(self, out: dict) -> dict:
        """``out`` of :meth:`_derived` with the efficiency maps / drive-cycle losses shown now in place of those left
        out as stale: they stay on show, greyed (the stale overlay), until Reset Settings or Run Analysis."""
        shown = self.results_panel.derived_shown or {}
        grey, out = [], dict(out)
        for name, field, needs in ((STALE_EFFMAPS, "effmaps", None), (STALE_CYCLE, "profile_losses", "load_profile")):
            if (name in out.get("stale", ()) and out.get(field) is None and shown.get(field)
                    and (needs is None or out.get(needs) is not None)):
                out[field] = shown[field]
                grey.append(name)
        self._grey_derived = grey
        return out
