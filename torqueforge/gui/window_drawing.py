"""The cross-section and the display settings around it."""

from __future__ import annotations

import math

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from torqueforge.gui.plot_toolbar import PlotCard

from ..dimensions import dimensions, draw_dimensions, region_dims
from ..femm import SUPPORTED_TYPES, model_symmetry
from ..femm.model import (
    FIELD_WOUND_TYPES,
    coil_excitation,
    field_excitation,
    field_side_area,
    mesh_sizes,
    rotor_parts,
    stator_slot_section,
    with_phase_angle,
)
from ..femm.settings import MATERIAL_GROUP_OF, MATERIAL_GROUPS, PM_TYPES
from ..geometry import MACHINE_TYPES, generate_machine
from ..geometry.catalog import SKEW_PARAMS
from ..geometry.shapes import overlap_pairs, regions
from ..plotting import plot_machine
from ..text import title_case_figure
from ..winding import (
    CONNECTIONS,
    fit_parallel_paths,
    line_current_factor,
    parallel_path_options,
    parallel_paths_problem,
    phase_coils,
)
from . import look, theme
from . import window_common as common
from .bh_viewer import BHPanel
from .extension import extensible
from .friction_panel import FrictionView
from .results_panel import ResultsPanel
from .tables import info_table
from .widgets import ColorEditor, Combo, ElidedLabel, IntSpin, LazyCanvas, ParamForm, field_row
from .window_common import (
    EXCITATION_REGIONS,
    FULL,
    SECTOR,
    _on_next_show,
    magnet_size_labels,
    pole_boundary_overreach,
)


class DrawingArea:
    """The cross-section and the display settings around it. A part of ``MainWindow``."""

    def on_theme_changed(self, choice: str) -> None:
        common._settings().setValue("theme", choice)
        # the shown widgets at once, the hidden ones (other pages, the forms of the other rotor designs) while idle
        theme.apply(QApplication.instance(), choice, lazy=True)
        self.refresh_theme()

    @extensible
    def refresh_theme(self) -> None:
        """Re-draw everything whose colours are not covered by the style sheet (plots, HTML)."""
        rc = matplotlib.rcParams
        rp, wp = self.results_panel, self.winding_panel
        rp.field_canvas.finish_render()  # (a frame of the field being rendered: done before its colours change)
        if hasattr(self, "step_bar"):
            self.step_bar.update()
        look.refresh_icons(self)
        for canvas in self.findChildren(FigureCanvasQTAgg):  # every plot of the window (a field shown again keeps its axes)
            if hasattr(canvas, "finish_render"):
                canvas.finish_render()
            fig = canvas.figure
            fig.set_facecolor(rc["figure.facecolor"])
            for ax in fig.axes:  # persistent axes keep the colours they were created with
                ax.set_facecolor(rc["axes.facecolor"])
                for spine in ax.spines.values():
                    spine.set_edgecolor(rc["axes.edgecolor"])
                ax.tick_params(colors=rc["xtick.color"])
                ax.xaxis.label.set_color(rc["axes.labelcolor"])
                ax.yaxis.label.set_color(rc["axes.labelcolor"])
                ax.title.set_color(rc["text.color"])
            if isinstance(canvas, LazyCanvas):
                canvas.recolored = not canvas.isVisible()
            canvas.draw_idle()
        rp.field_view.canvas.draw_idle()
        if hasattr(self, "run_log"):
            self.run_log.refresh_theme()
            for card in self.card_accordion.cards:
                card.refresh_theme()
        self.update_geometry()
        self._update_loss_info()
        self.on_analysis_changed()

        def results():
            rp.refresh_theme()  # the efficiency / loss maps and the graph shown
            if rp.study is not None:
                self._refresh_derived()
            else:
                for fig, canvas in ((rp.graph_fig, rp.graph_canvas), (rp.field_fig, rp.field_canvas)):
                    canvas.draw_idle()

        # what is shown now is redrawn at once, a view out of sight when it is shown next (≈ 0.3 s less, no stutter)
        parts = [(rp, results), (wp, wp._recompute), (self.bh_panel, self.bh_panel.redraw),
                 (self.fw_view, self.fw_view.redraw)]
        if hasattr(self, "lp_view"):
            parts.append((self.lp_view, self.lp_view.refresh_theme))
        for widget, redraw in parts:
            (redraw() if widget.isVisible() else _on_next_show(widget, redraw))

    def _build_display_tab(self) -> QWidget:
        w = QWidget()
        page = QVBoxLayout(w)
        page.setSpacing(6)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(0)
        page.addLayout(form)

        def row(label: str, editor: QWidget) -> None:
            form.addRow(look.RowLabel(label), field_row(editor))

        # light / dark theme
        seg = QWidget()
        seg.setObjectName("segments")
        seg.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        theme_row = QHBoxLayout(seg)
        theme_row.setContentsMargins(1, 1, 1, 1)
        theme_row.setSpacing(0)
        self.theme_buttons = {}
        group = QButtonGroup(w)
        group.setExclusive(True)
        for value, text, sign in (("light", "Light", "sun"), ("dark", "Dark", "moon")):
            b = QPushButton(text)
            b.setObjectName("segment")
            b.setCheckable(True)
            look.set_icon(b, sign)
            b.setToolTip(f"{text} theme")
            b.clicked.connect(lambda _c=False, v=value: self.on_theme_changed(v))
            group.addButton(b)
            self.theme_buttons[value] = b
            theme_row.addWidget(b, 1)
        self.theme_buttons["dark" if theme.current().dark else "light"].setChecked(True)
        row("Theme", seg)
        self.view_mode = Combo()
        self.view_mode.addItems([SECTOR, FULL])
        self.view_mode.currentTextChanged.connect(self.on_view_mode_changed)
        row("View", self.view_mode)
        self.num_poles = IntSpin()
        self.num_poles.setKeyboardTracking(False)
        self.num_poles.valueChanged.connect(self.on_num_poles_changed)
        row("Poles to draw", self.num_poles)
        self.num_slots = IntSpin()
        self.num_slots.setKeyboardTracking(False)
        self.num_slots.valueChanged.connect(self.schedule_update)
        row("Slots to draw", self.num_slots)

        self.rotor_motion = Combo()
        self.rotor_motion.addItem("Rotor Stays in the Modelled Sector (Periodic Continuation)", True)
        self.rotor_motion.addItem("Rotor Turns Out of the Sector (as Rotated)", False)
        self.rotor_motion.set_short(0, "Rotor stays in sector")
        self.rotor_motion.set_short(1, "Rotor turns")
        self.rotor_motion.setToolTip("Field plots of a rotation in a sector model: the rotor drawn periodically "
                                     "continued inside the sector, or turned by its actual angle (it then leaves the "
                                     "stator sector). Display only – the simulation is the same.")
        self.rotor_motion.currentIndexChanged.connect(
            lambda _i: self.results_panel.set_rotor_periodic(bool(self.rotor_motion.currentData())))
        row("Rotation animation", self.rotor_motion)

        shown, sv = look.group("Show", section=True)
        grid = QGridLayout()
        grid.setVerticalSpacing(14)
        sv.setContentsMargins(0, 7, 0, 8)
        sv.addLayout(grid)
        self.checks: dict[str, QCheckBox] = {}
        for i, (key, text, tip, default) in enumerate((
            ("stator", "Stator", "", True),
            ("rotor", "Rotor", "", True),
            ("air", "Air regions", "", True),
            ("shaft", "Shaft", "", True),
            ("legend", "Legend", "The components in their colours below the drawing", True),
            ("grid", "Grid", "", True),
            ("phases", "Phase colors", "The stator coils in the colours of their phases", True),
            ("phase_labels", "Phase labels", "The phases written into the coils", True),
            ("magdir", "Magnetisation", "Arrows of the magnetisation direction", True),
            ("points", "Seed points", "The points that mark the regions of the FEMM model", False),
            ("dims", "Edited dimension", "The dimension of the input hovered or edited", True),
        )):
            cb = QCheckBox(text)
            cb.setChecked(default)
            cb.setToolTip(tip)
            cb.toggled.connect(self.schedule_update)
            self.checks[key] = cb
            grid.addWidget(cb, i // 3, i % 3)
        for col in range(3):
            grid.setColumnStretch(col, 1)
        page.addWidget(shown)
        colors, cv = look.group("Colors", section=True)
        self.colors = ColorEditor()
        self.colors.changed.connect(self.schedule_update)
        colors.add_action(self.colors.preset)
        cv.setContentsMargins(0, 5, 0, 0)
        cv.addWidget(self.colors)
        page.addWidget(colors)
        page.addStretch(1)
        return w

    @extensible
    def _build_right(self) -> QWidget:
        self.main_tabs = QTabWidget()
        self.main_tabs.setObjectName("mainView")
        self.main_tabs.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.main_tabs.tabBar().setObjectName("mainTabs")
        self.main_tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.main_tabs.setUsesScrollButtons(True)
        self.main_tabs.addTab(self._build_cross_section(), "Cross-Section")
        self.main_tabs.addTab(self.winding_panel, "Winding")
        self.bh_panel = BHPanel()
        self.bh_panel.kind_changed.connect(lambda kind: self.bh_panel.set_current(kind, self._current_bh(kind)))
        self.main_tabs.addTab(self.bh_panel, "B–H Curves")
        # the mechanical losses over the speed (Loss Models tab): shown while they are on or asked for
        self.fw_view = FrictionView()
        self.main_tabs.addTab(self.fw_view, "Mechanical Losses")
        self.main_tabs.setTabVisible(self.main_tabs.indexOf(self.fw_view), False)
        self.main_tabs.currentChanged.connect(
            lambda _i: self._update_friction_view() if self.main_tabs.currentWidget() is self.fw_view else None)
        # the load profile (Operating Point tab): shown while it is ticked
        from .load_profile_view import LoadProfileView

        self.lp_view = LoadProfileView()
        self.main_tabs.addTab(self.lp_view, "Load Profile")
        self.main_tabs.setTabVisible(self.main_tabs.indexOf(self.lp_view), False)
        self._lp_view_timer = QTimer(self, singleShot=True, interval=120)  # coalesce rapid edits
        self._lp_view_timer.timeout.connect(self._update_lp_view)
        self.main_tabs.currentChanged.connect(lambda _i: self._schedule_lp_view())
        self.results_panel = ResultsPanel()
        self.results_panel.status_changed.connect(self._log_status)  # (the log under the analyses)
        self.results_panel.run_requested.connect(self.run_femm)
        self.results_panel.reset_requested.connect(self.reset_settings)
        self.results_panel.stop_requested.connect(self.stop_run)
        self.results_panel.gamma_requested.connect(self._set_gamma_from_sweep)
        self._constants_timer = QTimer(self, singleShot=True, interval=300)  # coalesce rapid edits
        self._constants_timer.timeout.connect(self._refresh_constants)
        self.results_panel.cleared.connect(self._constants_timer.start)
        self._constants_dirty = False  # the constants table waits for the Results tab (_refresh_constants)
        self.main_tabs.currentChanged.connect(
            lambda _i: self._constants_dirty and self.main_tabs.currentWidget() is self.results_panel
            and self._refresh_constants())
        self.main_tabs.addTab(self.results_panel, "Results")
        # Export Geometry: in the corner of the tab bar, shown on the drawings of the machine (Cross-Section, 3D Model)
        self.export_geometry_btn = QPushButton("Export…")
        self.export_geometry_btn.setToolTip("Export the machine geometry; the format is asked next (JSON, DXF, …)")
        self.export_geometry_btn.clicked.connect(self.export_geometry)
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(8, 7, 16, 7)
        cl.addWidget(self.export_geometry_btn)
        self.main_tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.main_tabs.currentChanged.connect(self._sync_export_geometry_btn)
        self._sync_export_geometry_btn()
        return self.main_tabs

    def _sync_export_geometry_btn(self, *_) -> None:
        """Export Geometry only on the views of the machine geometry."""
        tabs = self.main_tabs
        self.export_geometry_btn.setVisible(tabs.tabText(tabs.currentIndex()) in ("Cross-Section", "3D Model"))

    def _build_cross_section(self) -> QWidget:
        right = QWidget()
        v = QVBoxLayout(right)
        v.setContentsMargins(20, 10, 20, 20)
        v.setSpacing(8)
        self.status = ElidedLabel("")
        theme.set_kind(self.status, "info")
        v.addWidget(self.status)
        self.metrics = QLabel(right)  # (the key figures: tooltip of the status line)
        self.metrics.hide()

        self.figure = Figure(layout="constrained")
        self.ax = self.figure.add_subplot()
        self.canvas = LazyCanvas(self.figure)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_motion)
        # sector <-> full machine, next to the drawing (same setting as Display › View)
        self.full_toggle = QPushButton()
        self.full_toggle.setCheckable(True)
        self.full_toggle.setObjectName("secondary")
        self.full_toggle.toggled.connect(lambda on: self.view_mode.setCurrentText(FULL if on else SECTOR))
        self.section_card = PlotCard(self.canvas, (self.full_toggle,))
        v.addWidget(self.section_card, 1)
        self._sync_full_toggle()
        return right

    def _sync_full_toggle(self) -> None:
        """Toggle button text/state from the view mode."""
        if not hasattr(self, "full_toggle") or not hasattr(self, "view_mode"):
            return
        full = self.is_full()
        with QSignalBlocker(self.full_toggle):
            self.full_toggle.setChecked(full)
        self.full_toggle.setText("Sector view" if full else "Full machine")
        self.full_toggle.setToolTip("Show a sector (poles/slots as set under Display)" if full
                                    else "Show the full machine (360°)")

    def on_view_mode_changed(self) -> None:
        self._sync_full_toggle()
        if not self.is_full():
            with QSignalBlocker(self.num_poles):
                self.num_poles.setValue(1)
        self._sync_view_controls()
        self.schedule_update()

    def on_num_poles_changed(self) -> None:
        self._sync_view_controls()
        self.schedule_update()

    @extensible
    def on_reset(self) -> None:
        name = MACHINE_TYPES[self.type_id].name
        if not self._ask_discard(
                "Reset Defaults", "resetting the geometry",
                f"Reset every stator and rotor dimension of the {name} to its default value?"
                + ("\n\nThe results of the current machine are discarded." if self.results_panel.study is not None
                   else ""), always=True):
            return
        self.load_defaults()
        self.colors.reset()
        self.update_geometry()

    def schedule_update(self) -> None:
        self._timer.start()

    # ---------------------------------------------------------------- dimension overlay
    def _watch_dimensions(self, form: ParamForm) -> None:
        """Show the dimension of a geometry parameter while its field is hovered or edited."""
        form.hovered.connect(lambda key: self._set_dimension(hover=key))
        form.focused.connect(lambda key: self._set_dimension(focus=key))

    def _set_dimension(self, *, hover: str | None = None, focus: str | None = None) -> None:
        """``hover``: the mouse is on this parameter; "" – it went away, which also ends the dimension of a field that
        merely keeps the keyboard focus. ``focus``: the parameter being edited, shown wherever the mouse is."""
        if hover is not None:
            self._dim_hover = hover
            if not hover:
                self._dim_focus = ""
        if focus is not None:
            self._dim_focus = focus
        self._dim_defer = focus is None  # (hover: the redraw waits for the mouse to rest)
        try:
            self._show_dimension()
        finally:
            self._dim_defer = False

    def _on_canvas_motion(self, _event) -> None:
        """The mouse is on the cross-section: no parameter is hovered any more."""
        if self._dim_hover or self._dim_focus:
            self._set_dimension(hover="")
        if getattr(self, "_frame_hover", "") or getattr(self, "_frame_focus", ""):
            self._set_frame_highlight(hover="")

    @extensible
    def _show_dimension(self, draw: bool = True) -> None:
        """Replace the overlay by the dimension of the hovered (else the focused) parameter. Nothing to do when the
        overlay shown is that one already (every key press of an edited field, the mouse moving within a row): the
        cross-section is not redrawn for it."""
        key = self._dim_hover or self._dim_focus
        if self.frame_view_active():  # the axial section: the active length is one of its dimensions
            if key == "stack_length":
                self._set_frame_highlight(hover=key)
            elif getattr(self, "_frame_hover", "") == "stack_length":
                self._set_frame_highlight(hover="")
            return
        state = (key, id(self.machine), self.checks["dims"].isChecked(), self._dim_epoch)
        if draw and state == self._dim_shown:
            return
        self._dim_shown = state
        for a in self._dim_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):
                pass
        self._dim_artists = []
        if key and self.machine is not None and self.checks["dims"].isChecked():
            xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()  # the overlay must not rescale the view
            group = (next((g for g in MATERIAL_GROUPS if f"group:{g.id}" == key), None)
                     or MATERIAL_GROUP_OF.get(key))
            coils = EXCITATION_REGIONS.get(key)
            if coils is not None:  # current of a winding: its coils
                dims = region_dims(self.machine, *coils)
            elif group is not None:
                dims = region_dims(self.machine, group.regions)  # the component highlighted, no label
            else:
                dims = dimensions(self.machine, key)
            self._dim_artists = draw_dimensions(self.ax, dims)
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        if draw and getattr(self, "_dim_defer", False):
            # the mouse sweeping over a form: one redraw of the cross-section where it rests, not one per row
            timer = getattr(self, "_dim_timer", None)
            if timer is None:
                timer = self._dim_timer = QTimer(self, singleShot=True, interval=90)
                timer.timeout.connect(lambda: self.canvas.draw_idle())
            timer.start()
        elif draw:
            self.canvas.draw_idle()

    # ---------------------------------------------------------------- rendering
    def _set_status(self, text: str, kind: str) -> None:
        self._status_kind = kind  # (ok / warn / error: whether the geometry is valid)
        self.status.setText(text)
        theme.set_kind(self.status, "valid" if kind == "ok" else kind)

    def on_winding_config_selected(self, slots: int, poles: int) -> None:
        fixed = [f"{p} ({n})" for p, n, new in (("slots", self.params()["N_slot"], slots),
                                                ("poles", 2 * self.params()["Zp"], poles))
                 if new != n and self.imported("stator" if p == "slots" else "rotor") is not None]
        if fixed:
            QMessageBox.information(self, "Imported Geometry", f"The imported drawing fixes the {' and '.join(fixed)}"
                                    " – go back to the parametric design (Topology) to change them.")
            self.winding_panel.set_config(self.params()["N_slot"], 2 * self.params()["Zp"])
            return
        self._on_winding_config_selected(slots, poles)

    def _on_winding_config_selected(self, slots: int, poles: int) -> None:
        """Slot/pole combination picked in the winding matrix: apply it to the stator."""
        self.stator_form.set_values({"N_slot": slots, "Zp": poles // 2})
        self.on_stator_changed("Zp")  # resets poles/slots to draw

    def _overlap_status(self, m) -> str:
        """The warning of an invalid geometry: which regions overlap (marked yellow in the cross-section) and the
        input changed last."""
        named = {f"stator {k}": g for k, g in m.stator.items()} | {f"rotor {k}": g for k, g in m.rotor.items()}
        pairs = overlap_pairs(named)
        nice = lambda n: n.replace("_", " ")

        def said(a: str, b: str) -> str:
            if {nice(a), nice(b)} == {"rotor magnets north", "rotor magnets south"}:  # (one name for both)
                return "rotor magnets of opposite polarity (neighbouring poles) overlap"
            return f"{nice(a)} and {nice(b)} overlap"

        mark = lambda cut: [self.ax.fill(*poly.exterior.xy, facecolor="#ffd400", edgecolor="black", alpha=0.9,
                                         zorder=20, lw=0.8) for poly in regions(cut)]
        text = f"Overlap in the {m.name} geometry"
        seen = []
        for a, b, cut in pairs:
            mark(cut)
            if said(a, b) not in seen:
                seen.append(said(a, b))
        if not seen:  # the rotor's own check: a magnet over the boundary of its pole (no other region to overlap)
            over = pole_boundary_overreach(m)
            if over:
                for cut in over:
                    mark(cut)
                web = 2 * float(m.params.get("w_bridge", 0.0) or 0.0)
                hint = magnet_size_labels(self.rotor_form._params.values()) if hasattr(self, "rotor_form") else ""
                seen.append("the rotor magnets reach over the pole boundary"
                            + (f" (incl. the {web:g} mm iron web to the neighbouring pole)" if web else "")
                            + (f" – reduce {hint}" if hint else ""))
        if seen:
            text += ": " + "; ".join(seen[:2]) + " (marked yellow in the cross-section)"
            self.canvas.draw_idle()
        form, key = getattr(self, "_last_geometry_key", (None, ""))
        if form is not None and key in getattr(form, "_params", {}):
            text += f" – last changed: {form._params[key].label}"
        return text

    @extensible
    def update_geometry(self) -> None:
        self._timer.stop()
        self._changed()
        mt = MACHINE_TYPES[self.type_id]
        p = self.params()
        self.length_form.set_values({"stack_length": p["stack_length"]})  # defaults, projects, topology changes
        self.skew_form.set_values({q.key: p.get(q.key, q.default) for q in SKEW_PARAMS})
        self.skew_form.update_visibility(self.skew_form.values())
        self._update_skew_info()
        self._sync_magnet_segments()  # projects, topology changes: segments a multiple of the skew steps
        zp_spin = self.pole_spins[self.type_id]
        with QSignalBlocker(zp_spin):
            zp_spin.setMaximum(int(self.stator_form._params["Zp"].maximum))
            zp_spin.setValue(p["Zp"])
        with QSignalBlocker(self.winding_panel):  # we redraw right here anyway
            self.winding_panel.set_config(p["N_slot"], 2 * p["Zp"])  # no-op if unchanged
        try:
            m = generate_machine(
                self.type_id,
                p,
                full_machine=self.is_full(),
                num_poles=self.num_poles.value(),
                num_slots=self.num_slots.value(),
                winding=self.winding_panel.layout,
            )
        except Exception as e:  # noqa: BLE001 – any invalid input combination is shown, not raised
            self.machine = None  # no stale drawing of the last valid inputs (dimension overlay, export, Run)
            self._geometry_error = str(e)
            self._set_status(f"Error: {e}", "error")
            self.ax.clear()  # nor the drawing and the key figures of the last valid machine
            self._dim_artists = []
            self._dim_epoch += 1
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            import textwrap

            self.ax.text(0.5, 0.5, "No valid geometry:\n" + textwrap.fill(str(e), 60), ha="center", va="center",
                         transform=self.ax.transAxes, color=matplotlib.rcParams["text.color"])
            self.metrics.setText("")
            self.canvas.draw_idle()
            return
        self.machine, self._geometry_error = m, ""

        if self.frame_view_active():  # Geometry › Thermal: the axial section instead of the cross-section
            self.draw_frame_section()
        else:
            self._plot_cross_section(m)
        note, self._fit_note = self._fit_note, ""
        self._update_geometry_status(m, mt, note)

    def _plot_cross_section(self, m) -> None:
        self._frame_drawn = False
        plot_machine(
            m,
            self.ax,
            colors=self.colors.colors,
            show_region_points=self.checks["points"].isChecked(),
            show_air=self.checks["air"].isChecked(),
            show_shaft=self.checks["shaft"].isChecked(),
            show_legend=self.checks["legend"].isChecked(),
            show_grid=self.checks["grid"].isChecked(),
            color_by_phase=self.checks["phases"].isChecked(),
            show_phase_labels=self.checks["phase_labels"].isChecked(),
            show_magnetisation=self.checks["magdir"].isChecked(),
            show_stator=self.checks["stator"].isChecked(),
            show_rotor=self.checks["rotor"].isChecked(),
        )
        self.ax.set_title(m.name)
        self._dim_artists = []  # cleared with the axes
        self._dim_epoch += 1
        self._show_dimension(draw=False)
        title_case_figure(self.figure)
        self.canvas.draw_idle()

    def _update_geometry_status(self, m, mt, note: str) -> None:
        if m.valid:
            self._set_status("✓  Valid geometry" + (f" – {note}" if note else ""), "ok")
        else:
            self._set_status(self._overlap_status(m), "warn")

        sp = m.stator_para["slot_params"]
        yoke = m.params["R_out"] - m.params["R_in"] - m.stator_para["slot_depth"] \
            - m.stator_para.get("slot_depth_outer", 0.0)
        gaps = (f"Air Gaps: {m.params['air_gap']:.2f} / {m.params['air_gap_o']:.2f} mm" if "air_gap_o" in m.params
                else f"Air Gap: {m.params['air_gap']:.2f} mm")
        shape = "Parallel Slot" if sp["slot_type"] == "parallel_slot" else "Parallel Tooth"
        if sp.get("side") == "yokeless":
            shape = f"Yokeless, {m.params['N_slot']} tooth segments"
        if sp.get("imported"):
            shape = "Imported (DXF)"
        try:
            rotor = (f"Rotor imported (DXF), {2 * m.params['Zp']} poles" if m.params.get("rotor_import") is not None
                     else mt.metric(m.params))
        except (KeyError, ValueError, ZeroDivisionError):
            rotor = ""
        self.metrics.setText(
            f"Stator: {shape} (Bs1={sp['B_s1']:.2f}, Bs2={sp['B_s2']:.2f} mm) | Tooth: {sp['tooth_width']:.2f} mm"
            f" | Slot Depth: {m.stator_para['slot_depth']:.2f} mm | Yoke: {yoke:.2f} mm"
            f" | {gaps} | {rotor} | {self.winding_panel.summary()}"
        )
        if m.valid:
            self.status.setToolTip("<p>" + self.metrics.text().replace(" | ", "<br>") + "</p>")
        self.update_femm_info()

    # ---------------------------------------------------------------- FEMM
    def _femm_geom(self) -> dict:
        p = self.params()
        if self.arrangement != "outer":  # inner rotor: its radius at the air gap
            p["r_out"] = MACHINE_TYPES[self.type_id].outer_radius(p)
        return p

    def _fit_parallel_paths(self) -> None:
        """A branch count that cannot share the coils of a phase (after a new slot / pole combination: e.g. a = 3 of
        a 54/6 winding with the 4 coils of 12/10) gives no winding: the largest possible one below it is set, and
        said – nothing is computed with a fractional number of coils per branch."""
        w = self.winding_panel.layout
        if w is None or not hasattr(self, "winding_form"):
            return
        a = int(self.winding_form.values()["parallel_paths"])
        new = fit_parallel_paths(w, a)
        if new != a:
            self.winding_form.set_values({"parallel_paths": new})
            self._parallel_note = (f"a = {a} parallel branches cannot share the {len(phase_coils(w, 0))} coils of a "
                                   f"phase of the {w.slots}/{w.poles} winding – set to a = {new}.")
            if hasattr(self, "status"):
                self._set_status(f"{self.status.text()} – {self._parallel_note}", "warn")

    @extensible
    def update_femm_info(self, *_) -> None:
        """Live summary of winding, excitation (currents, current densities) and FEMM model – no solve."""
        self._fit_parallel_paths()
        self._check_results_current()
        exc, st = self.excitation_values(), self.femm_values()
        self.winding_form.update_visibility(exc | self.winding_form.values() | {"type_id": self.type_id})
        self.excitation_form.update_visibility(exc | {"type_id": self.type_id})
        self.field_form.update_visibility(exc | {"type_id": self.type_id})
        self.limits_form.update_visibility(exc | {"type_id": self.type_id})  # I_f,max: field-wound machines
        self.field_box.setVisible(self.type_id in FIELD_WOUND_TYPES)
        self.magnet_box.setVisible(self.type_id in PM_TYPES)
        self.femm_form.update_visibility(st | {"type_id": self.type_id})
        self._apply_current_drives()
        exc = self.excitation_values()
        if hasattr(self, "analysis_info"):  # field levels (EESM) depend on the machine type
            self.on_analysis_changed()
        if hasattr(self, "loss_info"):  # the resistance estimate depends on geometry and winding
            self._update_loss_info()
        self._update_material_visibility()
        w = self.winding_panel.layout
        # only parallel paths with equal branch voltages are offered
        self.winding_form.set_int_options("parallel_paths", parallel_path_options(w) if w is not None else (1,))
        supported = self.type_id in SUPPORTED_TYPES
        self.femm_run_btn.setEnabled(supported and self._femm_worker is None)
        self.run_big_btn.setEnabled(supported and self._femm_worker is None)
        self.results_panel.run_btn.setEnabled(supported and self._femm_worker is None)
        if w is None:
            msg = "No symmetric three-phase winding for this slot/pole combination."
            self.winding_info.setText(msg)
            self.excitation_info.setText(msg)
            self.excitation_summary.setText(msg)
            self.excitation_summary.setVisible(True)
            self.field_info.setText("")
            self.field_summary.setText("")
            self.femm_info.setText("Pick a valid slot/pole combination (Geometry › Pole/Slot Matrix).")
            return
        try:
            geom = self._femm_geom()
            e = coil_excitation(geom, w, with_phase_angle(exc, w, geom["Zp"], st["rotor_angle"]),
                                type_id=self.type_id)
        except Exception as err:  # noqa: BLE001 – invalid geometry is reported, not raised
            self.winding_panel.set_slot_fill(None, float(exc["cu_fill"]))
            self.winding_info.setText(f"Geometry error: {err}")
            self.excitation_info.setText(f"Geometry error: {err}")
            self.excitation_summary.setText(f"Geometry error: {err}")
            self.excitation_summary.setVisible(True)
            self.field_info.setText("")
            self.field_summary.setText("")
            return
        k_cu = float(exc["cu_fill"])
        slot_area = 2 * e["coil_side_area_mm2"]
        diameter = lambda area: 2 * (area / math.pi) ** 0.5
        a = e["parallel_paths"]
        a_cu = k_cu * slot_area / e["turns_per_slot"]
        n_strands = max(1, int(exc.get("strands", 1)))
        j_cu = e["current_peak"] / a / a_cu
        insulation = (float(exc.get("slot_liner", 0.25)), float(exc.get("wire_enamel", 0.045)))  # (fit check)
        hairpins = self.winding_panel.conductor_shape == "hairpin"
        if hairpins:  # the hairpin size of the table comes from the fit check
            self.winding_panel.fill_problem(stator_slot_section(self.type_id, geom), k_cu,
                                            int(exc["turns_per_coil"]), n_strands, insulation)
        # (no warnings about the slot fill or the layers of the coil span: the Slot Fill view shows the fit)
        shape_note = (f"Round wire drawn and computed: {self.winding_panel.hairpin_reason}."
                      if self.winding_panel.wanted_conductor_shape == "hairpin" and self.winding_panel.hairpin_reason
                      else "")
        warnings = [n for n in (self._parallel_note, parallel_paths_problem(w, a), shape_note) if n]
        winding = [("Stator Winding", [
            ("Layers", "single" if w.single_layer else "double", ""),
            ("Conductors per slot", f"{e['turns_per_slot']:g}", ""),
            ("Coils per phase", f"{e['coils_per_phase']}", ""),
            ("Parallel branches", f"{a} × {e['coils_per_phase'] / a:.3g} coils", ""),
            ("<b>Series turns per phase</b>", f"<b>{e['turns_per_phase']:g}</b>", ""),
            ("Slot area", f"{slot_area:.1f}", "mm²"),
            ("Conductor per turn", f"{a_cu:.2f}", "mm²"),
            ("Hairpin conductor w × h", "{:.2f} × {:.2f}".format(*hp), "mm")
            if hairpins and (hp := self.winding_panel.hairpin_size())
            else ("Equivalent wire diameter", f"{diameter(a_cu):.2f}", "mm"),
            *([("Strands in hand / wire diameter per strand", f"{n_strands} / {diameter(a_cu / n_strands):.2f}", "mm")]
              if n_strands > 1 else []),
        ])]
        conn = exc.get("connection", "star")
        k_line = line_current_factor(conn)
        currents = [("Stator Currents (Peak Values) and Current Density", [
            ("Connection of the Phase Windings", dict(CONNECTIONS)[conn], ""),
            ("Phase (Winding) Current Î (Peak) / per Branch", f"{e['current_peak']:g} / {e['current_peak'] / a:.4g}",
             "A"),
            ("Phase (Winding) Current (rms)", f"{e['current_peak'] / 2**0.5:.4g}", "A"),
            ("Line Current (Peak / rms)" + (" = √3 · phase current" if conn == "delta" else " = phase current"),
             f"{k_line * e['current_peak']:.4g} / {k_line * e['current_peak'] / 2**0.5:.4g}", "A"),
            ("Current density in the conductor Ĵ<sub>Cu</sub> (peak / rms)", f"{j_cu:.2f} / {j_cu / 2**0.5:.2f}",
             "A/mm²"),
            ("Coil-Side Current Density Ĵ (Homogenised, Peak)", f"{e['J_peak']:.2f}"
             + (f" (outer slots {e['J_peak_outer']:.2f})" if "J_peak_outer" in e else ""), "A/mm²"),
            ("Ampere-Turns per Coil Side (Peak)", f"{e['ampere_turns_peak']:.0f}", "A"),
        ])]
        fes = a_fs = None  # (field winding: the coil sides and conductor areas, for the drive-limit details)
        if self.type_id in FIELD_WOUND_TYPES:
            # every field-wound rotor (double rotor: both, in series): coil area, conductor, current density
            sides = [(i, field_side_area(self.type_id, geom, i)) for i in range(len(rotor_parts(self.type_id, geom)))]
            sides = [(i, area) for i, area in sides if area > 0] or [(0, field_side_area(self.type_id, geom))]
            two = len(sides) > 1
            name = lambda i: (f" ({'outer' if i else 'inner'} rotor)" if two else "")
            fes = [(i, field_excitation(exc, area)) for i, area in sides]
            k_f = float(exc["cu_fill_field"])
            n_f, poles = int(exc["field_turns"]), 2 * geom["Zp"]
            a_fs = [(i, k_f * fe["side_area_mm2"] / max(n_f, 1)) for i, fe in fes]
            j_fs = [(i, float(exc["field_current"]) / a_f if a_f > 0 else 0.0) for i, a_f in a_fs]
            series = f"× {poles} poles" + (f" × {len(sides)} rotors" if two else "")
            winding.append(("Field Winding" + (" (both rotors in series)" if two else ""), [
                ("Turns per pole N<sub>f</sub>", f"{n_f}", ""),
                (f"<b>Turns in series</b> ({series})", f"<b>{n_f * poles * len(sides)}</b>", ""),
                *((f"Coil Area per Pole Side{name(i)}", f"{fe['side_area_mm2']:.1f}", "mm²") for i, fe in fes),
                *((f"Conductor / Wire Diameter{name(i)}", f"{a_f:.2f} / {diameter(a_f):.2f}", "mm² / mm")
                  for i, a_f in a_fs),
            ]))
            field_rows = [("Field Current (DC) and Current Density", [
                ("Field current I<sub>f</sub>", f"{float(exc['field_current']):g}", "A"),
                *((f"Current density in the field conductor J<sub>f,Cu</sub>{name(i)}", f"{j_f:.2f}", "A/mm²")
                  for i, j_f in j_fs),
                *((f"Ampere-Turns per Pole{name(i)}", f"{fe['ampere_turns_per_pole']:.0f}", "A") for i, fe in fes),
                *((f"Current Density Homogenised over the Coil{name(i)}", f"{fe['J']:.2f}", "A/mm²")
                  for i, fe in fes),
            ])]
            j_f = max(j for _i, j in j_fs)  # (the summary of one rotor)
            r_f = self._copper().get("R_f")
            if r_f is not None and math.isfinite(r_f):  # DC field voltage (steady state, all poles in series)
                temp = self.loss_values()["cu_temp_field"]
                field_rows.append(("Field Winding Voltage (DC)", [
                    ((f"Field resistance R<sub>f</sub> (all poles{' of both rotors' if two else ''} in series, "
                      f"{temp:g} °C)"), f"{r_f:.4g}", "Ω"),
                    ("<b>Field voltage U<sub>f</sub> = R<sub>f</sub>·I<sub>f</sub></b>",
                     f"<b>{r_f * float(exc['field_current']):.4g}</b>", "V"),
                    ("Field power P<sub>f</sub> = R<sub>f</sub>·I<sub>f</sub>²",
                     f"{r_f * float(exc['field_current']) ** 2:.4g}", "W"),
                ]))
            self.field_info.setText(info_table(field_rows))
            parts = ([f"J<sub>f,Cu</sub> = {' / '.join(f'{j:.2f}' for _i, j in j_fs)} A/mm² (inner / outer rotor)"]
                     if two else [f"J<sub>f,Cu</sub> = {j_f:.2f} A/mm²"])
            parts.append(f"{' / '.join(f'{f['ampere_turns_per_pole']:.0f}' for _i, f in fes)} A-turns per pole")
            if r_f is not None and math.isfinite(r_f):
                i_f = float(exc["field_current"])
                parts += [f"R<sub>f</sub> = {r_f:.3g} Ω", f"<b>U<sub>f</sub> = {r_f * i_f:.3g} V</b>",
                          f"P<sub>f</sub> = {r_f * i_f ** 2:.3g} W"]
            self.field_summary.setText(" · ".join(parts))
        self.winding_info.setText(info_table(winding, warnings))
        self.excitation_info.setText(info_table(currents))
        self._limits_args = (e, exc, a, a_cu, conn, k_line, k_cu, fes, a_fs)
        self._set_limits_details(*self._limits_args)
        i_pk = e["current_peak"]
        line = (f" · line current {k_line * i_pk / 2 ** 0.5:.4g} A rms (delta)" if conn == "delta" else "")
        self.excitation_summary.setText(f"Î = {i_pk:g} A peak = <b>{i_pk / 2 ** 0.5:.4g} A rms</b> · Ĵ<sub>Cu</sub> = "
                                        f"{j_cu:.2f} A/mm² peak ({j_cu / 2 ** 0.5:.2f} rms){line}")
        self.excitation_summary.setVisible(False)  # (the values: "Details")
        self._update_limits_info()
        self.winding_panel.set_connection(int(exc["turns_per_coil"]), int(exc["parallel_paths"]), conn)
        self.winding_panel.set_slot_fill(stator_slot_section(self.type_id, geom), k_cu, int(exc.get("strands", 1)),
                                         insulation)

        sym = model_symmetry(geom["N_slot"], 2 * geom["Zp"], st["extent"] == "full", MACHINE_TYPES[self.type_id].antiperiodic)
        rows, problem = [("Sector", sym.description.split(" (")[0].replace(" sector", ""), "")], []
        if st["mesh"] != "femm_auto":
            try:
                ms = mesh_sizes(geom, st["mesh"], self.type_id)
                rows += [(f"Mesh {name}", f"{ms[key]:.2f}", "mm") for name, key in (
                    ("air gap", "gap"), ("magnet", "magnet"), ("iron", "iron"), ("coil", "coil"))]
            except ValueError as err:  # invalid geometry (e.g. no air gap): shown, not raised
                problem = [f"Geometry error: {err}"]
        else:
            rows.append(("Mesh", "sizes chosen by FEMM", ""))
        self.femm_info.setText(info_table([("Model", rows)], problem))
        self.femm_info.setToolTip(f"<p>{sym.description}. Rotor and stator are coupled by an air-gap element: torque "
                                  "comes from the gap field and the rotor position is applied without remeshing.</p>")
