"""Field pictures and plots for the page: the desktop's result panel (``gui.results_panel``, unchanged) decides which views
and graphs there are and prepares their data; the page draws the fields itself (WebGL), the graphs come as pictures."""
import io
import math

import numpy as np

import qt_stub
from qt_stub import Combo, Nothing, Value

_mod = None  # gui.results_panel, imported when a picture is first asked for


class _Ax:
    """Takes down what a view adds to its field (``FieldData.decorate``)."""

    def __init__(self):
        self.lines, self.marks = [], []

    def add_collection(self, c):
        self.lines += [np.asarray(s, float) for s in c.get_segments()]

    def plot(self, x, y, *_a, label="", **_k):
        if np.ndim(x) == 0:
            self.marks.append({"x": float(x), "y": float(y), "text": label})

    def annotate(self, text, xy, **_k):
        for m in self.marks:  # (the mark it belongs to)
            if (m["x"], m["y"]) == (float(xy[0]), float(xy[1])) and not m["text"]:
                m["text"] = text
                return
        self.marks.append({"x": float(xy[0]), "y": float(xy[1]), "text": text})

    def legend(self, *_a, **_k):
        pass


def _panel_class():
    global _mod
    qt_stub.install()
    from torqueforge.gui import results_panel as rp

    _mod = rp
    rp.fit_popup = lambda *_a: None
    rp.QSignalBlocker = Nothing

    class Panel(rp.ResultsPanel):
        def __init__(self):
            for n in ("view_combo", "quantity_combo", "point_combo", "slice_combo", "field_combo", "sim_level_combo",
                      "sim_flux_combo", "sim_pos_combo"):
                setattr(self, n, Combo())
            for n in ("slider", "play_btn", "pos_label", "iron_mech_btn", "limit_check", "ts_profile_check",
                      "eff_profile_check"):
                setattr(self, n, Value(0))
            self.outline_check = Value(True)
            self.extent_buttons = [Value(True), Value(False)]
            for n in ("tabs", "eff_tabs", "_slider_timer", "_timer", "field_view", "export_btn", "xlsx_btn", "fig_btn",
                      "all_btn", "open_btn", "graph_fig"):
                setattr(self, n, Nothing())
            self.stack_editor = type("Rows", (), {"rows": None, "axes": None, "quantities": {}})()
            self.study = self.type_id = self.fd = self.demag = self.thermal = None
            self.rotor_periodic, self.full = True, False
            self.machine = self.field_resistance = self.losses = self.torque_speed = self.mech = None
            self.effmaps, self.profile, self.profile_result, self.message = {}, None, None, ""
            self._view_choice, self._point_choice, self._slice_choice, self._demag_views = {}, {}, None, {}
            self._demag_quantity, self._base_views, self._views_all, self._stack_rows = "demag_ratio", [], [], None
            self._graph_tabs, self._demag_index, self._field_index, self._eff_index = {}, 0, 0, 0
            self._graphs_all, self._graph_opts, self._eff_choice = [], {}, {}
            self._ranges, self._sim_src, self.sim_tables, self.sim_mirror, self.sim_refine = {}, None, None, True, (4, 4)

        # what the desktop shows in widgets is kept here instead
        def _show_fd(self, fd):
            self.fd, self.message = fd, ""

        def _show_none(self, message=""):
            self.fd, self.message = None, message or "No field for this view."

        def _full(self):
            return self.full

        def _fill_view_combo(self):
            self.view_combo.clear()
            self.view_combo.addItems(self._views_all)

        def _nothing(self, *_a, **_k):
            pass

        _fill_table = _show_stale = _fill_efficiency = _show_graph_list = _nothing

    return Panel


_panel = _shown = None


def show(results, inputs=None):
    """The panel with ``results`` (``engine.results.Results``)."""
    global _panel, _shown
    if _panel is None:
        _panel = _panel_class()()
    if _shown is not results:
        r = results
        ana = (inputs or {}).get("analyses", {})
        _panel.sim_mirror = bool(ana.get("sim_mirror", True))
        _panel.sim_refine = (int(ana.get("sim_refine", 4)), int(ana.get("sim_refine_th", 4)))
        _panel.show_study(r.study, r.type_id, {
            "losses": r.iron_losses, "torque_speed": r.torque_speed, "effmaps": r.efficiency_maps,
            "mechanics": r.mechanics, "demag": r.demagnetization, "load_profile": r.load_profile,
            "profile_losses": r.profile_losses, "machine": r.machine, "copper": r.copper, "thermal": r.thermal,
            "notes": r.notes, "stale": r.stale})
        _shown = results
    return _panel


def _items(combo):
    return [combo.itemText(i) for i in range(combo.count())] if combo.shown else []


def _pack(arrays: dict) -> tuple[dict, bytes]:
    """Arrays one after another (each on a multiple of 4 bytes) and where they are."""
    where, out, at = {}, [], 0
    for k, (a, kind) in arrays.items():
        b = np.ascontiguousarray(a, dtype=kind).tobytes()
        where[k] = [at, a.size, kind]
        b += b"\0" * (-len(b) % 4)
        out.append(b)
        at += len(b)
    return where, b"".join(out)


def _segments(lines, deg=0.0):
    if not len(lines):
        return np.zeros((0, 4))
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    seg = np.vstack([np.hstack([ln[:-1], ln[1:]]) for ln in (np.asarray(x, float) for x in lines) if len(ln) > 1])
    return (seg.reshape(-1, 2) @ np.array([[c, s], [-s, c]])).reshape(-1, 4) if deg else seg


def views(p) -> list[str]:
    return list(p._views_all)


def field(p, view=None, quantity=None, point=0, position=0, slice=None, full=False) -> tuple[dict, bytes]:
    """One field picture: what the page needs to draw it and its choices, and the arrays."""
    if not p._views_all:
        return {"views": [], "message": "No field pictures in these results."}, b""
    p.view_combo.setCurrentText(view if view in p._views_all else p._views_all[0])
    view = p.view_combo.currentText()
    p.full = bool(full)
    p._point_choice[view] = point or 0
    p.point_combo.setCurrentIndex(point or 0)
    p._slice_choice = slice
    if slice is not None:
        p.slice_combo.setCurrentIndex(slice)
    p.slider.setValue(int(position or 0))
    if view in p._demag_views and quantity:
        p._demag_quantity = quantity
    p.pos_label.setText("")
    q = p.quantity_combo
    for _ in range(2):  # (the quantities of a view are known once it was drawn)
        q.setCurrentIndex(next((i for i, (_t, d) in enumerate(q.items) if d == quantity), max(q.k, 0)))
        p._draw_field_view()
        if quantity is None or q.currentData() == quantity or all(d != quantity for _t, d in q.items):
            break
    out = {"views": views(p), "view": view, "quantities": [[d, t] for t, d in q.items] if q.shown else [],
           "quantity": q.currentData(), "points": _items(p.point_combo), "point": p.point_combo.currentIndex(),
           "slices": _items(p.slice_combo), "slice": p.slice_combo.currentIndex(),
           "positions": p.slider.top + 1 if p.slider.shown and p.pos_label.shown else 0, "position": p.slider.value(),
           "positionText": p.pos_label.text(), "sector": any(b.shown for b in p.extent_buttons), "message": p.message}
    fd = p.fd
    if fd is None:
        return out, b""
    v = np.asarray(fd.values, float)
    ok = v[np.isfinite(v)]
    lo, hi = fd.auto_range or ((float(ok.min()), float(ok.max())) if len(ok) else (0.0, 1.0))
    d0, d1 = fd.data_range or ((float(ok.min()), float(ok.max())) if len(ok) else (lo, hi))
    ax = _Ax()
    if fd.decorate:
        fd.decorate(ax)
    rotor, stator = fd.outlines or ([], [])
    lines = np.vstack([_segments(rotor, fd.rotor_angle_deg), _segments(stator), _segments(ax.lines)])
    if fd.regions is not None:
        names, region = np.unique(np.asarray(fd.regions).astype(str), return_inverse=True)
        names = [str(n) for n in names]
    elif fd.groups is not None:
        from torqueforge.gui.field_view import GROUP_NAMES
        ids, region = np.unique(np.asarray(fd.groups, int), return_inverse=True)
        names = [GROUP_NAMES.get(int(i), "") for i in ids]
    else:
        names, region = [""], np.zeros(len(v), int)
    arrays = {"nodes": (np.asarray(fd.nodes, float).ravel(), "<f4"), "elements": (np.asarray(fd.elements).ravel(), "<u4"),
              "values": (v, "<f4"), "region": (region, "<u2"), "lines": (lines.ravel(), "<f4")}
    if fd.a_nodes is not None:
        arrays["a"] = (np.asarray(fd.a_nodes, float), "<f4")
    extra = []
    for i, (name, (x, unit)) in enumerate(fd.extra.items()):
        arrays[f"extra{i}"] = (np.asarray(x, float), "<f4")
        extra.append([name, unit])
    from matplotlib import colormaps
    cmap = (np.asarray(colormaps[fd.cmap](np.linspace(0, 1, 256)))[:, :3] * 255).round().astype(np.uint8)
    arrays["cmap"] = (cmap.ravel(), "u1")
    nodes = np.asarray(fd.nodes, float)
    if fd.extent:
        (x0, x1), (y0, y1) = fd.extent
    elif fd.clip_deg:
        r, t = float(np.hypot(*nodes.T).max()), np.radians([*np.arange(0.0, fd.clip_deg, 1.0), fd.clip_deg])
        x0, x1, y0, y1 = (float(f(v)) for v in (np.r_[0, r * np.cos(t)], np.r_[0, r * np.sin(t)]) for f in (np.min, np.max))
    else:
        (x0, y0), (x1, y1) = nodes.min(axis=0), nodes.max(axis=0)
    where, data = _pack(arrays)
    return out | {"title": fd.title, "label": fd.label, "unit": fd.unit, "key": fd.key, "auto": [lo, hi],
                  "data": [min(d0, lo), max(d1, hi)], "over": fd.over_color, "none": fd.nan_color,
                  "outline": fd.outline_color, "clip": fd.clip_deg, "aMax": fd.a_max, "names": names, "extra": extra,
                  "marks": ax.marks, "bounds": [float(x0), float(y0), float(x1), float(y1)], "arrays": where}, data


# ------------------------------------------------------------------------------------------------ graphs as pictures
def _efficiency(p) -> list:
    """The maps of the Efficiency tab: (name, draw)."""
    plots, out = _mod.plots, []
    for em in p.effmaps.values():
        for key, text in em.quantities().items():
            text = text[0] if isinstance(text, tuple | list) else text
            out.append((f"Efficiency: {em.label} – {text}",
                        lambda fig, em=em, key=key: plots.plot_efficiency_map(fig, em, key, "torque", p.profile, p.profile_result)))
    return out


def _winding(session) -> list:
    """The pictures of the winding of the current inputs."""
    from torqueforge import winding_plots as wp

    w = session.winding
    if w is None:
        return []
    return [("Winding: stator", lambda fig: wp.plot_stator_winding(fig.add_subplot(), w)),
            ("Winding: winding diagram", lambda fig: wp.plot_winding_diagram(fig.add_subplot(), w)),
            ("Winding: slot layout", lambda fig: wp.plot_slot_layout(fig.add_subplot(), w)),
            ("Winding: phasors", lambda fig: wp.plot_phasors(fig.add_subplot(), w))]


def graphs(p) -> list[tuple[str, object]]:
    from torqueforge.text import title_case

    ranged = {n for n, o in p._graph_opts.items() if "crange" in o}
    return [(n, (lambda fig, d=d: d(fig, None)) if n in ranged else d) for n, d in p._graphs_all] + [
        (title_case(n), d) for n, d in _efficiency(p)]


def picture(draw, width: float, height: float, dpi: float, light: bool, kind="png") -> bytes:
    """The graph as a picture of ``width`` × ``height`` CSS pixels, in the colours of the page."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from torqueforge.gui import theme

    t = theme.LIGHT if light else theme.DARK
    rc = theme.matplotlib_rc(t)
    ground = "#FFFFFF" if light else "#141A26"
    rc |= {"figure.facecolor": ground, "axes.facecolor": ground, "savefig.facecolor": ground, "svg.fonttype": "path"}
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(width / 100, height / 100), dpi=100, layout="constrained")
        FigureCanvasAgg(fig)
        draw(fig)
        for title in [fig._suptitle, *(ax.title for ax in fig.axes)]:  # (the page may be narrower than the program's window)
            if title is not None:
                title.set_wrap(True)
        out = io.BytesIO()
        fig.savefig(out, format=kind, dpi=100 * dpi)
    return out.getvalue()
