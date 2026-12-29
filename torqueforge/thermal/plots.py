"""Views of the thermal results (matplotlib figures)."""

from __future__ import annotations

import math

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from .analysis import FIELD_GROUPS, MAGNET_GROUPS, WINDING_GROUPS
from .section_fe import REGION_LABELS

CMAP = "inferno"
# node groups as shown (in the order of the bars / the schematic)
GROUP_LABELS = {"winding": "Winding (slot)", "end winding": "End winding", "field": "Field winding (slot)",
                "field end winding": "Field end winding", "stator_teeth": "Stator teeth", "stator_yoke": "Stator yoke",
                "wedge": "Slot wedge", "rotor_iron": "Rotor iron", "magnets": "Magnets", "sleeve": "Sleeve",
                "separator": "Pole separator", "shaft": "Shaft", "bearing": "Bearings", "housing": "Housing",
                "end space": "End-space air", "coolant": "Coolant"}


def _text_color():
    return matplotlib.rcParams["text.color"]


def _message(fig: Figure, text: str) -> None:
    ax = fig.add_subplot()
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, wrap=True)
    ax.set_axis_off()


def _no_point(th, else_text: str) -> str:
    """Why there are no temperatures at the operating point."""
    why = getattr(th, "runaway", "")
    return why[:1].upper() + why[1:] if why else else_text


def _group_stats(temps: dict, groups: dict) -> dict:
    out: dict[str, list[float]] = {}
    for n, t in temps.items():
        g = groups.get(n)
        if g in GROUP_LABELS:
            out.setdefault(g, []).append(t)
    return {g: (float(np.mean(v)), float(np.max(v))) for g, v in out.items()}


TEMPERATURE_MAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "temperature", ("#2F7FD0", "#6FB08A", "#E0BC3C", "#EE8527", "#D23B2B", "#7A1414"))


def plot_point_temperatures(fig: Figure, th) -> None:
    """Mean and maximum temperature of every part at the operating point, the limits as lines."""
    op = th.point
    if op is None:
        _message(fig, _no_point(th, "No thermal operating point – it needs the losses of the single operating point "
                                    "(rotation over a full period)."))
        return
    stats = _group_stats(op.temps, op.groups)
    hs = op.hotspots or {}
    keys = [g for g in GROUP_LABELS if g in stats]
    ax = fig.add_subplot()
    y = np.arange(len(keys))[::-1]
    mean = np.array([stats[k][0] for k in keys])
    top = np.array([max(stats[k][1], hs.get(k, -1e9)) for k in keys])
    lim = th.limits
    end = 1.08 * max(float(top.max()), max((v for k, v in lim.items() if k in ("winding", "magnets")), default=0.0))
    colors = TEMPERATURE_MAP(np.clip(mean / end, 0.0, 1.0))
    ax.barh(y, top, color=colors, alpha=0.4, height=0.72)
    ax.barh(y, mean, color=colors, height=0.72)
    ax.bar(0, 0, color="C7", alpha=0.35, label="hottest point")
    ax.bar(0, 0, color="C7", label="mean")
    # the scale of the colours on the axis
    ax.imshow(np.linspace(0, 1, 256)[None], extent=(0.0, end, -0.86, -0.72), aspect="auto", cmap=TEMPERATURE_MAP,
              zorder=5, interpolation="bilinear")
    ax.set_xlim(0.0, end)
    ax.set_ylim(-0.86, len(keys) - 0.4)
    for yi, m, t in zip(y, mean, top, strict=True):
        ax.text(t, yi, f"  {t:.0f} °C", va="center", fontsize=8, color=_text_color())
    ax.set_yticks(y, [GROUP_LABELS[k] for k in keys])
    for key, col in (("winding", "C3"), ("magnets", _text_color()), ("field", "#B45309")):
        groups = {"winding": WINDING_GROUPS, "magnets": MAGNET_GROUPS, "field": FIELD_GROUPS}[key]
        if any(k in groups for k in keys):
            ax.axvline(lim[key], color=col, ls="--", lw=1.2, label=f"limit {key}: {lim[key]:.0f} °C")
    ax.set_xlabel("Temperature [°C]")
    ax.set_title(f"Operating point: {op.speed_rpm:.0f} rpm, losses {sum(v for k, v in op.losses.items() if k != 'ok'):.0f} W"
                 f" ({th.model})", fontsize=10)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()


def section_field_missing(th) -> str:
    """Why the thermal result has no FE temperature field of the cross-section ("" it has one)."""
    if th is None:
        return "Run the thermal analysis first (Analyses › Thermal)."
    op, sec = th.point, th.section
    if op is None and getattr(th, "runaway", ""):
        return _no_point(th, "")
    if op is None:
        return ("The temperature field needs the thermal operating point: tick it in the Thermal card, with the "
                "rotation (Analyses › Rotation, full period) for its losses.")
    if sec is None or not getattr(sec, "nodes", np.zeros(0)).size or op.section_temps is None:
        ana = getattr(getattr(th, "setup", None), "ana", None) or {}
        if ana.get("th_model", "hybrid") not in ("hybrid", "conductors"):
            return ("The temperature field needs the FE cross-section: Thermal › Cross-section \"FE (FEMM mesh) + "
                    "network (hybrid)\" – the analytic network has region means only.")
        return ("The FE cross-section has not been solved yet (the thermal model uses the analytic network until "
                "then): Run Analysis solves it.")
    return ""


def plot_section_temperatures(fig: Figure, th) -> None:
    """Temperature field of the cross-section (FE) in the hottest axial slice at the operating point."""
    op, sec = th.point, th.section
    why = section_field_missing(th)
    if why:
        _message(fig, why)
        return
    ax = fig.add_subplot()
    xy = np.asarray(sec.nodes, float)
    tri = Triangulation(xy[:, 0], xy[:, 1], np.asarray(sec.tri))
    t = np.asarray(op.section_temps, float)
    pc = ax.tripcolor(tri, t, shading="gouraud", cmap=CMAP)
    cb = fig.colorbar(pc, ax=ax, shrink=0.85)
    cb.set_label("Temperature [°C]")
    for r, v in (op.hotspots or {}).items():
        k = sec.roles.index(r) if r in sec.roles else -1
        if k < 0:
            continue
        sel = sec.tri[sec.elem_region == k]
        if sel.size:
            i = sel.ravel()[np.argmax(t[sel.ravel()])]
            ax.plot(*xy[i], "x", color="white", ms=6)
            ax.annotate(f"{REGION_LABELS.get(r, r)} {v:.0f} °C", xy[i], color="white", fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_axis_off()
    n_sl = op.info.get("slices", 1)
    ax.set_title(f"Cross-section, slice {op.slice_hot + 1}/{n_sl} (hottest winding)", fontsize=10)
    fig.tight_layout()


def plot_s1(fig: Figure, th) -> None:
    s1 = th.s1
    if s1 is None:
        _message(fig, "The S1 continuous torque needs the efficiency map.")
        return
    ax = fig.add_subplot()
    ax.plot(s1["speed"], s1["envelope"], color=_text_color(), lw=1.2, ls="--", label="peak torque (envelope)")
    ax.plot(s1["speed"], s1["torque"], color="C3", lw=2.2, label="S1 continuous torque (thermal)")
    ax.set_xlabel("Speed [rpm]")
    ax.set_ylabel("Torque [Nm]")
    ax2 = ax.twinx()
    ax2.plot(s1["speed"], s1["power"], color="C0", lw=1.2, label="S1 power")
    ax2.set_ylabel("S1 power [kW]", color="C0")
    # what limits it (shading per speed)
    lims = list(s1["limit"])
    for i, txt in enumerate(lims):
        if txt.startswith("magnets"):
            ax.axvspan(s1["speed"][i] - 0.5 * (s1["speed"][1] - s1["speed"][0]),
                       s1["speed"][i] + 0.5 * (s1["speed"][1] - s1["speed"][0]), color="C4", alpha=0.07, lw=0)
    ax.plot([], [], color="C4", alpha=0.3, lw=6, label="limited by the magnets")
    ax.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    lines = ax.get_legend_handles_labels()
    l2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + l2[0], lines[1] + l2[1], fontsize=9, loc="upper right")
    ax.set_title("Continuous torque (S1): steady temperatures within every limit "
                 f"(winding {th.limits['winding']:.0f} °C, magnets {th.limits['magnets']:.0f} °C)", fontsize=9)
    fig.tight_layout()


def plot_peak(fig: Figure, th) -> None:
    pk = th.peak
    if pk is None:
        _message(fig, "The peak-torque duration needs the efficiency map.")
        return
    ax = fig.add_subplot()
    for key, col, lab in (("t_cold", "C0", "from cold (initial temperature)"),
                          ("t_hot", "C3", "from hot (steady at S1)")):
        t = np.asarray(pk[key], float)
        ok = np.isfinite(t)
        ax.plot(np.where(ok, t, np.nan), pk["torque"], "o-", color=col, label=lab)
    ax.axhline(pk["s1"], color=_text_color(), ls=":", lw=1, label=f"S1: {pk['s1']:.0f} Nm")
    ax.axhline(pk["envelope"], color=_text_color(), ls="--", lw=1, label=f"peak: {pk['envelope']:.0f} Nm")
    ax.set_xscale("log")
    ax.set_xlabel("Duration until the first temperature limit [s]")
    ax.set_ylabel("Torque [Nm]")
    ax.set_title(f"Peak-torque duration at {pk['speed']:.0f} rpm", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    fig.tight_layout()


def plot_cycle(fig: Figure, th) -> None:
    c = th.cycle
    if c is None:
        _message(fig, "The thermal load profile needs the drive-cycle losses (Analyses › Drive-cycle losses).")
        return
    ax = fig.add_subplot()
    t = np.asarray(c["time"], float)
    for key, col, lab in (("winding", "C3", "winding (hottest node)"), ("field", "#B45309", "field winding"),
                          ("magnet", "C4", "magnets"), ("rotor", "#64748B", "rotor iron"),
                          ("housing", "#0D9488", "housing"), ("coolant", "C0", "coolant")):
        v = c.get(key)
        if v is not None:
            ax.plot(t, v, color=col, lw=1.6 if key in ("winding", "magnet") else 1.1, label=lab)
    lim = c["limits"]
    ax.axhline(lim["winding"], color="C3", ls="--", lw=1, label=f"winding limit {lim['winding']:.0f} °C")
    if c.get("magnet") is not None:
        ax.axhline(lim["magnets"], color="C4", ls="--", lw=1, label=f"magnet limit {lim['magnets']:.0f} °C")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Temperature [°C]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    r = c.get("reserve")
    if r is not None:
        ax2 = ax.twinx()
        rr = np.where(np.isfinite(r), r, np.nan)
        ax2.plot(t, rr, color="C1", lw=1, label="demagnetisation reserve I_crit/|i|")
        ax2.axhline(1.0, color="C1", ls=":", lw=1)
        ax2.set_ylabel("I_crit(T_magnet) / |i|", color="C1")
        ax2.set_ylim(0, max(3.0, float(np.nanmin(rr)) * 1.2 if np.isfinite(rr).any() else 3.0))
    ax.set_title("Temperatures along the load profile", fontsize=10)
    fig.tight_layout()


SECTION = "section"
PORT_LABELS = {"stator_back": "Stator outer surface", "stator_gap": "Bore surface", "rotor_gap": "Rotor surface",
               "rotor_back": "Rotor inner surface"}


# colours by the kind of part (network and detail view); arrows in a darker shade of their source
C_COPPER, C_IRON, C_MAGNET, C_OTHER, C_FRAME, C_AIR, C_COOL, C_AMB = ("#F59E0B", "#94A3B8", "#4ADE80", "#C4B5FD",
                                                                     "#CBD5E1", "#BAE6FD", "#60A5FA", "#E2E8F0")
KIND_COLOR = {"winding": C_COPPER, "end winding": C_COPPER, "field": C_COPPER, "field end winding": C_COPPER,
              "stator_yoke": C_IRON, "stator_teeth": C_IRON, "rotor_iron": C_IRON, "yoke_teeth": C_IRON,
              "magnets": C_MAGNET, "wedge": C_OTHER, "sleeve": C_OTHER, "sleeve_face": C_OTHER,
              "separator": C_OTHER, "housing": C_FRAME, "shaft": C_FRAME, "bearing": C_FRAME, "end space": C_AIR,
              "stator_back": C_AIR, "stator_gap": C_AIR, "rotor_gap": C_AIR, "rotor_back": C_AIR,
              "slot_air": C_AIR, "rotor_air": C_AIR, "coolant": C_COOL, "oil": C_COOL, "shaft coolant": C_COOL,
              "ambient": C_AMB, "ambient_r": C_AMB, SECTION: "#64748B"}
ARROW_COLOR = {C_COPPER: "#D97706", C_IRON: "#64748B", C_MAGNET: "#16A34A", C_OTHER: "#7C3AED",
               C_FRAME: "#6B7280", C_AIR: "#0EA5E9", C_COOL: "#2563EB", C_AMB: "#94A3B8", "#64748B": "#475569"}
LEGEND_ITEMS = [("Copper", C_COPPER), ("Iron", C_IRON), ("Magnets", C_MAGNET), ("Wedge, sleeve, separator", C_OTHER),
                ("Frame, shaft, bearings", C_FRAME), ("Air, surfaces", C_AIR), ("Coolant", C_COOL)]


def _part(net, name: str) -> str:
    """The part a node belongs to: its group; a port (surface) by its name; an internal node (axial T-element centres,
    the ends of a region) as the region it belongs to."""
    g = net.groups.get(name, name)
    if g == "boundary":  # fixed temperatures: the ambient, the coolant inlets
        return name
    if g == "port":
        return name.split(".")[0]
    if g == "internal":
        base = name.split(".")[0]
        return {"end_winding": "end winding", "field_end": "field end winding"}.get(base, base)
    if g == "coolant":  # the water jacket, the oil spray and the hollow-shaft coolant apart
        return "oil" if name.startswith("oil") else "shaft coolant" if name.startswith("shaft coolant") else g
    return g


def group_flows(net, temps: dict) -> dict[tuple[str, str], float]:
    """Heat flows between the parts [W], positive from the first to the second of the key. Links as they are; the
    cross-section (FE or analytic blocks) as one part ``SECTION``: the net heat every region gives into it and every
    surface (port) takes out of it (exact; inside the section the paths are those of the temperature field).
    Internal nodes of the analytic blocks are eliminated first."""
    out: dict[tuple[str, str], float] = {}

    def add(a, b, q):
        if a == b or q == 0:
            return
        key = (a, b) if a < b else (b, a)
        out[key] = out.get(key, 0.0) + (q if a < b else -q)

    for a, b, g, _ in net.links:
        add(_part(net, a), _part(net, b), g * (temps[a] - temps[b]))
    if net.blocks:
        names = list(dict.fromkeys(n for nm, _, _ in net.blocks for n in nm))
        idx = {n: i for i, n in enumerate(names)}
        big = np.zeros((len(names), len(names)))
        for nm, g, _ in net.blocks:
            ii = [idx[n] for n in nm]
            big[np.ix_(ii, ii)] += g
        inner = np.array([net.groups.get(n) == "internal" for n in names])
        # internal nodes: no heat of their own – eliminated exactly
        if inner.any():
            keep = ~inner
            gi = big[np.ix_(inner, inner)]
            big = big[np.ix_(keep, keep)] - big[np.ix_(keep, inner)] @ np.linalg.solve(gi, big[np.ix_(inner, keep)])
            names = [n for n, k in zip(names, keep, strict=True) if k]
        t = np.array([temps[n] for n in names])
        q = big @ t  # heat out of every node into the section (net, exact)
        for n, qi in zip(names, q, strict=True):
            add(_part(net, n), SECTION, qi)
    return out


def plot_network(fig: Figure, th, solver=None) -> None:
    """The thermal network by parts: mean temperatures and the heat flowing between them at the operating point.

    A schematic in columns, so that the flows run straight and do not cross: the end space (a bar on the left, every
    end face and end winding gives into it), the parts of the cross-section in radial order (stator above, rotor
    below), the cross-section itself (a bar: the net heat of every region into it, of every surface out of it), its
    surfaces, then where their heat goes (housing, air gap, shaft) and the boundaries (coolant, ambient, bearings).
    Housing and shaft reach the end-space air over a lane above / below the schematic. Colours: the kind of part
    (copper, iron, magnets, frame, air, coolant); the arrows take the colour of the part the heat comes from, their
    width the heat flow."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    op = th.point
    if op is None or solver is None:
        _message(fig, _no_point(th, "The network view needs the thermal operating point."))
        return
    net, temps, _ = solver.steady(op.speed_rpm, op.losses)
    flows = group_flows(net, temps)
    # an outer rotor's surface to the ambient: to an ambient box of its own below it (no flow across the schematic)
    q_r = flows.pop(("ambient", "rotor_back"), None)
    if q_r is not None:
        flows[("ambient_r", "rotor_back")] = q_r
    # mean (and hottest) temperature of every part, the surfaces by their name
    vals: dict[str, list[float]] = {}
    for n, t in temps.items():
        g = net.groups.get(n)
        if g == "internal" or n in ("ambient",):
            continue
        p = n.split(".")[0] if g == "port" else _part(net, n)
        vals.setdefault(p, []).append(float(t))
    t_amb = float(th.setup.cool["th_ambient"])
    parts = {p for k in flows for p in k} | set(vals)

    ink = _text_color()
    ax = fig.add_subplot()
    ax.set_axis_off()
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.0)

    # ------------------------------------------------------------------ layout
    stator = [g for g in ("stator_yoke", "winding", "stator_teeth", "wedge") if g in parts]
    rotor = [g for g in ("sleeve", "magnets", "rotor_iron", "field", "separator") if g in parts]
    rows_s = stator + [None] * max(0, 2 - len(stator))  # two rows at least: the two surfaces of a side
    rows_r = rotor + [None] * max(0, 2 - len(rotor))
    rows = rows_s + ["gap"] + rows_r
    y_top, y_bot = 0.80, 0.21 if q_r is not None else 0.12
    step = (y_top - y_bot) / max(len(rows) - 1, 1)
    y_of = {r: y_top - i * step for i, r in enumerate(rows) if r}
    ys = [y_top - i * step for i in range(len(rows_s))]
    yr = [y_top - (len(rows_s) + 1 + i) * step for i in range(len(rows_r))]
    X_ES, X_EW, X_REG, X_SEC, X_PORT, X_SINK, X_BND = 0.035, 0.165, 0.33, 0.505, 0.645, 0.815, 0.945
    W, H = 0.115, min(0.062, 0.8 * step)
    pos: dict[str, tuple[float, float]] = {g: (X_REG, y_of[g]) for g in stator + rotor}
    pos |= {"stator_back": (X_PORT, ys[0]), "stator_gap": (X_PORT, ys[-1]), "rotor_gap": (X_PORT, yr[0]),
            "rotor_back": (X_PORT, yr[-1]), "housing": (X_SINK, ys[0]), "shaft": (X_SINK, yr[-1]),
            "coolant": (X_BND, ys[0] + 0.105), "ambient": (X_PORT, ys[0] + 0.105), "bearing": (X_BND, yr[-1]),
            "shaft coolant": (X_BND, yr[-1] - 0.09), "ambient_r": (X_PORT, yr[-1] - 0.095)}
    if "winding" in pos:
        pos["end winding"] = (X_EW, pos["winding"][1])
        pos["oil"] = (X_EW, ys[0] + 0.105)
    if "field" in pos:
        pos["field end winding"] = (X_EW, pos["field"][1])
    bars = {"end space": (X_ES, 0.022, yr[-1], ys[0]), SECTION: (X_SEC, 0.03, yr[-1], ys[0])}

    # ------------------------------------------------------------------ colours
    frame, kind, arrow_col = C_FRAME, KIND_COLOR, ARROW_COLOR

    # ------------------------------------------------------------------ anchors and routes
    def edge(g: str, toward: tuple[float, float]) -> tuple[float, float]:
        """Where a flow leaves / enters the box (or bar) of ``g`` toward a point."""
        if g in bars:
            x, w, lo, hi = bars[g]
            y = min(max(toward[1], lo), hi)
            return (x + w / 2 if toward[0] > x else x - w / 2, y)
        x, y = pos[g]
        dx, dy = toward[0] - x, toward[1] - y
        if abs(dx) * H >= abs(dy) * W:
            return (x + math.copysign(W / 2, dx), y)
        return (x, y + math.copysign(H / 2, dy))

    lane_top, lane_bot = 0.975, 0.03

    def route(a: str, b: str) -> list[tuple[float, float]]:
        """The path of a flow from part ``a`` to part ``b`` (straight where they share a row, else on a lane)."""
        pair = {a, b}
        if pair == {"housing", "end space"} or pair == {"shaft", "end space"}:
            top = "housing" in pair
            x0, y0 = pos["housing" if top else "shaft"]
            lane = lane_top if top else lane_bot
            xb, _, lo, hi = bars["end space"]
            xd = x0 + 0.2 * W if top else x0 - 0.2 * W
            pts = [(xd, y0 + (H / 2 if top else -H / 2)), (xd, lane), (xb, lane), (xb, hi if top else lo)]
            return pts if a != "end space" else pts[::-1]
        xh, yh = pos["housing"]
        if pair == {"bearing", "housing"}:  # up the right column into the housing (below its coolant)
            xb, yb = pos["bearing"]
            pts = [(xb, yb + H / 2), (xb, yh - H / 4), (xh + W / 2, yh - H / 4)]
            return pts if a == "bearing" else pts[::-1]
        if pair == {"coolant", "housing"}:
            xc, yc = pos["coolant"]
            pts = [(xh + W / 2, yh + H / 4), (xc, yh + H / 4), (xc, yc - H / 2)]
            return pts if a == "housing" else pts[::-1]
        if pair == {"shaft", "shaft coolant"}:
            (xs0, ys0), (xc, yc) = pos["shaft"], pos["shaft coolant"]
            pts = [(xs0 + 0.2 * W, ys0 - H / 2), (xs0 + 0.2 * W, yc), (xc - W / 2, yc)]
            return pts if a == "shaft" else pts[::-1]
        if pair == {"ambient", "housing"}:
            xa, ya = pos["ambient"]
            pts = [(xh - 0.3 * W, yh + H / 2), (xh - 0.3 * W, ya), (xa + W / 2, ya)]
            return pts if a == "housing" else pts[::-1]
        if a in bars or b in bars:  # into / out of a bar: horizontally at the row of the part
            g = b if a in bars else a
            p0 = pos[g]
            pe = edge(a if a in bars else b, p0)
            pg = edge(g, (pe[0], p0[1]))
            return [pg, pe] if g == a else [pe, pg]
        pa, pb = pos[a], pos[b]
        return [edge(a, pb), edge(b, pa)]

    shown = sorted(((abs(q), k, q) for k, q in flows.items()
                    if all(p in pos or p in bars for p in k)), reverse=True)
    qmax = shown[0][0] if shown else 1.0
    for aq, (a, b), q in shown:
        if aq < max(0.5, 2e-3 * qmax):
            continue
        src, dst = (a, b) if q > 0 else (b, a)
        pts = route(src, dst)
        lw = 0.7 + 5.5 * math.sqrt(aq / qmax)
        col = arrow_col.get(kind.get(src, frame), "#6B7280")
        xs, ys_ = zip(*pts, strict=True)
        ax.plot(xs, ys_, color=col, lw=lw, alpha=0.85, solid_capstyle="butt",
                zorder=2)
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=col, lw=0, mutation_scale=7 + 2.2 * lw,
                                                          shrinkA=0, shrinkB=0), zorder=3)
        # the label on the longest segment
        seg = max(range(len(pts) - 1), key=lambda i: math.dist(pts[i], pts[i + 1]))
        (x0, y0), (x1, y1) = pts[seg], pts[seg + 1]
        f = 0.8 if "oil" in (a, b) else 0.5  # (the oil: clear of the row it crosses)
        ax.text(x0 + f * (x1 - x0), y0 + f * (y1 - y0), f"{aq:.0f} W", fontsize=6.5, ha="center", va="center",
                color=ink, zorder=6, bbox=dict(fc=matplotlib.rcParams["axes.facecolor"], ec="none", alpha=0.85,
                                               pad=0.8))

    # ------------------------------------------------------------------ boxes and bars
    def label(g: str) -> str:
        if g in ("ambient", "ambient_r"):
            return f"Ambient\n{t_amb:.0f} °C"
        name = PORT_LABELS.get(g) or GROUP_LABELS.get(g) or {"oil": "Oil spray", "shaft coolant": "Shaft coolant"}.get(
            g, g)
        v = vals.get(g)
        if not v:
            return name
        hot = f" (max {max(v):.0f})" if g in ("winding", "end winding", "field", "field end winding") and \
            max(v) - np.mean(v) >= 1 else ""
        return f"{name}\n{np.mean(v):.0f} °C{hot}"

    for g, (x, y) in pos.items():
        if g not in parts:
            continue
        port = g in PORT_LABELS
        fc = kind.get(g, frame)
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=fc, ec="#475569", lw=0.6, alpha=0.55 if port else 0.95, zorder=4))
        ax.text(x, y, label(g), ha="center", va="center", fontsize=6.6 if port else 7.2, color="#0F172A",
                zorder=5, linespacing=1.1)
    for g, (x, w, lo, hi) in bars.items():
        if g == "end space" and "end space" not in parts:
            continue
        bar = ax.add_patch(Rectangle((x - w / 2, lo - H / 2), w, hi - lo + H, fc=kind[g], ec="#475569", lw=0.6,
                                     alpha=0.9, zorder=4))
        if g == SECTION:  # a click opens the detail view (the network inside the section)
            bar.set_picker(True)
            bar.set_gid(GID_SECTION)
            ax.text(x, lo - H / 2 - 0.012, "click: inside", ha="center", va="top", fontsize=6.3, color=ink,
                    alpha=0.75, style="italic", zorder=5)
        text = (f"End-space air  {np.mean(vals['end space']):.0f} °C" if g == "end space" and vals.get("end space")
                else "Cross-section (" + ("FE" if th.model.startswith("hybrid") else "analytic") + ")")
        ax.text(x, 0.5 * (lo + hi), text, rotation=90, ha="center", va="center", fontsize=7.5,
                color="#0F172A" if g == "end space" else "white", fontweight="bold", zorder=5)
    # column heads and the air gap
    heads = [(X_REG, "Parts (losses)"), (X_PORT, "Surfaces"), (X_SINK, "Frame")]
    if "oil" not in parts:  # (the oil box sits above the end windings)
        heads.append((X_EW, "End windings"))
    for x, head in heads:
        ax.text(x, y_top + H / 2 + 0.012, head, ha="center", va="bottom", fontsize=7,
                color=ink, alpha=0.7, style="italic")
    ax.text(X_REG, 0.5 * (ys[-1] + yr[0]), "air gap", ha="center", va="center", fontsize=7, color=ink, alpha=0.6,
            style="italic")
    # legend of the colours
    items = LEGEND_ITEMS
    handles = [matplotlib.patches.Patch(fc=c, ec="#475569", lw=0.6, label=t) for t, c in items]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=len(items), fontsize=6.5,
              frameon=False, handlelength=1.2, columnspacing=1.0)
    ax.set_title("Thermal network by parts: mean temperatures and heat flows at the operating point (arrow width ~ "
                 "heat flow; cross-section: net heat of every region into it and of every surface out of it – click it"
                 " to look inside)", fontsize=8)
    fig.tight_layout()
    _connect_toggle(fig, th, solver)


GID_SECTION, GID_BACK = "thermal-section-open", "thermal-section-back"


def _connect_toggle(fig: Figure, th, solver) -> None:
    """Clicks on the section bar (network view) / on "back" (detail view) switch between the two views in the same
    figure (one handler per figure)."""
    canvas = getattr(fig, "canvas", None)
    if canvas is None:
        return
    old = getattr(fig, "_thermal_pick_cid", None)
    if old is not None:
        canvas.mpl_disconnect(old)

    def on_pick(event):
        gid = event.artist.get_gid()
        if gid not in (GID_SECTION, GID_BACK):
            return
        fig.clear()
        (plot_section_detail if gid == GID_SECTION else plot_network)(fig, th, solver)
        fig.canvas.draw_idle()

    fig._thermal_pick_cid = canvas.mpl_connect("pick_event", on_pick)


JUNCTION_LABELS = {"yoke_teeth": "Tooth root", "sleeve_face": "Sleeve, inner face", "slot_air": "Slot opening (air)",
                   "rotor_air": "Rotor air pockets"}
# the detail view in rows (inner rotor, from the stator back down to the rotor back); columns LL, L, C, R
DETAIL_ROWS = [
    [("stator_back", "C")], [("stator_yoke", "C")], [("yoke_teeth", "C")],
    [("winding", "L"), ("stator_teeth", "C")], [("wedge", "L"), ("slot_air", "R")], [("stator_gap", "C")],
    None,  # the air gap
    [("rotor_gap", "C")], [("separator", "LL"), ("sleeve", "L")], [("sleeve_face", "L")],
    [("field", "LL"), ("magnets", "L"), ("rotor_air", "R")], [("rotor_iron", "C")], [("rotor_back", "C")],
]
DETAIL_COLS = {"LL": 0.13, "L": 0.35, "C": 0.6, "R": 0.84}


def plot_section_detail(fig: Figure, th, solver=None) -> None:
    """Inside the cross-section: its regions, the internal nodes of the analytic network and its surfaces (ports) in
    radial order, with the heat flowing between them at the operating point (summed over the stack). Analytic
    section: the flows of its 1D elements; FE section: the heat across the region interfaces of the FE solution
    (:mod:`.section_flows`). The air gap between the two sides is the network's (dashed)."""
    from matplotlib.patches import FancyBboxPatch

    from .section_flows import section_flows

    op = th.point
    if op is None or solver is None:
        _message(fig, _no_point(th, "The detail view needs the thermal operating point."))
        return
    net, temps, _ = solver.steady(op.speed_rpm, op.losses)
    nodes, flows, kind = section_flows(net, temps, th.section if th.section is not None else solver.sec)
    ink = _text_color()
    ax = fig.add_subplot()
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    back = ax.text(0.0, 0.995, "← back to the network", ha="left", va="top", fontsize=8, color="#2563EB",
                   zorder=7, bbox={"fc": matplotlib.rcParams["axes.facecolor"], "ec": "#2563EB", "lw": 0.6,
                                   "boxstyle": "round,pad=0.3"})
    back.set_picker(True)
    back.set_gid(GID_BACK)
    _connect_toggle(fig, th, solver)
    if not kind:
        ax.text(0.5, 0.5, "This FE cross-section was stored before the detail view existed: Run Analysis solves it "
                "again with the heat flows across its region interfaces.", ha="center", va="center", wrap=True)
        return
    qmax = max((abs(q) for q in flows.values()), default=1.0) or 1.0
    q_min = max(0.05, 2e-3 * qmax)  # (smaller flows not drawn)
    drawn = {p for k, q in flows.items() if abs(q) >= q_min for p in k}
    # every region and surface; a node without a region of its own (internal / air) where a flow is drawn
    present = {n for n in set(nodes) | {p for k in flows for p in k} if n not in JUNCTION_LABELS or n in drawn}
    rows = [r for r in DETAIL_ROWS if r is None or any(n in present for n, _ in r)]
    if th.setup.outer_rotor:  # (radius upwards: the rotor on top)
        rows = rows[::-1]
    y_top, y_bot = 0.9, 0.09
    step = (y_top - y_bot) / max(len(rows) - 1, 1)
    W, H = 0.17, min(0.05, 0.5 * step)
    pos: dict[str, tuple[float, float]] = {}
    used: list[tuple[tuple[float, float], tuple[float, float]]] = []  # segments drawn (no two on one line)
    y_gap = 0.5
    for i, r in enumerate(rows):
        y = y_top - i * step
        if r is None:
            y_gap = y
            continue
        for n, col in r:
            if n in present:
                pos[n] = (DETAIL_COLS[col], y)
    junction = set(JUNCTION_LABELS)

    def size(n):
        return (0.7 * W, 0.7 * H) if n in junction else (W, H)

    def rect(n, pad=0.0):
        (x, y), (w, h) = pos[n], size(n)
        return (x - w / 2 - pad, y - h / 2 - pad, x + w / 2 + pad, y + h / 2 + pad)

    def hits(p0, p1, skip):
        """Does the segment p0–p1 (horizontal or vertical) run through a box other than ``skip``, or along a segment
        drawn before?"""
        for q0, q1 in used:
            if abs(p0[1] - p1[1]) < 1e-9 and abs(q0[1] - q1[1]) < 1e-9 and abs(p0[1] - q0[1]) < 0.006:
                if min(p0[0], p1[0]) < max(q0[0], q1[0]) - 1e-6 and max(p0[0], p1[0]) > min(q0[0], q1[0]) + 1e-6:
                    return True
            if abs(p0[0] - p1[0]) < 1e-9 and abs(q0[0] - q1[0]) < 1e-9 and abs(p0[0] - q0[0]) < 0.006:
                if min(p0[1], p1[1]) < max(q0[1], q1[1]) - 1e-6 and max(p0[1], p1[1]) > min(q0[1], q1[1]) + 1e-6:
                    return True
        for n in pos:
            if n in skip:
                continue
            x0, y0, x1, y1 = rect(n, 0.006)
            if abs(p0[1] - p1[1]) < 1e-9:  # horizontal
                if y0 < p0[1] < y1 and min(p0[0], p1[0]) < x1 and max(p0[0], p1[0]) > x0:
                    return True
            elif x0 < p0[0] < x1 and min(p0[1], p1[1]) < y1 and max(p0[1], p1[1]) > y0:
                return True
        return False

    def route(a, b):
        (xa, ya), (xb, yb) = pos[a], pos[b]
        (wa, ha), (wb, hb) = size(a), size(b)
        sx, sy = math.copysign(1, xb - xa) if xb != xa else 1.0, math.copysign(1, yb - ya) if yb != ya else 1.0
        cands = []
        if abs(xa - xb) < 1e-9:
            cands.append([(xa, ya + sy * ha / 2), (xb, yb - sy * hb / 2)])
        if abs(ya - yb) < 1e-9:
            cands.append([(xa + sx * wa / 2, ya), (xb - sx * wb / 2, yb)])
        if abs(xa - xb) > 1e-9 and abs(ya - yb) > 1e-9:
            off = 0.22 * wa * sx
            cands.append([(xa + off, ya + sy * ha / 2), (xa + off, yb), (xb - sx * wb / 2, yb)])  # vertical first
            cands.append([(xa + sx * wa / 2, ya), (xb - 0.22 * wb * sx, ya), (xb - 0.22 * wb * sx, yb - sy * hb / 2)])
        for side in (-1, 1):  # around: on a lane beside the source's column
            lane = xa + side * (wa / 2 + 0.035)
            end = xb + side * wb / 2 if abs(lane - xb) > wb / 2 else xb
            cands.append([(xa + side * wa / 2, ya + 0.15 * ha * sy), (lane, ya + 0.15 * ha * sy), (lane, yb),
                          (end if abs(lane - xb) > wb / 2 else xb + side * wb / 2, yb)])
        for pts in cands:
            if not any(hits(pts[i], pts[i + 1], {a, b}) for i in range(len(pts) - 1)):
                return pts
        return cands[0]

    shown = sorted(((abs(q), k, q) for k, q in flows.items() if all(p in pos for p in k)), reverse=True)
    labels = []
    for aq, (a, b), q in shown:
        if aq < q_min:
            continue
        src, dst = (a, b) if q > 0 else (b, a)
        pts = route(src, dst)
        used.extend(zip(pts[:-1], pts[1:], strict=True))
        lw = 0.7 + 5.5 * math.sqrt(aq / qmax)
        col = ARROW_COLOR.get(KIND_COLOR.get(src, C_FRAME), "#6B7280")
        xs, ys = zip(*pts, strict=True)
        ax.plot(xs, ys, color=col, lw=lw, alpha=0.85, solid_capstyle="butt", zorder=2)
        ax.annotate("", pts[-1], pts[-2], arrowprops={"arrowstyle": "-|>", "color": col, "lw": 0,
                                                      "mutation_scale": 7 + 2.2 * lw, "shrinkA": 0, "shrinkB": 0},
                    zorder=3)
        seg = max(range(len(pts) - 1), key=lambda i: math.dist(pts[i], pts[i + 1]))
        (x0, y0), (x1, y1) = pts[seg], pts[seg + 1]
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        for xl, yl in labels:  # (labels of parallel arrows apart)
            if abs(xl - xm) < 0.05 and abs(yl - ym) < 0.025:
                if abs(x1 - x0) > abs(y1 - y0):
                    xm += 0.06
                else:
                    ym -= 0.03
        labels.append((xm, ym))
        txt = f"{aq:.0f} W" if aq >= 10 else f"{aq:.1f} W"
        ax.text(xm, ym, txt, fontsize=6.5, ha="center", va="center", color=ink, zorder=6,
                bbox={"fc": matplotlib.rcParams["axes.facecolor"], "ec": "none", "alpha": 0.85, "pad": 0.8})
    # the air gap (the network's: convection between the two surfaces)
    q_gap = group_flows(net, temps).get(("rotor_gap", "stator_gap"))
    if "stator_gap" in pos and "rotor_gap" in pos and q_gap:
        xg = pos["stator_gap"][0]
        y_s, y_r = pos["stator_gap"][1], pos["rotor_gap"][1]
        src_y, dst_y = (y_r, y_s) if q_gap > 0 else (y_s, y_r)
        d = math.copysign(H / 2, dst_y - src_y)
        ax.annotate("", (xg, dst_y - d), (xg, src_y + d),
                    arrowprops={"arrowstyle": "-|>", "color": "#0EA5E9", "lw": 1.2, "ls": "--",
                                "mutation_scale": 10, "shrinkA": 0, "shrinkB": 0}, zorder=3)
        ax.text(xg + 0.02, y_gap, f"air gap (network): {abs(q_gap):.0f} W", ha="left", va="center", fontsize=7,
                color=ink, alpha=0.8, style="italic")
    for n, (x, y) in pos.items():
        w, h = size(n)
        port = n in PORT_LABELS
        name = PORT_LABELS.get(n) or JUNCTION_LABELS.get(n) or GROUP_LABELS.get(n) or REGION_LABELS.get(n, n)
        t = nodes.get(n)
        text = f"{name}\n{t:.0f} °C" if t is not None else name
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=KIND_COLOR.get(n, C_FRAME), ec="#475569", lw=0.6,
                                    alpha=0.55 if port or n in junction else 0.95, zorder=4,
                                    ls="--" if n in junction else "-"))
        ax.text(x, y, text, ha="center", va="center", fontsize=6.4 if n in junction else 7.2, color="#0F172A",
                zorder=5, linespacing=1.1)
    for side, rows_side in (("Stator", ("stator_back", "stator_gap")), ("Rotor", ("rotor_gap", "rotor_back"))):
        ys = [pos[n][1] for n in rows_side if n in pos]
        if ys:
            ax.text(0.985, 0.5 * (min(ys) + max(ys)), side, rotation=90, ha="center", va="center", fontsize=9,
                    color=ink, alpha=0.5, fontweight="bold")
    handles = [matplotlib.patches.Patch(fc=c, ec="#475569", lw=0.6, label=t) for t, c in LEGEND_ITEMS
               if t not in ("Frame, shaft, bearings", "Coolant")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=len(handles), fontsize=6.5,
              frameon=False, handlelength=1.2, columnspacing=1.0)
    how = ("1D elements of the analytic network; dashed boxes: its internal nodes" if kind == "analytic" else
           "heat across the region interfaces of the FE solution; dashed boxes: air without a node of its own")
    ax.set_title(f"Inside the cross-section ({kind}): heat flows between its regions and to its surfaces at the "
                 f"operating point, summed over the stack\n({how}; temperatures: means over the axial slices)",
                 fontsize=8)
    fig.tight_layout()


def summary_rows(th) -> list[tuple[str, str, str, str]]:
    """Rows of the results table (section, name, value, unit)."""
    sec = "Thermal"
    rows = [(sec, "Model", th.model, ""), (sec, "Coupling", {"standard": "copper two-way, magnets one-way",
                                                            "one_way": "one-way (losses as computed)",
                                                            "full": "both ways"}.get(th.coupling, th.coupling), "")]
    op = th.point
    if getattr(th, "runaway", ""):
        rows.append((sec, "Operating point", "no steady temperatures (keeps heating up) – see the note", ""))
    if op is not None:
        hs = op.hotspots or {}
        w = max(op.group_max(WINDING_GROUPS), hs.get("winding", -1e9), hs.get("end winding", -1e9))
        rows.append((sec, "Winding, hottest", f"{w:.1f}", "°C"))
        rows.append((sec, "Winding, mean (slot)", f"{op.group_mean(('winding',)):.1f}", "°C"))
        rows.append((sec, "End winding, hottest", f"{max(op.group_max(('end winding',)), hs.get('end winding', -1e9)):.1f}",
                     "°C"))
        if any(g in FIELD_GROUPS for g in op.groups.values()):
            rows.append((sec, "Field winding, hottest", f"{max(op.group_max(FIELD_GROUPS), hs.get('field', -1e9), hs.get('field end winding', -1e9)):.1f}",
                         "°C"))
        if any(g in MAGNET_GROUPS for g in op.groups.values()):
            m = max(op.group_max(MAGNET_GROUPS), hs.get("magnets", -1e9))
            rows.append((sec, "Magnets, hottest", f"{m:.1f}", "°C"))
            rows.append((sec, "Magnets, margin to the limit", f"{th.limits['magnets'] - m:.1f}", "K"))
        rows.append((sec, "Winding, margin to the limit", f"{th.limits['winding'] - w:.1f}", "K"))
        rows.append((sec, "Rotor iron, mean", f"{op.group_mean(('rotor_iron',)):.1f}", "°C"))
        rows.append((sec, "Housing, mean", f"{op.group_mean(('housing',)):.1f}", "°C"))
        if "jacket" in op.info:
            jets = [v for n, v in op.temps.items() if n.startswith("jacket.")]
            rows.append((sec, "Coolant outlet", f"{max(jets):.1f}", "°C"))
            rows.append((sec, "Coolant heat-transfer coefficient", f"{op.info['jacket']['h']:.0f}", "W/(m²·K)"))
        ag = op.info.get("air_gap") or {}
        if ag:
            rows.append((sec, "Air gap: flow", f"{ag['regime']} (Ta_m = {ag['Ta_m']:.3g})", ""))
            rows.append((sec, "Air gap: effective conductivity", f"{ag['k_eff']:.4f}", "W/(m·K)"))
        es = op.info.get("end_space") or {}
        if es:
            rows.append((sec, "End space: h", f"{es['h']:.0f}", "W/(m²·K)"))
    s1 = th.s1
    if s1 is not None and len(s1["speed"]):
        i = int(np.argmax(s1["power"]))
        rows.append((sec, "S1 torque at the lowest speed", f"{s1['torque'][0]:.1f}", "Nm"))
        rows.append((sec, "S1 power, maximum", f"{s1['power'][i]:.1f} at {s1['speed'][i]:.0f} rpm", "kW"))
    pk = th.peak
    if pk is not None:
        t = np.asarray(pk["t_hot"], float)
        rows.append((sec, f"Peak torque {pk['envelope']:.0f} Nm from cold", _dur(pk["t_cold"][-1]), "s"))
        rows.append((sec, f"Peak torque {pk['envelope']:.0f} Nm from hot (S1)", _dur(t[-1]), "s"))
    c = th.cycle
    if c is not None:
        rows.append((sec, "Load profile: winding, maximum", f"{np.nanmax(c['winding']):.1f}", "°C"))
        if c.get("magnet") is not None:
            rows.append((sec, "Load profile: magnets, maximum", f"{np.nanmax(c['magnet']):.1f}", "°C"))
        if c.get("reserve") is not None and np.isfinite(c["reserve"]).any():
            rows.append((sec, "Load profile: demagnetisation reserve, minimum", f"{np.nanmin(c['reserve']):.2f}", ""))
    for n in th.notes:
        rows.append((sec, "Note", n, ""))
    return rows


def _dur(t: float) -> str:
    return "∞ (steady state within the limits)" if not math.isfinite(t) else f"{t:.0f}"
