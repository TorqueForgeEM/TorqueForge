"""One symbol and colour per analysis, used in the Analyses tab and on everything in the results that comes
from that analysis (graphs, field views, table sections, efficiency maps) so both can be matched at a glance."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

# analysis key -> (colour, title), in the order of the Analyses tab (top to bottom)
_ANALYSES = (
    ("static", "#2366B8", "Single Position"),
    ("rotation", "#2366B8", "Rotor Rotation"),
    ("open_circuit", "#0E8AB8", "Open Circuit (No Load)"),
    ("fluxmap", "#7C5FC9", "Flux Maps"),
    ("torque_speed", "#857454", "Torque–Speed"),
    ("effmap", "#CC6F14", "Efficiency Map"),
    ("load_profile", "#A07800", "Drive-Cycle Losses"),
    ("ac_losses", "#B5651D", "AC Winding Losses"),
    ("demag", "#D9483B", "Demagnetisation"),
    ("demag_crit", "#B23A3A", "Critical Current"),
    ("mechanics", "#2E8F55", "Mechanics"),
    ("thermal", "#96350F", "Thermal"),
    ("simmodel", "#2F8291", "Simulation Model (Simulink)"),
    # the losses come from a full-period rotation (no card in the Analyses tab) but keep their own symbol in the results
    ("losses", "#2A86D8", "Losses"),
    # results that belong to no analysis: the model summary and the machine constants (table sections)
    ("model", "#5B6B82", "Model"),
    ("constants", "#2F4F6F", "Machine Constants"),
    # the results tab of the single operating point (single position, rotation, open circuit, losses)
    ("single_op", "#2366B8", "Single Operating Point"),
)
# line drawings on a 16 x 16 grid
_LINES = {
    "static": "M8 13.500a5.500 5.500 0 1 0 0-11 5.500 5.500 0 0 0 0 11M8 8V2.500",
    "rotation": "M13 8a5 5 0 1 1-1.500-3.600M13 2v3h-3",
    "open_circuit": "M1.500 8c2-7 4.500-7 6.500 0s4.500 7 6.500 0",
    "fluxmap": "M2.500 2.500h11v11h-11zM2.500 10c4 0 7.500-3.500 7.500-7.500M6 13.500c4 0 7.500-3 7.500-7",
    "torque_speed": "M2.500 2v11.500H14M2.500 5H7c2.500 0 3.500 4.500 6.500 5.500",
    "effmap": "M2.500 2v11.500H14M5 8a3.500 2.500 0 1 0 7 0 3.500 2.500 0 1 0-7 0",
    "load_profile": "M1.500 12 4 6l3 4 3-7 2 6 2.500 1",
    "ac_losses": "M2.500 2.500h11v11h-11zM5.500 5.500h5M5.500 10.500h5",
    "demag": "M3 3v5a5 5 0 0 0 10 0V3h-3v5a2 2 0 0 1-4 0V3zM3 5.500h3M10 5.500h3",
    "demag_crit": "M9 1.800 3.800 9H8l-1 5.200L12.200 7H8z",
    "mechanics": "M8 10a2 2 0 1 0 0-4 2 2 0 0 0 0 4M8 4V1.500M8 14.500V12M4 8H1.500M14.500 8H12",
    "thermal": "M6.500 9V3.500a1.500 1.500 0 0 1 3 0V9a3 3 0 1 1-3 0",
    "simmodel": "M1.500 5.500h4v5h-4zM10.500 5.500h4v5h-4zM5.500 8h5",
    "losses": "M4.800 14c-3-2.400 3-3.600 0-6s3-3.600 0-6M11.200 14c-3-2.400 3-3.600 0-6s3-3.600 0-6",
    "model": "M8 7v6M8 3.200v.1",
    "constants": "M5 2.500v11M11 6 5 10M7.400 8.400 11 13.500",
}
_LINES["single_op"] = _LINES["rotation"]

STYLE = {key: (_LINES[key], color, title) for key, color, title in _ANALYSES}

# beginning of a result name (graph, field view, table section) -> analysis
_PREFIXES = (
    ("Model", "model"), ("Machine Constants", "constants"),
    ("Single Position", "static"), ("Field – single", "static"), ("Single OP – single", "static"),
    ("Rotation", "rotation"), ("Field – rotation", "rotation"), ("Single OP – rotation", "rotation"),
    ("Open circuit", "open_circuit"), ("Field – open circuit", "open_circuit"),
    ("Single OP – open circuit", "open_circuit"), ("Single OP – ", "losses"),  # (the loss densities of the rotation)
    ("Field – flux map", "fluxmap"), ("Field – current angle sweep", "torque_speed"), ("Field – loss map", "effmap"),
    ("Field – demagnetisation", "demag"),
    ("Iron loss", "losses"), ("Losses", "losses"), ("Magnet loss", "losses"), ("Sleeve loss", "losses"),
    ("Wedge loss", "losses"),
    ("Flux map", "fluxmap"), ("Field current", "fluxmap"), ("MTPA", "fluxmap"),
    ("Current angle sweep", "torque_speed"), ("Torque–Speed", "torque_speed"),
    ("Loss map", "effmap"), ("Efficiency", "effmap"), ("Load profile", "load_profile"),
    ("Demagnetisation", "demag"), ("Critical current", "demag_crit"),
    ("Mechanics", "mechanics"), ("Von Mises", "mechanics"), ("Deformation", "mechanics"),
    ("Simulation model", "simmodel"), ("Thermal", "thermal"),
    ("AC winding", "ac_losses"),
)


def analysis_of(name: str) -> str | None:
    """Analysis a result belongs to, from its name (None: no specific analysis, e.g. the model summary)."""
    low = name.lower()
    for prefix, key in _PREFIXES:
        if low.startswith(prefix.lower()):
            return key
    return None


_RENDERERS: dict = {}


def _line_drawing(key: str, color: str):
    """SVG renderer of the line drawing of ``key`` in ``color`` (made once)."""
    r = _RENDERERS.get((key, color))
    if r is None:
        from PySide6.QtCore import QByteArray
        from PySide6.QtSvg import QSvgRenderer

        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="{_LINES[key]}" fill="none" '
               f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>')
        r = _RENDERERS[key, color] = QSvgRenderer(QByteArray(svg.encode()))
    return r


def paint_badge(p: QPainter, key: str, rect: QRectF, on: bool = True) -> None:
    """Draw the tile of ``key`` (white line drawing on its colour; grey while not ``on``) into ``rect`` – as vectors,
    sharp at any scale of the screen."""
    from . import theme

    t = theme.current()
    size = min(rect.width(), rect.height())
    x0, y0 = rect.x() + (rect.width() - size) / 2, rect.y() + (rect.height() - size) / 2
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(STYLE[key][1] if on else ("#2A364A" if t.dark else "#E4E8EE")))
    p.drawRoundedRect(QRectF(x0, y0, size, size), size / 4, size / 4)
    s = size * 0.64
    _line_drawing(key, "#FFFFFF" if on else t.muted).render(
        p, QRectF(x0 + (size - s) / 2, y0 + (size - s) / 2, s, s))
    p.restore()


def badge_pixmap(key: str, size: int = 22) -> QPixmap:
    """The tile of an analysis – at the pixel ratio of the screen (at least 2×), so it stays sharp when Qt shows it."""
    from PySide6.QtGui import QGuiApplication

    screen = QGuiApplication.primaryScreen() if QGuiApplication.instance() is not None else None
    ratio = max(2.0, float(screen.devicePixelRatio()) if screen is not None else 1.0)
    pm = QPixmap(round(size * ratio), round(size * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    paint_badge(p, key, QRectF(0, 0, size, size))
    p.end()
    return pm


def badge_icon(key: str | None, size: int = 22) -> QIcon:
    return QIcon(badge_pixmap(key, size)) if key in STYLE else QIcon()


def theme_icon(kind: str, size: int = 26) -> QIcon:
    """Light / dark theme symbols: a yellow-orange sun with rays, a blue crescent moon with a small star."""
    import math

    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPainterPath, QPen, QRadialGradient

    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QPointF(size / 2, size / 2)
    if kind == "light":
        p.setPen(QPen(QColor("#F7931E"), size * 0.08, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for k in range(8):  # rays
            a = k * math.pi / 4
            p.drawLine(QPointF(c.x() + 0.30 * size * math.cos(a), c.y() + 0.30 * size * math.sin(a)),
                       QPointF(c.x() + 0.46 * size * math.cos(a), c.y() + 0.46 * size * math.sin(a)))
        g = QRadialGradient(c, 0.24 * size)
        g.setColorAt(0.0, QColor("#FFE27A"))
        g.setColorAt(1.0, QColor("#F7A21E"))
        p.setPen(QPen(QColor("#E07B10"), 0.8))
        p.setBrush(g)
        p.drawEllipse(c, 0.22 * size, 0.22 * size)
    else:
        moon = QPainterPath()
        moon.addEllipse(c, 0.38 * size, 0.38 * size)
        cut = QPainterPath()
        cut.addEllipse(QPointF(c.x() + 0.20 * size, c.y() - 0.14 * size), 0.32 * size, 0.32 * size)
        g = QRadialGradient(QPointF(c.x() - 0.1 * size, c.y() + 0.1 * size), 0.45 * size)
        g.setColorAt(0.0, QColor("#7FB4F0"))
        g.setColorAt(1.0, QColor("#1B4F9C"))
        p.setPen(QPen(QColor("#163F7D"), 0.8))
        p.setBrush(g)
        p.drawPath(moon.subtracted(cut))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFD54A"))  # a small star
        star = QPainterPath()
        sx, sy, r1, r2 = c.x() + 0.30 * size, c.y() - 0.28 * size, 0.11 * size, 0.045 * size
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5
            r = r1 if k % 2 == 0 else r2
            pt = QPointF(sx + r * math.cos(a), sy + r * math.sin(a))
            star.moveTo(pt) if k == 0 else star.lineTo(pt)
        star.closeSubpath()
        p.drawPath(star)
    p.end()
    return QIcon(pm)
