"""Colours, fonts, painting (recorded here, drawn by the page), pictures, input events."""
import colorsys
import hashlib
import math
import os
import re

from . import bridge
from ._base import apply_kwargs, enums
from .QtCore import (QByteArray, QCoreApplication, QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, QSizeF, Qt, QUrl,
                     Signal, resource)

_NAMES = {"white": "#ffffff", "black": "#000000", "red": "#ff0000", "green": "#008000", "blue": "#0000ff", "gray": "#808080",
          "grey": "#808080", "yellow": "#ffff00", "orange": "#ffa500", "transparent": "#00000000", "lightgray": "#d3d3d3"}
_GLOBAL = {"color0": "#000000", "color1": "#ffffff", "black": "#000000", "white": "#ffffff", "darkGray": "#808080", "gray": "#a0a0a4", "lightGray": "#c0c0c0", "red": "#ff0000",
           "green": "#00ff00", "blue": "#0000ff", "cyan": "#00ffff", "magenta": "#ff00ff", "yellow": "#ffff00", "darkRed": "#800000",
           "darkGreen": "#008000", "darkBlue": "#000080", "darkCyan": "#008080", "darkMagenta": "#800080", "darkYellow": "#808000",
           "transparent": "#00000000"}


def _q_lighter(h, s, v, percent):
    """Brighter colour of the same hue; percent 100 = unchanged."""
    bright = v * max(percent, 0) / 100
    if bright <= 1:
        return h, s, bright
    # Full brightness is reached: the rest takes colour out, towards white.
    return h, s / bright, 1.0


@enums
class QColor:
    __slots__ = ("r", "g", "b", "a", "ok")

    def __init__(self, *c):
        self.r = self.g = self.b = 0
        self.a, self.ok = 255, True
        if not c:
            self.ok = False
        elif len(c) >= 3:
            self.r, self.g, self.b = (int(v) for v in c[:3])
            self.a = int(c[3]) if len(c) > 3 else 255
        elif isinstance(c[0], QColor):
            o = c[0]
            self.r, self.g, self.b, self.a, self.ok = o.r, o.g, o.b, o.a, o.ok
        elif isinstance(c[0], str):
            self.setNamedColor(c[0])
        elif isinstance(c[0], Qt.GlobalColor):
            self.setNamedColor(_GLOBAL[c[0].name])
        else:
            v = int(c[0])
            self.r, self.g, self.b = v >> 16 & 255, v >> 8 & 255, v & 255

    def setNamedColor(self, s):
        s = _NAMES.get(s.strip().lower(), s.strip())
        m = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", s)
        self.ok = bool(m)
        if m:
            h = m[1]
            if len(h) == 3:
                h = "".join(x * 2 for x in h)
            if len(h) == 8:
                self.a, h = int(h[:2], 16), h[2:]
            self.r, self.g, self.b = (int(h[i:i + 2], 16) for i in (0, 2, 4))

    @staticmethod
    def fromRgbF(r, g, b, a=1.0): return QColor(*(round(min(max(v, 0), 1) * 255) for v in (r, g, b, a)))
    @staticmethod
    def fromRgb(*c): return QColor(*c)
    @staticmethod
    def fromHslF(h, s, l, a=1.0): return QColor.fromRgbF(*colorsys.hls_to_rgb(h, l, s), a)
    @staticmethod
    def fromHsvF(h, s, v, a=1.0): return QColor.fromRgbF(*colorsys.hsv_to_rgb(h, s, v), a)
    @staticmethod
    def fromHsv(h, s, v, a=255): return QColor.fromHsvF(h / 360, s / 255, v / 255, a / 255)
    @staticmethod
    def isValidColorName(s): return QColor(s).ok
    def isValid(self): return self.ok
    def name(self, fmt=None): return f"#{self.a:02x}{self.r:02x}{self.g:02x}{self.b:02x}" if fmt == QColor.NameFormat.HexArgb else f"#{self.r:02x}{self.g:02x}{self.b:02x}"
    def css(self): return self.name() if self.a == 255 else f"rgba({self.r},{self.g},{self.b},{self.a / 255:.3f})"
    def red(self): return self.r
    def green(self): return self.g
    def blue(self): return self.b
    def alpha(self): return self.a
    def redF(self): return self.r / 255
    def greenF(self): return self.g / 255
    def blueF(self): return self.b / 255
    def alphaF(self): return self.a / 255
    def getRgb(self): return self.r, self.g, self.b, self.a
    toTuple = getRgb
    def getRgbF(self): return self.r / 255, self.g / 255, self.b / 255, self.a / 255
    def rgb(self): return 0xff000000 | self.r << 16 | self.g << 8 | self.b
    def setAlpha(self, a): self.a = int(a)
    def setAlphaF(self, a): self.a = round(a * 255)
    def setRgb(self, r, g, b, a=255): self.r, self.g, self.b, self.a = r, g, b, a
    def _q_hsv(self): return colorsys.rgb_to_hsv(self.r / 255, self.g / 255, self.b / 255)
    def value(self): return round(self._q_hsv()[2] * 255)
    def lightness(self): return round(colorsys.rgb_to_hls(self.r / 255, self.g / 255, self.b / 255)[1] * 255)
    def lightnessF(self): return self.lightness() / 255
    def lighter(self, f=150): return QColor.fromHsvF(*_q_lighter(*self._q_hsv(), f), self.a / 255)
    def darker(self, f=200):
        h, s, v = self._q_hsv()
        return QColor.fromHsvF(h, s, v * 100 / f, self.a / 255)
    def __eq__(self, o): return isinstance(o, QColor) and (self.getRgb(), self.ok) == (o.getRgb(), o.ok)
    def __hash__(self): return hash(self.getRgb())
    def __repr__(self): return f"QColor({self.css()})"


def _q_color(c):
    return c if isinstance(c, QColor) else c.color() if isinstance(c, (QBrush, QPen)) else QColor(c)


class QPalette:
    def __init__(self, *a):
        self.c = dict(a[0].c) if a and isinstance(a[0], QPalette) else dict(_DEFAULT_PALETTE)
        if a and isinstance(a[0], (QColor, Qt.GlobalColor)):
            for r in ("Window", "Button"):
                self.c[QPalette.ColorRole[r]] = _q_color(a[0])

    def color(self, *a):
        role = a[-1]
        if len(a) == 2 and a[0] == QPalette.ColorGroup.Disabled:
            return self.c.get((a[0], role)) or QColor(self.c[role])
        return QColor(self.c.get(role) or QColor("#808080"))

    def setColor(self, *a):
        *g, role, c = a
        c = _q_color(c)
        if g and g[0] == QPalette.ColorGroup.Disabled:
            self.c[(g[0], role)] = c
        else:
            self.c[role] = c

    def setBrush(self, *a): self.setColor(*a)
    def brush(self, *a): return QBrush(self.color(*a))
    def __eq__(self, o): return isinstance(o, QPalette) and self.c == o.c
    __hash__ = None


enums(QPalette)
_DEFAULT_PALETTE = {}
for _q_r, _q_v in dict(Window="#f0f0f0", WindowText="#000000", Base="#ffffff", AlternateBase="#f5f5f5", Text="#000000", Button="#f0f0f0", ButtonText="#000000",
                   Highlight="#0078d7", HighlightedText="#ffffff", ToolTipBase="#ffffdc", ToolTipText="#000000", Light="#ffffff", Midlight="#e3e3e3",
                   Dark="#a0a0a0", Mid="#a0a0a0", Shadow="#696969", BrightText="#ffffff", Link="#0000ff", LinkVisited="#ff00ff", PlaceholderText="#808080").items():
    _DEFAULT_PALETTE[QPalette.ColorRole[_q_r]] = QColor(_q_v)
    _q_m = _q_r[0].lower() + _q_r[1:]
    setattr(QPalette, _q_m, (lambda role: lambda self: self.brush(role))(QPalette.ColorRole[_q_r]))


# ------------------------------------------------------------------ fonts
FAMILY = "Segoe UI"


@enums
class QFont:
    def __init__(self, *a, **_q_k):
        self.family_, self.pt, self.px, self.bold_, self.italic_, self.w, self.under = FAMILY, 9.0, None, False, False, None, False
        if a and isinstance(a[0], QFont):
            self.__dict__.update(a[0].__dict__)
            return
        if a:
            self.family_ = a[0]
        if len(a) > 1 and a[1] > 0:
            self.pt = float(a[1])
        if len(a) > 2:
            self.setWeight(a[2])

    def family(self): return self.family_
    def setFamily(self, f): self.family_ = f
    def setFamilies(self, f): self.family_ = f[0]
    def pointSizeF(self): return self.pt if self.px is None else -1.0
    def pointSize(self): return round(self.pointSizeF())
    def setPointSizeF(self, v): self.pt, self.px = float(v), None
    setPointSize = setPointSizeF
    def pixelSize(self): return self.px if self.px is not None else round(self.pt * 96 / 72)
    def setPixelSize(self, v): self.px = int(v)
    def bold(self): return self.bold_
    def setBold(self, on): self.bold_, self.w = bool(on), None
    def italic(self): return self.italic_
    def setItalic(self, on): self.italic_ = bool(on)
    def setUnderline(self, on): self.under = bool(on)
    def underline(self): return self.under
    def setWeight(self, w): self.w = int(w); self.bold_ = self.w >= 600
    def weight(self): return self.w or (700 if self.bold_ else 400)
    def setStyleHint(self, *_q_a): pass
    def setFixedPitch(self, _q_on): pass
    def setLetterSpacing(self, *_q_a): pass
    def setHintingPreference(self, *_q_a): pass
    def setStyleStrategy(self, *_q_a): pass
    def resolve(self, o):
        """As Qt: what was not set here comes from ``o`` (set = different from a new font)."""
        f, n = QFont(self), QFont()
        for k in ("family_", "italic_", "under"):
            if getattr(self, k) == getattr(n, k): setattr(f, k, getattr(o, k))
        if (self.pt, self.px) == (n.pt, n.px): f.pt, f.px = o.pt, o.px
        if (self.bold_, self.w) == (n.bold_, n.w): f.bold_, f.w = o.bold_, o.w
        return f
    def size_px(self): return self.px if self.px is not None else self.pt * 96 / 72
    def css(self):
        fam = f'"{self.family_}"' + (',Consolas,monospace' if self.family_ in ("Consolas", "monospace", "Courier New") else ',"Segoe UI",system-ui,sans-serif')
        return f"{'italic ' if self.italic_ else ''}{self.weight() if (self.w or self.bold_) else 'normal'} {round(self.size_px(), 2)}px {fam}"
    def toString(self): return self.css()
    def __eq__(self, o): return isinstance(o, QFont) and self.css() == o.css()
    def __hash__(self): return hash(self.css())


class QFontInfo(QFont):
    pass


class QFontMetricsF:
    _q_i = staticmethod(lambda v: v)

    def __init__(self, font, *_q_a):
        self.f = QFont(font)
        self.c, self.s = self.f.css(), self.f.size_px()

    def horizontalAdvance(self, text, *_q_a):  # (letters on whole pixels, as Qt on Windows)
        return self._q_i(max(sum(round(bridge.text_width(self.c, c)) for c in str(text)), bridge.text_width(self.c, text)))
    width = horizontalAdvance
    def ascent(self): return self._q_i(self.s * 1.079)
    def descent(self): return self._q_i(self.s * 0.251)
    def height(self): return self._q_i(self.s * 1.33)
    lineSpacing = height
    def leading(self): return 0
    def xHeight(self): return self._q_i(self.s * 0.5)
    def averageCharWidth(self): return self._q_i(self.s * 0.52)
    def capHeight(self): return self._q_i(self.s * 0.7)
    def elidedText(self, text, mode, width, *_q_a):
        w = self.horizontalAdvance
        if w(text) <= width:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            m = (lo + hi + 1) // 2
            t = self._q_cut(text, m, mode)
            lo, hi = (m, hi) if w(t) <= width else (lo, m - 1)
        return self._q_cut(text, lo, mode)
    @staticmethod
    def _q_cut(t, n, mode):
        if mode == Qt.TextElideMode.ElideLeft:
            return "…" + t[len(t) - n:]
        if mode == Qt.TextElideMode.ElideMiddle:
            return t[:(n + 1) // 2] + "…" + t[len(t) - n // 2:]
        return t[:n] + "…"
    def boundingRect(self, *a):
        t = a[-1] if isinstance(a[-1], str) else a[0]
        return QRectF(0, -self.ascent(), self.horizontalAdvance(t), self.height())
    tightBoundingRect = boundingRect
    def size(self, _q_f, t): return QSizeF(max(self.horizontalAdvance(x) for x in t.split("\n")), self.height() * (t.count("\n") + 1))


class QFontMetrics(QFontMetricsF):
    _q_i = staticmethod(lambda v: round(v))

    def boundingRect(self, *a): return super().boundingRect(*a).toRect()


@enums
class QFontDatabase:
    @staticmethod
    def systemFont(k): return QFont("Consolas") if k == QFontDatabase.SystemFont.FixedFont else QFont()
    @staticmethod
    def addApplicationFont(_q_p): return 0
    @staticmethod
    def families(*_q_a): return [FAMILY, "Consolas"]
    @staticmethod
    def applicationFontFamilies(_q_i): return [FAMILY]


# ------------------------------------------------------------------ painting
@enums
class QGradient:
    def __init__(self, kind, v): self.kind, self.v, self.stops_ = kind, v, []
    def setColorAt(self, t, c): self.stops_.append((float(t), _q_color(c)))
    def setStops(self, s): self.stops_ = [(t, _q_color(c)) for t, c in s]
    def stops(self): return self.stops_
    def setSpread(self, _q_s): pass
    def css(self): return [self.kind, *self.v, [[t, c.css()] for t, c in sorted(self.stops_, key=lambda s: s[0])]]


def _q_pts(a):
    out = []
    for v in a:
        out += [v.x(), v.y()] if hasattr(v, "x") else [v]
    return out


class QLinearGradient(QGradient):
    def __init__(self, *a): super().__init__("l", _q_pts(a))


class QRadialGradient(QGradient):
    def __init__(self, *a):
        v = _q_pts(a)
        super().__init__("r", v[:3])


class QConicalGradient(QGradient):
    def __init__(self, *a): super().__init__("c", _q_pts(a))


class QBrush:
    def __init__(self, *a):
        self.c, self.s, self.g = QColor("#000000"), Qt.BrushStyle.NoBrush, None
        if a:
            v = a[0]
            self.s = a[1] if len(a) > 1 else Qt.BrushStyle.SolidPattern
            if isinstance(v, QBrush):
                self.c, self.s, self.g = v.c, v.s, v.g
            elif isinstance(v, QGradient):
                self.g = v
            elif isinstance(v, Qt.BrushStyle):
                self.s = v
            elif isinstance(v, (QPixmap, QImage)):
                pass
            else:
                self.c = _q_color(v)
    def color(self): return QColor(self.c)
    def setColor(self, c): self.c = _q_color(c)
    def style(self): return self.s
    def setStyle(self, s): self.s = s
    def css(self):
        if self.g is not None:
            return self.g.css()
        if self.s == Qt.BrushStyle.NoBrush:
            return 0
        if self.s in (Qt.BrushStyle.BDiagPattern, Qt.BrushStyle.FDiagPattern, Qt.BrushStyle.DiagCrossPattern):
            return ["h", self.s.name, self.c.css()]
        return self.c.css()


class QPen:
    def __init__(self, *a):
        self.c, self.wd, self.st, self.cap, self.join, self.dash, self.cos, self.off = QColor("#000000"), 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.BevelJoin, None, False, 0.0
        self.b = None
        if a:
            v = a[0]
            if isinstance(v, QPen):
                self.__dict__.update(v.__dict__)
            elif isinstance(v, Qt.PenStyle):
                self.st = v
            else:
                self.c = _q_color(v)
                if isinstance(v, QBrush) and v.g is not None:
                    self.b = v
        for v, k in zip(a[1:], ("wd", "st", "cap", "join")):
            setattr(self, k, v)
    def color(self): return QColor(self.c)
    def setColor(self, c): self.c = _q_color(c)
    def width(self): return round(self.wd)
    def widthF(self): return float(self.wd)
    def setWidthF(self, w): self.wd = w
    setWidth = setWidthF
    def style(self): return self.st
    def setStyle(self, s): self.st = s
    def setCapStyle(self, c): self.cap = c
    def setJoinStyle(self, j): self.join = j
    def setDashPattern(self, d): self.dash, self.st = list(d), Qt.PenStyle.CustomDashLine
    def setDashOffset(self, x): self.off, self.st = float(x), Qt.PenStyle.CustomDashLine
    def dashOffset(self): return self.off
    def setCosmetic(self, on): self.cos = on
    def setBrush(self, b): self.c = _q_color(b)
    def css(self):
        if self.st == Qt.PenStyle.NoPen:
            return 0
        w = self.wd or 1
        d = self.dash if self.st == Qt.PenStyle.CustomDashLine else {Qt.PenStyle.DashLine: [4, 2], Qt.PenStyle.DotLine: [1, 2], Qt.PenStyle.DashDotLine: [4, 2, 1, 2]}.get(self.st)
        return [self.b.css() if self.b else self.c.css(), w, list(d) if d else 0, {Qt.PenCapStyle.FlatCap: "butt", Qt.PenCapStyle.RoundCap: "round"}.get(self.cap, "square"),
                {Qt.PenJoinStyle.RoundJoin: "round", Qt.PenJoinStyle.MiterJoin: "miter"}.get(self.join, "bevel"), self.off if d else 0]  # (dashes in widths of the pen)


class QPolygonF(list):
    def __init__(self, *a):
        super().__init__(a[0] if a and not hasattr(a[0], "x") else a)
    def boundingRect(self):
        xs, ys = [p.x() for p in self], [p.y() for p in self]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)) if self else QRectF()
    def isEmpty(self): return not self


QPolygon = QPolygonF


def _q_arc_points(x, y, w, h, start, span):
    n = max(int(abs(span) / 6), 2)
    return [(x + w / 2 + w / 2 * math.cos(math.radians(start + span * i / n)), y + h / 2 - h / 2 * math.sin(math.radians(start + span * i / n))) for i in range(n + 1)]


@enums
class QPainterPath:
    """Sub-paths as a flat list: M x y | L x y | C x1 y1 x2 y2 x y | Z | T x y font text."""

    def __init__(self, *a):
        self.o, self.rule = [], Qt.FillRule.OddEvenFill
        if a and isinstance(a[0], QPainterPath):
            self.o, self.rule = list(a[0].o), a[0].rule
        elif a:
            self.moveTo(*a)

    def moveTo(self, *p): self.o += ["M", *_q_pts(p)]
    def lineTo(self, *p): self.o += ["L" if self.o else "M", *_q_pts(p)]
    def cubicTo(self, *p): self.o += ["C", *_q_pts(p)]
    def quadTo(self, *p):
        cx, cy, x, y = _q_pts(p)
        q = self.currentPosition()
        self.cubicTo(q.x() + 2 / 3 * (cx - q.x()), q.y() + 2 / 3 * (cy - q.y()), x + 2 / 3 * (cx - x), y + 2 / 3 * (cy - y), x, y)
    def closeSubpath(self): self.o.append("Z")
    def currentPosition(self): return QPointF(self.o[-2], self.o[-1]) if len(self.o) > 2 and self.o[-1] != "Z" else QPointF()
    def isEmpty(self): return not self.o
    def setFillRule(self, r): self.rule = r
    def addRect(self, *a):
        r = a[0] if len(a) == 1 else QRectF(*a)
        x, y, w, h = r.getRect()
        self.o += ["M", x, y, "L", x + w, y, "L", x + w, y + h, "L", x, y + h, "Z"]
    def addEllipse(self, *a):
        v = _q_pts(a)
        if len(a) == 1:
            x, y, w, h = a[0].getRect()
        elif len(v) == 4 and hasattr(a[0], "x"):
            x, y, w, h = v[0] - v[2], v[1] - v[3], 2 * v[2], 2 * v[3]
        else:
            x, y, w, h = v
        k, rx, ry = 0.5522847498, w / 2, h / 2
        cx, cy = x + rx, y + ry
        self.o += ["M", cx + rx, cy, "C", cx + rx, cy + k * ry, cx + k * rx, cy + ry, cx, cy + ry, "C", cx - k * rx, cy + ry, cx - rx, cy + k * ry, cx - rx, cy,
                   "C", cx - rx, cy - k * ry, cx - k * rx, cy - ry, cx, cy - ry, "C", cx + k * rx, cy - ry, cx + rx, cy - k * ry, cx + rx, cy, "Z"]
    def addRoundedRect(self, *a):
        r, (rx, ry) = (a[0], a[1:3]) if len(a) <= 4 else (QRectF(*a[:4]), a[4:6])
        x, y, w, h = r.getRect()
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        k = 0.4477
        self.o += ["M", x + rx, y, "L", x + w - rx, y, "C", x + w - k * rx, y, x + w, y + k * ry, x + w, y + ry, "L", x + w, y + h - ry, "C", x + w, y + h - k * ry, x + w - k * rx, y + h, x + w - rx, y + h,
                   "L", x + rx, y + h, "C", x + k * rx, y + h, x, y + h - k * ry, x, y + h - ry, "L", x, y + ry, "C", x, y + k * ry, x + k * rx, y, x + rx, y, "Z"]
    def addPolygon(self, poly):
        for i, p in enumerate(poly):
            self.o += ["L" if i else "M", p.x(), p.y()]
    def addPath(self, p): self.o += p.o
    connectPath = addPath
    def addText(self, *a):
        *p, f, t = a
        x, y = _q_pts(p)
        self.o += ["T", x, y, f.css(), t]
    def arcMoveTo(self, *a):
        r, ang = (a[0], a[1]) if len(a) == 2 else (QRectF(*a[:4]), a[4])
        self.o += ["M", *_q_arc_points(*r.getRect(), ang, 0)[0]]
    def arcTo(self, *a):
        r, s, d = a if len(a) == 3 else (QRectF(*a[:4]), a[4], a[5])
        for p in _q_arc_points(*r.getRect(), s, d):
            self.o += ["L" if self.o else "M", *p]
    def _q_seg(self):
        i, o = 0, self.o
        while i < len(o):
            n = {"M": 2, "L": 2, "C": 6, "Z": 0, "T": 4}[o[i]]
            yield o[i], o[i + 1:i + 1 + n]
            i += n + 1
    def translate(self, *d):
        dx, dy = _q_pts(d)
        out = []
        for k, v in self._q_seg():
            if k == "T":
                out += [k, v[0] + dx, v[1] + dy, v[2], v[3]]
            else:
                out += [k, *(c + (dy if j % 2 else dx) for j, c in enumerate(v))]
        self.o = out
    def translated(self, *d): p = QPainterPath(self); p.translate(*d); return p
    def _q_rings(self):
        rings, cur = [], []
        for k, v in self._q_seg():
            if k == "M":
                if cur: rings.append(cur)
                cur = [tuple(v)]
            elif k == "L":
                cur.append(tuple(v))
            elif k == "C":
                x0, y0 = cur[-1]
                for j in range(1, 9):
                    t = j / 8; u = 1 - t
                    cur.append((u**3 * x0 + 3 * u * u * t * v[0] + 3 * u * t * t * v[2] + t**3 * v[4], u**3 * y0 + 3 * u * u * t * v[1] + 3 * u * t * t * v[3] + t**3 * v[5]))
        if cur: rings.append(cur)
        return rings
    def boundingRect(self):
        p = [q for r in self._q_rings() for q in r]
        for k, v in self._q_seg():
            if k == "T":
                l, a, r, d = _q_ink(v[2], v[3])
                p += [(v[0] - l, v[1] - a), (v[0] + r, v[1] + d)]
        if not p:
            return QRectF()
        xs, ys = zip(*p)
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
    controlPointRect = boundingRect
    def _q_geom(self):
        from shapely.geometry import Polygon
        g = Polygon()
        for r in self._q_rings():
            if len(r) > 2:
                q = Polygon(r)
                g = g.symmetric_difference(q if q.is_valid else q.buffer(0))
        return g
    def _q_of(self, g):
        p = QPainterPath()
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and not q.is_empty:
                for ring in (q.exterior, *q.interiors):
                    c = list(ring.coords)[:-1]
                    for i, (x, y) in enumerate(c):
                        p.o += ["L" if i else "M", x, y]
                    p.o.append("Z")
        return p
    def subtracted(self, o): return self._q_of(self._q_geom().difference(o._q_geom()))
    def united(self, o): return self._q_of(self._q_geom().union(o._q_geom()))
    def intersected(self, o): return self._q_of(self._q_geom().intersection(o._q_geom()))
    def simplified(self): return self
    def contains(self, p):
        from shapely.geometry import Point
        return self._q_geom().contains(Point(p.x(), p.y()))
    def data(self): return [round(v, 3) if isinstance(v, float) else v for v in self.o]


def _q_ink(font, text):
    if bridge.WEB:
        import js
        return list(js.qtTextInk(font, text))
    px = float(font.split("px")[0].split()[-1])
    return 0, px * 0.7, bridge.text_width(font, text), 0


class QTransform:
    def __init__(self, *a): self.m = list(a[:6]) if len(a) >= 6 else [1, 0, 0, 1, 0, 0]


@enums
class QPainter:
    """Records what is painted on a widget or a picture."""

    def __init__(self, dev=None):
        self.dev = None
        if dev is not None:
            self.begin(dev)

    def begin(self, dev):
        self.dev, self.o = dev, []
        self._q_pen, self._q_brush, self._q_font, self._q_stack = QPen(), QBrush(), QFont(), []
        f = getattr(dev, "font", None)
        if f:
            self._q_font = f()
        if hasattr(dev, "_q_painted"):
            self.o = dev._q_painted
            dev._q_pr = getattr(dev, "_q_dpr", 1.0)  # (its scale counts while painting; one set later only changes the shown size)
        return True

    def end(self):
        if self.dev is not None and hasattr(self.dev, "_q_paint_done"):
            self.dev._q_paint_done()
        self.dev = None
        return True

    def isActive(self): return self.dev is not None
    def device(self): return self.dev
    def setRenderHint(self, *_q_a): pass
    setRenderHints = setCompositionMode = setRenderHint
    def setPen(self, *p):
        self._q_pen = p[0] if len(p) == 1 and isinstance(p[0], QPen) else QPen(*p)
        self.o.append(["pen", self._q_pen.css()])
    def pen(self): return QPen(self._q_pen)
    def setBrush(self, b):
        self._q_brush = QBrush(b)
        self.o.append(["brush", self._q_brush.css()])
    def brush(self): return QBrush(self._q_brush)
    def setFont(self, f):
        self._q_font = QFont(f)
        self.o.append(["font", self._q_font.css()])
    def font(self): return QFont(self._q_font)
    def fontMetrics(self): return QFontMetrics(self._q_font)
    def setOpacity(self, v): self.o.append(["alpha", v])
    def setBackgroundMode(self, *_q_a): pass
    def save(self): self._q_stack.append((self._q_pen, self._q_brush, self._q_font)); self.o.append(["save"])
    def restore(self): self._q_pen, self._q_brush, self._q_font = self._q_stack.pop(); self.o.append(["restore"])
    def translate(self, *a): self.o.append(["move", *_q_pts(a)])
    def rotate(self, d): self.o.append(["turn", d])
    def scale(self, x, y): self.o.append(["scale", x, y])
    def resetTransform(self): self.o.append(["reset"])
    def setTransform(self, t, *_q_a): self.o.append(["matrix", *t.m])
    def setClipRect(self, *a):
        p = QPainterPath(); p.addRect(*a); self.o.append(["clip", p.data()])
    def setClipPath(self, p, *_q_a): self.o.append(["clip", p.data()])
    def setClipping(self, _q_on): pass
    def _q_rect(self, a):
        if hasattr(a[0], "getRect"):
            return [*a[0].getRect()], a[1:]
        if hasattr(a[0], "x"):
            return [a[0].x(), a[0].y(), a[1].width(), a[1].height()], a[2:]
        return list(a[:4]), a[4:]
    def drawRect(self, *a): self.o.append(["rect", *self._q_rect(a)[0]])
    def drawRects(self, rs): [self.drawRect(r) for r in rs]
    def drawRoundedRect(self, *a):
        r, rest = self._q_rect(a); self.o.append(["round", *r, rest[0]])
    def drawEllipse(self, *a):
        if hasattr(a[0], "getRect") or len(a) == 4:
            (x, y, w, h), _ = self._q_rect(a)
            self.o.append(["oval", x + w / 2, y + h / 2, w / 2, h / 2])
        else:
            self.o.append(["oval", a[0].x(), a[0].y(), a[1], a[2]])
    def drawLine(self, *a):
        if len(a) == 1:
            a = (a[0].a, a[0].b)
        self.o.append(["line", *_q_pts(a)])
    def drawLines(self, ls): [self.drawLine(l) for l in ls]
    def drawPolyline(self, *a): self._q_poly(a, 0)
    def drawPolygon(self, *a): self._q_poly(a, 1)
    drawConvexPolygon = drawPolygon
    def _q_poly(self, a, close):
        pts = a[0] if len(a) in (1, 2) and not hasattr(a[0], "x") else a
        self.o.append(["poly", close, _q_pts(p for p in pts if hasattr(p, "x"))])
    def drawPoint(self, *a): x, y = _q_pts(a); self.o.append(["line", x, y, x + .01, y])
    def drawPath(self, p): self.o.append(["path", p.data(), 3])
    def fillPath(self, p, b): self.o.append(["path", p.data(), 1, QBrush(b).css()])
    def strokePath(self, p, pen): self.o.append(["path", p.data(), 2, pen.css()])
    def drawArc(self, *a):
        r, (s, d) = self._q_rect(a); self.o.append(["arc", *r, s / 16, d / 16, 0])
    def drawPie(self, *a):
        r, (s, d) = self._q_rect(a); self.o.append(["arc", *r, s / 16, d / 16, 1])
    def drawChord(self, *a):
        r, (s, d) = self._q_rect(a); self.o.append(["arc", *r, s / 16, d / 16, 2])
    def fillRect(self, *a):
        r, rest = self._q_rect(a); self.o.append(["fill", *r, QBrush(rest[0]).css()])
    def eraseRect(self, *a): self.o.append(["erase", *self._q_rect(a)[0]])
    def drawText(self, *a):
        if hasattr(a[0], "getRect") or (len(a) >= 6):
            r, rest = self._q_rect(a)
            fl, t = (int(rest[0]), rest[1]) if len(rest) > 1 else (0, rest[0])
            self.o.append(["box", *r, fl, t])
        else:
            *p, t = a
            self.o.append(["text", *_q_pts(p), t])
    def boundingRect(self, *a):
        r, rest = self._q_rect(a)
        t = rest[-1]
        return QRectF(r[0], r[1], bridge.text_width(self._q_font.css(), t), self.fontMetrics().height())
    def drawPixmap(self, *a): self._q_image(a)
    def drawImage(self, *a): self._q_image(a)
    def drawTiledPixmap(self, *a): pass
    def _q_image(self, a):
        im = next(v for v in a if isinstance(v, QPixmap))
        pre = a[:a.index(im)]
        if len(pre) == 1 and hasattr(pre[0], "getRect"):
            x, y, w, h = pre[0].getRect()
        else:
            v = _q_pts(pre)
            x, y = v[:2]
            w, h = v[2:4] if len(v) >= 4 else (im.width() / im._q_dpr, im.height() / im._q_dpr)
        self.o.append(["image", x, y, w, h, im._q_ref()])


@enums
class QStyleHintsStub:
    pass


# ------------------------------------------------------------------ pictures
_known: dict = {}  # key of a picture -> sent to the page


@enums
class QPixmap:
    """A picture: painted (a recording), a file (svg, png …) or raw pixels."""

    def __init__(self, *a):
        self._q_w = self._q_h = 0
        self._q_pr = 1.0
        self._q_dpr, self._q_painted, self._q_src, self._q_key, self._q_raw = 1.0, [], None, None, None
        if not a:
            return
        v = a[0]
        if isinstance(v, QPixmap):
            self.__dict__.update(v.__dict__)
            self._q_painted = list(v._q_painted)
        elif isinstance(v, str):
            self.load(v)
        elif isinstance(v, QSizeF):
            self._q_w, self._q_h = int(v.width()), int(v.height())
        elif isinstance(v, (int, float)):
            self._q_w, self._q_h = int(v), int(a[1])
        else:  # memory (Matplotlib): data, width, height, [bytes per line], format
            self._q_raw, self._q_w, self._q_h = v, a[1], a[2]

    def load(self, path, *_q_a):
        path = resource(path)
        if not os.path.isfile(path):
            return False
        with open(path, "rb") as f:
            return self.loadFromData(f.read())

    def loadFromData(self, data, *_q_a):
        self._q_src = bytes(data)
        self._q_w, self._q_h = _q_image_size(self._q_src)
        return self._q_w > 0

    @staticmethod
    def fromImage(i, *_q_a): return QPixmap(i)
    @staticmethod
    def fromData(d, *_q_a): p = QImage(); p.loadFromData(d); return p
    def toImage(self): return QImage(self)
    def width(self): return self._q_w
    def height(self): return self._q_h
    def size(self): return QSize(self._q_w, self._q_h)
    def rect(self): return QRect(0, 0, self._q_w, self._q_h)
    def isNull(self): return self._q_w <= 0 or self._q_h <= 0
    def devicePixelRatio(self): return self._q_dpr
    devicePixelRatioF = devicePixelRatio
    def setDevicePixelRatio(self, r): self._q_dpr = float(r)
    def fill(self, c=None):
        c = QColor(c if c is not None else "#ffffff")
        self._q_painted[:] = [] if c.alpha() == 0 else [["fill", 0, 0, self._q_w, self._q_h, c.css()]]
        self._q_key = None
    def mask(self): return self
    def createMaskFromColor(self, *_q_a): return self
    def setMask(self, _q_m): pass
    def cacheKey(self): return id(self)
    def bytesPerLine(self): return self._q_w * 4
    def copy(self, *_q_a): return type(self)(self)
    def convertToFormat(self, *_q_a): return self
    def scaled(self, *a):
        w, h = (a[0].width(), a[0].height()) if isinstance(a[0], QSizeF) else a[:2]
        keep = any(isinstance(x, Qt.AspectRatioMode) and x != Qt.AspectRatioMode.IgnoreAspectRatio for x in a)
        if keep and self._q_w:
            f = min(w / self._q_w, h / self._q_h); w, h = self._q_w * f, self._q_h * f
        p = type(self)(max(round(w), 1), max(round(h), 1))
        if self._q_src:  # (the same file, drawn smaller by the page)
            p._q_src = self._q_src
        else:
            q = QPainter(p); q.drawPixmap(0, 0, p._q_w, p._q_h, self); q.end()
        return p
    def scaledToWidth(self, w, *_q_a): return self.scaled(w, max(round(self._q_h * w / max(self._q_w, 1)), 1))
    def scaledToHeight(self, h, *_q_a): return self.scaled(max(round(self._q_w * h / max(self._q_h, 1)), 1), h)
    def save(self, path, *_q_a):
        if self._q_src:
            open(path, "wb").write(self._q_src)
            return True
        data = bridge.ask("png", self._q_ref()) if bridge.WEB else None
        if data:
            import base64
            open(path, "wb").write(base64.b64decode(data))
        return bool(data)
    def _q_paint_done(self): self._q_key = None
    def _q_ref(self):
        """Its key at the page (sent once)."""
        if self._q_raw is not None:
            return ["raw", bridge.attach(self._q_raw), self._q_w, self._q_h]
        if self._q_key is None:
            spec = {"w": self._q_w, "h": self._q_h, "r": self._q_pr}
            h = hashlib.md5(self._q_src) if self._q_src else hashlib.md5(repr(self._q_painted).encode())
            h.update(repr(spec).encode())
            self._q_key = h.hexdigest()[:16]
            if self._q_key not in _known:
                _known[self._q_key] = True
                if self._q_src:
                    spec["b"] = bridge.attach(self._q_src)
                    spec["m"] = "image/svg+xml" if _q_is_svg(self._q_src) else "image/png" if self._q_src[:4] == b"\x89PNG" else "image/jpeg"
                else:
                    spec["o"] = self._q_painted
                bridge.send("pix", self._q_key, spec)
        return self._q_key


class QImage(QPixmap):
    pass


enums(QImage)


def _q_is_svg(b):
    return b"<svg" in b[:2000]


def _q_image_size(b):
    if b[:4] == b"\x89PNG":
        return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
    if _q_is_svg(b):
        head = re.search(rb"<svg[^>]*>", b, re.S)[0].decode("utf-8", "replace")
        w, h = (re.search(rf'\b{k}="([\d.]+)', head) for k in ("width", "height"))
        vb = re.search(r'viewBox="([^"]+)"', head)
        if vb:
            v = [float(x) for x in re.split(r"[ ,]+", vb[1].strip())]
        return (round(float(w[1])), round(float(h[1]))) if w and h else (round(v[2]), round(v[3])) if vb else (100, 100)
    i = 2
    while b[:2] == b"\xff\xd8" and i < len(b) - 9:
        if b[i + 1] in range(0xC0, 0xC4):
            return int.from_bytes(b[i + 7:i + 9], "big"), int.from_bytes(b[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(b[i + 2:i + 4], "big")
    return 0, 0


class QIconEngine:
    def __init__(self): pass


@enums
class QIcon:
    def __init__(self, *a):
        self.p, self.file, self.engine = None, None, None
        if a and isinstance(a[0], QIcon):
            self.p, self.file, self.engine, self._q_off = a[0].p, a[0].file, a[0].engine, a[0]._q_off
        elif a and isinstance(a[0], QPixmap):
            self.p = a[0]
        elif a and isinstance(a[0], str):
            self.file = a[0]
        elif a and a[0] is not None:
            self.engine = a[0]
    def isNull(self): return self.p is None and self.engine is None and not (self.file and os.path.isfile(resource(self.file)))
    _q_off = None  # the picture of a disabled button
    def addPixmap(self, p, mode=0, *_q_a):
        if int(mode) == 1: self._q_off = p
        else: self.p = p
    def addFile(self, f, *_q_a): self.file = f
    def availableSizes(self, *_q_a): return []
    def pixmap(self, *a):
        w, h = (a[0].width(), a[0].height()) if isinstance(a[0], QSizeF) else (a[0], a[1] if len(a) > 1 and isinstance(a[1], int) else a[0])
        if self.engine is not None:
            r = bridge.dpr or 1
            return self.engine.pixmap(QSize(round(w * r), round(h * r)), QIcon.Mode.Normal, QIcon.State.Off)
        src = self._q_off if self._q_off is not None and len(a) > 1 and a[1] is QIcon.Mode.Disabled else self.p or (QPixmap(self.file) if self.file else QPixmap())
        if src.isNull():
            return QPixmap()
        p = QPixmap(src)
        f = max(src._q_w / w, src._q_h / h)  # (shown w × h: the picture keeps its own resolution)
        p._q_dpr, p._q_key = f, None
        return p
    def paint(self, p, *a):
        """Into the rectangle (QRect or x, y, w, h), in the middle of it, its shape kept."""
        if hasattr(a[0], "getRect"): (x, y, w, h), a = a[0].getRect(), a[1:]
        else: (x, y, w, h), a = a[:4], a[4:]
        if self.isNull() or w <= 0 or h <= 0: return
        im = self.pixmap(QSize(round(w), round(h)), a[1] if len(a) > 1 else QIcon.Mode.Normal)
        if im.isNull(): return
        iw, ih = im.width() / im._q_dpr, im.height() / im._q_dpr
        p.drawPixmap(QRectF(x + (w - iw) / 2, y + (h - ih) / 2, iw, ih), im, QRectF(0, 0, im.width(), im.height()))
    @staticmethod
    def fromTheme(*_q_a): return QIcon()
    @staticmethod
    def hasThemeIcon(_q_n): return False


class QCursor:
    _q_pos = QPoint(0, 0)
    def __init__(self, shape=0, *_q_a): self.s = shape
    def shape(self): return self.s
    @staticmethod
    def pos(*_q_a): return QCursor._q_pos
    @staticmethod
    def setPos(*_q_a): pass


# ------------------------------------------------------------------ input events
class QInputEvent(QEvent):
    def __init__(self, type_=None, mods=0): super().__init__(type_); self._q_m = Qt.KeyboardModifier(mods)
    def modifiers(self): return self._q_m
    def timestamp(self): return 0


class QSinglePointEvent(QInputEvent):
    def __init__(self, type_, pos=None, gpos=None, button=0, buttons=0, mods=0):
        super().__init__(type_, mods)
        self._q_p, self._q_g = QPointF(pos or QPointF()), QPointF(gpos or QPointF())
        self._q_b, self._q_bs = Qt.MouseButton(button), Qt.MouseButton(buttons)
    def position(self): return QPointF(self._q_p)
    def globalPosition(self): return QPointF(self._q_g)
    scenePosition = globalPosition
    def pos(self): return self._q_p.toPoint()
    def globalPos(self): return self._q_g.toPoint()
    def localPos(self): return self.position()
    def x(self): return self.pos().x()
    def y(self): return self.pos().y()
    def button(self): return self._q_b
    def buttons(self): return self._q_bs


class QMouseEvent(QSinglePointEvent): pass
class QEnterEvent(QSinglePointEvent): pass
class QHoverEvent(QSinglePointEvent): pass


class QWheelEvent(QSinglePointEvent):
    def __init__(self, pos, gpos, dx, dy, buttons=0, mods=0):
        super().__init__(QEvent.Type.Wheel, pos, gpos, 0, buttons, mods); self._q_d = QPoint(round(dx), round(dy))
    def angleDelta(self): return self._q_d
    def pixelDelta(self): return QPoint()


class QHelpEvent(QEvent):
    def __init__(self, pos, gpos): super().__init__(QEvent.Type.ToolTip); self._q_p, self._q_g = QPoint(pos.x(), pos.y()), QPoint(gpos.x(), gpos.y())
    def pos(self): return self._q_p
    def globalPos(self): return self._q_g


class QKeyEvent(QInputEvent):
    def __init__(self, type_, key, mods=0, text="", rep=False):
        super().__init__(type_, mods); self._q_k, self._q_t, self._q_r = key, text, rep
    def key(self): return self._q_k
    def text(self): return self._q_t
    def isAutoRepeat(self): return self._q_r
    def matches(self, std): return QKeySequence(std).matches_event(self)


class QFocusEvent(QEvent):
    def __init__(self, type_, reason): super().__init__(type_); self._q_rs = reason
    def reason(self): return self._q_rs
    def gotFocus(self): return self._q_type == QEvent.Type.FocusIn


class QResizeEvent(QEvent):
    def __init__(self, size, old): super().__init__(QEvent.Type.Resize); self._q_s, self._q_o = size, old
    def size(self): return self._q_s
    def oldSize(self): return self._q_o


class QPaintEvent(QEvent):
    def __init__(self, rect): super().__init__(QEvent.Type.Paint); self._q_rc = rect
    def rect(self): return self._q_rc


class QShowEvent(QEvent):
    def __init__(self): super().__init__(QEvent.Type.Show)


class QHideEvent(QEvent):
    def __init__(self): super().__init__(QEvent.Type.Hide)


class QCloseEvent(QEvent):
    def __init__(self): super().__init__(QEvent.Type.Close)


class QMoveEvent(QEvent): pass


class QChildEvent(QEvent):
    def __init__(self, t, c): super().__init__(t); self._q_c = c
    def child(self): return self._q_c


_KEYS = {"esc": "Escape", "del": "Delete", "ins": "Insert", "pgup": "PageUp", "pgdown": "PageDown", "return": "Return", "enter": "Enter", "space": "Space"}


@enums
class QKeySequence:
    _STD = {"Find": "Ctrl+F", "Copy": "Ctrl+C", "Paste": "Ctrl+V", "Cut": "Ctrl+X", "Undo": "Ctrl+Z", "Redo": "Ctrl+Y", "SelectAll": "Ctrl+A", "Open": "Ctrl+O", "Save": "Ctrl+S", "New": "Ctrl+N",
            "Delete": "Del", "Close": "Ctrl+F4", "Quit": "Ctrl+Q", "HelpContents": "F1", "Refresh": "F5", "Cancel": "Esc", "SaveAs": "Ctrl+Shift+S"}

    def __init__(self, v="", *_q_a):
        if isinstance(v, QKeySequence):
            v = v.t
        elif isinstance(v, QKeySequence.StandardKey):
            v = self._STD.get(v.name, "")
        elif isinstance(v, int):
            k = v & 0x01ffffff
            v = "+".join([n for b, n in ((0x04000000, "Ctrl"), (0x02000000, "Shift"), (0x08000000, "Alt")) if v & b] + [Qt.Key(k).name[4:]])
        self.t = v

    def toString(self, *_q_a): return self.t
    def isEmpty(self): return not self.t

    def matches_event(self, e):
        *mods, k = self.t.split("+") if self.t else [""]
        want = sum({"ctrl": 0x04000000, "shift": 0x02000000, "alt": 0x08000000}[m.lower()] for m in mods)
        k = _KEYS.get(k.lower(), k)
        key = getattr(Qt.Key, "Key_" + (k.upper() if len(k) == 1 else k), None)
        return key == e.key() and int(e.modifiers()) & 0x0e000000 == want


@enums
class QAction(QObject):
    triggered = Signal(bool)
    toggled = Signal(bool)
    changed = Signal()
    hovered = Signal()

    def __init__(self, *a, **kw):
        self._q_text, self._q_icon, self._q_ck, self._q_on, self._q_en, self._q_vis, self._q_sep, self._q_menu, self._q_tip, self._q_data, self._q_key, self._q_font = "", None, False, False, True, True, False, None, "", None, None, None
        par = None
        for v in a:
            if isinstance(v, str): self._q_text = v
            elif isinstance(v, QIcon): self._q_icon = v
            elif isinstance(v, QObject): par = v
        super().__init__(par, **kw)

    def _q_ch(self):
        self.changed.emit()
        for h in self.__dict__.get("_hosts", ()):
            h._q_dirt()

    def text(self): return self._q_text
    def setText(self, t): self._q_text = t; self._q_ch()
    def icon(self): return self._q_icon or QIcon()
    def setIcon(self, i): self._q_icon = i; self._q_ch()
    def setIconText(self, _q_t): pass
    def isCheckable(self): return self._q_ck
    def setCheckable(self, on): self._q_ck = on; self._q_ch()
    def isChecked(self): return self._q_on
    def setChecked(self, on):
        if self._q_ck and bool(on) != self._q_on:
            self._q_on = bool(on); self._q_ch(); self.toggled.emit(self._q_on)
    def toggle(self): self.setChecked(not self._q_on)
    def isEnabled(self): return self._q_en
    def setEnabled(self, on): self._q_en = bool(on); self._q_ch()
    def setDisabled(self, on): self.setEnabled(not on)
    def isVisible(self): return self._q_vis
    def setVisible(self, on): self._q_vis = bool(on); self._q_ch()
    def isSeparator(self): return self._q_sep
    def setSeparator(self, on): self._q_sep = on
    def setToolTip(self, t): self._q_tip = t; self._q_ch()
    def toolTip(self): return self._q_tip or self._q_text
    def setStatusTip(self, _q_t): pass
    def setWhatsThis(self, _q_t): pass
    def data(self): return self._q_data
    def setData(self, d): self._q_data = d
    def menu(self): return self._q_menu
    def setMenu(self, m): self._q_menu = m
    def setShortcut(self, k): self._q_key = QKeySequence(k)
    def setShortcuts(self, k): pass
    def shortcut(self): return self._q_key or QKeySequence()
    def setFont(self, f): self._q_font = f
    def setActionGroup(self, g): g.addAction(self)
    def setMenuRole(self, *_q_a): pass
    def trigger(self):
        if self._q_en:
            if self._q_ck:
                g = self.__dict__.get("_q_group")
                self.setChecked(True if g and g._q_ex else not self._q_on)
            self.triggered.emit(self._q_on)
    def activate(self, *_q_a): self.trigger()


class QActionGroup(QObject):
    triggered = Signal(object)
    def __init__(self, parent=None): super().__init__(parent); self._q_acts, self._q_ex = [], True
    def setExclusive(self, on): self._q_ex = on
    def addAction(self, a):
        self._q_acts.append(a); a._q_group = self
        a.toggled.connect(lambda on: on and self._q_ex and [x.setChecked(False) for x in self._q_acts if x is not a])
        a.triggered.connect(lambda *_: self.triggered.emit(a))
        return a
    def actions(self): return list(self._q_acts)
    def checkedAction(self): return next((a for a in self._q_acts if a._q_on), None)


class QShortcut(QObject):
    activated = Signal()
    activatedAmbiguously = Signal()

    def __init__(self, *a, **kw):
        par = next((v for v in a if isinstance(v, QObject)), None)
        key = next((v for v in a if not isinstance(v, QObject) and not callable(v)), "")
        self._q_key, self._q_en, self._q_ctx = QKeySequence(key), True, Qt.ShortcutContext.WindowShortcut
        super().__init__(par, **kw)
        for v in a:
            if callable(v) and not isinstance(v, QObject):
                self.activated.connect(v)
        QShortcut._q_all.append(self)
        bridge.send("keys", [s._q_key.t for s in QShortcut._q_all if not s._q_deleted])
    _q_all: list = []
    def setKey(self, k): self._q_key = QKeySequence(k)
    def key(self): return self._q_key
    def setEnabled(self, on): self._q_en = on
    def setContext(self, c): self._q_ctx = c
    def setAutoRepeat(self, _q_on): pass


@enums
class QValidator(QObject):
    def validate(self, t, p): return QValidator.State.Acceptable, t, p
    def fixup(self, t): return t


class QDoubleValidator(QValidator):
    def __init__(self, *a): super().__init__(next((v for v in a if isinstance(v, QObject)), None))


QIntValidator = QRegularExpressionValidator = QDoubleValidator


# ------------------------------------------------------------------ application, screen, clipboard
class QScreen(QObject):
    physicalDotsPerInchChanged = Signal(float)
    logicalDotsPerInchChanged = Signal(float)
    def availableGeometry(self): return QRect(0, 0, *bridge.screen)
    geometry = availableVirtualGeometry = availableGeometry
    def size(self): return QSize(*bridge.screen)
    def devicePixelRatio(self): return bridge.dpr
    def logicalDotsPerInch(self): return 96.0
    physicalDotsPerInch = logicalDotsPerInch
    def name(self): return "browser"


_q_screen = QScreen()


class QWindow(QObject):
    screenChanged = Signal(object)
    def screen(self): return _q_screen
    def devicePixelRatio(self): return bridge.dpr


class QStyleHints(QObject):
    colorSchemeChanged = Signal(object)
    scheme = "light"
    def colorScheme(self): return Qt.ColorScheme.Dark if QStyleHints.scheme == "dark" else Qt.ColorScheme.Light
    def cursorFlashTime(self): return 1000
    def startDragDistance(self): return 10


_q_hints = QStyleHints()


class QClipboard(QObject):
    dataChanged = Signal()
    _q_t = ""
    def setText(self, t, *_q_a): self._q_t = t; bridge.send("copy", t)
    def text(self, *_q_a): return self._q_t
    def setPixmap(self, p, *_q_a): bridge.send("copypix", p._q_ref())
    setImage = setPixmap
    def mimeData(self): from .QtCore import QMimeData; m = QMimeData(); m.setText(self._q_t); return m


_q_clip = QClipboard()


class QGuiApplication(QCoreApplication):
    primaryScreenChanged = Signal(object)
    screenAdded = Signal(object)
    screenRemoved = Signal(object)
    paletteChanged = Signal(object)
    _q_palette = QPalette()
    _q_font = QFont()
    _q_mods = 0
    _q_icon = None
    @staticmethod
    def primaryScreen(): return _q_screen
    @staticmethod
    def screens(): return [_q_screen]
    @staticmethod
    def screenAt(_q_p): return _q_screen
    @staticmethod
    def styleHints(): return _q_hints
    @staticmethod
    def clipboard(): return _q_clip
    @staticmethod
    def platformName(): return "browser"
    @staticmethod
    def keyboardModifiers(): return Qt.KeyboardModifier(QGuiApplication._q_mods)
    queryKeyboardModifiers = keyboardModifiers
    @staticmethod
    def mouseButtons(): return Qt.MouseButton(0)
    @staticmethod
    def setOverrideCursor(c): bridge.send("cursor", int(c.s if isinstance(c, QCursor) else c))
    changeOverrideCursor = setOverrideCursor
    @staticmethod
    def restoreOverrideCursor(): bridge.send("cursor", -1)
    @staticmethod
    def setWindowIcon(i): QGuiApplication._q_icon = i
    @staticmethod
    def setApplicationDisplayName(_q_n): pass
    @staticmethod
    def setDesktopFileName(_q_n): pass
    @staticmethod
    def setHighDpiScaleFactorRoundingPolicy(_q_p): pass


class QDesktopServices:
    @staticmethod
    def openUrl(u):
        u = QUrl(u)
        if u.isLocalFile():
            import app_window
            return app_window._open_local(u.toLocalFile())
        bridge.send("url", u.toString())
        return True


# ------------------------------------------------------------------ text documents
@enums
class QTextOption:
    def __init__(self, *_q_a): self.w = None
    def setWrapMode(self, m): self.w = m


@enums
class QTextFormat: pass


@enums
class QTextCharFormat(QTextFormat):
    def __init__(self): self.fg = None
    def setForeground(self, b): self.fg = QBrush(b).css()
    def setFontWeight(self, _q_w): pass


@enums
class QTextCursor:
    def __init__(self, *_q_a): pass
    def movePosition(self, *_q_a): return True


@enums
class QTextDocument(QObject):
    contentsChanged = Signal()
    def __init__(self, *a):
        super().__init__(next((v for v in a if isinstance(v, QObject)), None)); self._q_html, self._q_w, self._q_f, self._q_m, self._q_opt = "", -1, QFont(), 4.0, None
    def setHtml(self, h): self._q_html = h
    def toHtml(self): return self._q_html
    def setPlainText(self, t): import html; self._q_html = html.escape(t).replace("\n", "<br>")
    def toPlainText(self): return re.sub(r"<[^>]+>", "", self._q_html)
    def setTextWidth(self, w): self._q_w = w
    def textWidth(self): return self._q_w
    def setDefaultFont(self, f): self._q_f = QFont(f)
    def defaultFont(self): return self._q_f
    def setDocumentMargin(self, m): self._q_m = m
    def documentMargin(self): return self._q_m
    def setDefaultTextOption(self, o): self._q_opt = o
    def setDefaultStyleSheet(self, _q_s): pass
    def setMaximumBlockCount(self, _q_n): pass
    def blockCount(self): return self._q_html.count("<br") + 1
    def isEmpty(self): return not self._q_html
    def size(self):
        s = bridge.ask("doc", self._q_html, self._q_w, self._q_f.css()) or [200, 20]
        return QSizeF(s[0] + 2 * self._q_m, s[1] + 2 * self._q_m)
    def idealWidth(self): return self.size().width()
    def drawContents(self, p, *_q_a): p.o.append(["html", self._q_html, self._q_w])


class QFileOpenEvent(QEvent): pass


@enums
class QSurfaceFormat:
    _q_d = None
    def setSamples(self, _q_n): pass
    setDepthBufferSize = setVersion = setProfile = setSwapInterval = lambda self, *_q_a: None
    @staticmethod
    def setDefaultFormat(_q_f): pass
    @staticmethod
    def defaultFormat(): return QSurfaceFormat()


class QVector3D:
    def __init__(self, x=0, y=0, z=0):
        if hasattr(x, "x"): x, y, z = x.x(), x.y(), x.z()
        self._q_v = [float(x), float(y), float(z)]
    def x(self): return self._q_v[0]
    def y(self): return self._q_v[1]
    def z(self): return self._q_v[2]
