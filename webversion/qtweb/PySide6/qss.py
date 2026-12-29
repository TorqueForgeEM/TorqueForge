"""Qt style sheets as CSS for the page. Types become classes that count like CSS types, ``#name`` counts like an id, sub-controls
(``::tab``) are elements with the class ``x-tab``."""
import functools
import os
import re

app_sheet = ""
_q_fonts: dict = {}
_ONLY_QT = {"subcontrol-origin", "subcontrol-position", "selection-color", "spacing", "show-decoration-selected", "outline"}


def convert(css, wid):
    """The sheet of the application (``wid`` 0) or of the widget ``wid`` (it and what is in it)."""
    return _convert(css, wid)


@functools.lru_cache(maxsize=4000)
def _convert(css, wid):
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S).strip()
    if not css:
        return ""
    me = f'[data-i="{wid}"]' * 3
    if "{" not in css:
        d = _q_decl(css)
        return f"{me},{me} .QWidget{{{d}}}" if d else ""
    out = []
    for sels, decl in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for s in sels.split(","):
            s = s.strip()
            if not s or s.startswith("QScrollBar"):
                continue
            t = _q_sel(s)
            title = "::title" in s
            d = _q_decl(decl, "::" in s and not title)
            if not d:
                continue
            if wid:
                out.append(f"{me} {t}{{{d}}}")
                first = _q_sel(s, me)
                out.append(f"{first}{{{d}}}")
            else:
                out.append(f"{t}{{{d}}}")
    return "\n".join(out)


_STATE = {"hover": ":hover", "focus": ":focus-within", "checked": ".checked", "unchecked": ":not(.checked)", "disabled": ":is(.disabled,.disabled *)", "enabled": ":not(:is(.disabled,.disabled *))", "selected": ".selected", "pressed": ":active", "horizontal": ".horizontal",
          "vertical": ".vertical", "on": ".checked", "off": ":not(.checked)", "first": ":first-child", "last": ":last-child", "read-only": ".readonly", "open": ".checked"}


def _q_sel(s, me=""):
    parts = re.split(r"(\s*>\s*|\s+)", s)
    out = []
    for k, p in enumerate(parts):
        if k % 2:
            out.append(">" if ">" in p else " ")
            continue
        sub = ""
        if "::" in p:
            p, sub = p.split("::", 1)
        t = "" if k or not me else me
        m = re.match(r"(\*|\.?[A-Za-z_][\w-]*)?(.*)$", p)
        name, rest = m[1], m[2]
        t += f":is(*,_):where(.{name.lstrip('.')})" if name and name != "*" else ""
        states = ""
        for tok in re.findall(r"#[\w-]+|\[[^\]]+\]|:!?[\w-]+", rest):
            if tok[0] == "#":
                t += f':is([data-n="{tok[1:]}"],#_)'
            elif tok[0] == "[":
                a, v = re.match(r'\[\s*([\w-]+)\s*[~|]?=\s*"?([^"\]]*)"?\s*\]', tok).groups()
                t += f'[data-q-{a.lower()}="{v}"]'
            else:
                states += _q_state(tok)
        t += states
        if sub:
            n, *st = sub.split(":")
            host = [x for x in st if n != "item" and (n == "indicator" or x.lstrip("!") in ("disabled", "enabled"))]  # (states of the widget, not of the part)
            t = (t or "*") + "".join(_q_state(":" + x) for x in host) + (" > " if n in ("pane", "tab-bar", "tab", "title") else " ") + f".x-{n}" + "".join(_q_state(":" + x) for x in st if x not in host)
        out.append(t or "*")
    return "".join(out)


def _q_state(tok):
    n = tok[1:]
    if n.startswith("!"):
        c = _STATE.get(n[1:], "")
        return f":not({c})" if c and not c.startswith(":not") else ""
    return _STATE.get(n, "")


def _q_decl(d, sub=False):
    from .QtCore import resource
    from .QtGui import QColor
    out = []
    for item in re.split(r";(?![^(]*\))", d):
        k, _, v = item.partition(":")
        k, v = k.strip().lower(), v.strip()
        if not k or not v or k in _ONLY_QT or (k in ("top", "left", "right", "bottom") and not sub and "left:11px" not in d):
            if k == "selection-color":
                out.append(f"--sel-fg:{v}")
            continue
        v = re.sub(r"palette\((\w+)\)", lambda m: _q_palette(m[1]), v)
        v = re.sub(r"rgba\(([^,()]+),([^,()]+),([^,()]+),\s*(\d+)\s*\)", lambda m: f"rgba({m[1]},{m[2]},{m[3]},{int(m[4]) / 255:.4g})", v)  # (Qt: 0–255)
        v = re.sub(r"#([0-9a-fA-F]{8})\b", lambda m: QColor("#" + m[1]).css(), v)
        if k == "selection-background-color": k = "--sel-bg"
        elif k == "alternate-background-color": k = "--alt"
        elif k == "gridline-color": k = "--grid"
        elif k == "image":
            m = re.match(r"url\(([^)]+)\)", v)
            f = resource(m[1].strip("\"'")) if m else None
            if f and os.path.isfile(f):
                import base64
                v = f'url("data:image/svg+xml;base64,{base64.b64encode(open(f, "rb").read()).decode()}") center/contain no-repeat'
                out.append("background-image:" + v.split(" center")[0]); out.append("background-position:center;background-repeat:no-repeat")
            else:
                out.append("background-image:none")
            continue
        elif k == "qproperty-alignment": continue
        elif k in ("min-height", "min-width") and not sub: k = "--mh" if k == "min-height" else "--mw"  # (Qt: of the content; the page adds the frame)
        if k == "text-align": k = "justify-content"; v = {"left": "flex-start", "right": "flex-end"}.get(v, v)
        out.append(f"{k}:{v}")
    return ";".join(out)


def _q_palette(role):
    from .QtGui import QGuiApplication
    b = getattr(QGuiApplication._q_palette, role.replace("-", ""), None)
    return b().color().css() if b else "#808080"


def theme_vars(pal):
    """Colours of the default looks (what the sheet does not say)."""
    from .QtGui import QGuiApplication, QPalette
    R = QPalette.ColorRole
    v = {k: pal.color(r).css() for k, r in dict(win=R.Window, text=R.WindowText, base=R.Base, alt=R.AlternateBase, btn=R.Button, hi=R.Highlight, hitext=R.HighlightedText, link=R.Link, mid=R.Mid, ph=R.PlaceholderText).items()}
    m = re.search(r"QScrollBar::handle:vertical\s*\{\s*background:([^;]+)", app_sheet)
    v["thumb"] = m[1] if m else "#9aa5b5"
    v["line"] = v["thumb"]
    v["font"] = QGuiApplication._q_font.css()
    dark = pal.color(R.Window).value() < 128  # (plain tool buttons as Fusion draws them: shading and edge)
    mix = lambda n, c: f"color-mix(in srgb, {v['btn']} {n}%, {c})"
    v["tb0"], v["tb1"], v["tbc"], v["edge"] = ((mix(84, "#fff"), mix(93, "#fff"), mix(95, "#fff"), mix(78, "#fff")) if dark
                                             else (v["btn"], mix(98, "#000"), mix(91, "#000"), "#aeb0b3"))
    return v


def font_of(w):
    """The font of a widget as the sheets set it (sizes and weight of ``#name`` rules)."""
    from .QtGui import QFont
    f = w.font()
    key = (w._q_name, type(w), w._q_css, f.css())
    hit = _q_fonts.get(key)
    if hit is None:
        g = QFont(f)
        rules = _font_rules(app_sheet)
        names = {c.__name__ for c in type(w).__mro__}
        for cls, name, size, bold in rules:
            if cls in names and (name is None or name == w._q_name):
                if size: g.setPixelSize(size)
                if bold is not None: g.setBold(bold)
        m = re.search(r"font-size:\s*([\d.]+)(px|pt)", w._q_css)
        if m: g.setPixelSize(round(float(m[1]) * (1 if m[2] == "px" else 96 / 72)))
        if re.search(r"font-weight:\s*(bold|[6-9]00)", w._q_css): g.setBold(True)
        hit = _q_fonts[key] = g
    return hit


@functools.lru_cache(maxsize=8)
def _font_rules(css):
    out = []
    for sels, decl in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        s = re.search(r"font-size:\s*([\d.]+)px", decl)
        b = re.search(r"font-weight:\s*(\w+)", decl)
        if s or b:
            for x in sels.split(","):
                m = re.fullmatch(r"\s*(\w+)(?:#(\w+))?\s*", x)
                if m: out.append((m[1], m[2], int(float(s[1])) if s else None, b[1] == "bold" if b else None))
    return out
