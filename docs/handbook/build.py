"""Build the TorqueForge documentation: the help shown in the program (``torqueforge/help``) and, with ``--pdf``, a PDF
of each book.

    .venv/Scripts/python.exe docs/handbook/build.py               # the help of the program
    .venv/Scripts/python.exe docs/handbook/build.py --figures     # first (re)draw the figures (make_figures.py)
    .venv/Scripts/python.exe docs/handbook/build.py --pdf         # also docs/handbook/TorqueForge_Handbuch.pdf …

Sources (``book.json`` lists them in order)
-------------------------------------------
* Handbook (German): ``docs/handbook/chapters/*.html`` – HTML fragments, one per chapter, starting with ``<h1>``;
  ``<h2>``/``<h3>`` are its sections. Figures in ``docs/handbook/figures``.
* TorqueForge 3D (English): ``docs/3d/pdf/chapters/*.html`` (the conventions of ``docs/3d/pdf/build_pdf.py``).
* Scripting (English): the Markdown files ``docs/scripting/*.md`` (headings, paragraphs, lists, tables, code).
* The parameter reference (``900_parameter``) is generated here from the ``Param`` definitions of the program – every
  input with its help text, default, choices and its name in the scripting API; every "?" of the program links to its
  entry (``p-<key>``).

Markup of the chapters
----------------------
* ``id="…"`` on a heading, a figure (``<div class="figure" id="…"><img src="figures/x.png" width="80%"><p
  class="caption">…</p></div>``), a table caption (``<p class="tcaption" id="…">``) or an equation is a target;
  ``{ref:ID}`` in the text becomes the linked number (chapter, section, figure, table or equation (n)).
* Math is TeX: inline ``<span class="m">\\hat I_s</span>``, display ``<div class="eq" id="eq-x">…</div>``
  (``class="eq align"``: one line per ``\\\\``, ``&`` ignored). Simple inline math is set as text, the rest drawn with
  Matplotlib's mathtext (``torqueforge/help/math``).
* Boxes: ``<div class="note"><p class="boxtitle">Hinweis</p>…</div>`` (also ``assume``).
* Code: ``<pre class="code">…</pre>``.

Output: ``torqueforge/help/<book>/<chapter>.html`` (Qt rich text, shown by ``torqueforge.gui.help_viewer``),
``toc.json`` (books, parts, chapters, sections), ``search.json`` (text per section) and ``params.json`` (input key →
link). The output is committed: the program needs no build step.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "torqueforge" / "help"
MATH = OUT / "math"
MATH_DPI = 192  # math images at 2 × 96 dpi (sharp on high-dpi screens), shown at half their pixel size
CSS_PX_PER_IMG_PX = 96.0 / MATH_DPI
TEXT_COLOR = "#1f2937"

sys.path.insert(0, str(ROOT))


# =========================================================================================================== math
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
         "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
         "xi": "ξ", "pi": "π", "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "ϕ",
         "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
         "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}
SYMBOLS = {"cdot": "·", "times": "×", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠",
           "approx": "≈", "pm": "±", "mp": "∓", "to": "→", "rightarrow": "→", "leftarrow": "←", "mapsto": "↦",
           "leftrightarrow": "↔", "Rightarrow": "⇒", "infty": "∞", "in": "∈", "notin": "∉", "partial": "∂",
           "nabla": "∇", "propto": "∝", "ldots": "…", "dots": "…", "cdots": "⋯", "parallel": "∥", "perp": "⊥",
           "circ": "∘", "odot": "⊙", "forall": "∀", "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋",
           "lceil": "⌈", "rceil": "⌉", "mid": "|", "vert": "|", "lvert": "|", "rvert": "|", "Vert": "‖",
           "sim": "∼", "equiv": "≡", "checkmark": "✓", "circlearrowright": "↻", "%": "%", "{": "{", "}": "}",
           "#": "#", "&": "&amp;", "_": "_", "prime": "′", "ast": "∗", "star": "⋆", "deg": "°"}
FUNCS = {"sin", "cos", "tan", "cot", "arcsin", "arccos", "arctan", "atan", "sinh", "cosh", "tanh", "ln", "log", "exp",
         "max", "min", "arg", "gcd", "det", "sgn", "Re", "Im", "lim", "sup", "inf", "mod", "bmod"}
ACCENTS = {"hat": "\u0302", "widehat": "\u0302", "bar": "\u0305", "overline": "\u0305", "tilde": "\u0303",
           "widetilde": "\u0303", "dot": "\u0307", "ddot": "\u0308", "vec": "\u20d7"}
SPACES = {",": "&#8239;", ";": "&#8197;", ":": "&#8197;", "!": "", " ": " ", "quad": "&emsp;", "qquad": "&emsp;&emsp;"}


class _NoText(Exception):
    """The inline formula is not set as text (drawn as an image)."""


def _group(tokens: list, i: int) -> tuple[list, int]:
    """The argument starting at tokens[i] (after spaces): a {…} group or a single token."""
    while i < len(tokens) and tokens[i].isspace():
        i += 1
    if i >= len(tokens):
        raise _NoText
    if tokens[i] == "{":
        depth, j = 0, i
        while j < len(tokens):
            depth += tokens[j] == "{"
            depth -= tokens[j] == "}"
            if depth == 0:
                return tokens[i + 1:j], j + 1
            j += 1
        raise _NoText
    if re.fullmatch(r"\\[A-Za-z]+", tokens[i]) and tokens[i][1:] in ACCENTS | {"mathrm": 1, "bm": 1}:
        raise _NoText
    return [tokens[i]], i + 1


def _tokens(tex: str) -> list:
    return re.findall(r"\\[A-Za-z]+|\\.|[A-Za-z]|\d+(?:\.\d+)?|\s+|.", tex)


def _upright_text(tokens: list) -> str:
    out = []
    for t in tokens:
        if t.startswith("\\") and len(t) == 2:
            out.append(SPACES.get(t[1], html.escape(t[1])))
        elif t.startswith("\\"):
            raise _NoText
        else:
            out.append(html.escape(t))
    return "".join(out)


def _text_of(tokens: list, italic: bool = True) -> str:
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t.isspace():
            i += 1
            continue
        if t in ("^", "_"):
            arg, i = _group(tokens, i + 1)
            if t == "^" and arg in (["\\circ"], ["\\degree"]):
                out.append("°")
                continue
            if t == "^" and arg == ["\\prime"]:
                out.append("′")
                continue
            tag = "sup" if t == "^" else "sub"
            out.append(f"<{tag}>{_text_of(arg)}</{tag}>")
            continue
        if t == "{":
            arg, i = _group(tokens, i)
            out.append(_text_of(arg, italic))
            continue
        if t == "}":
            raise _NoText
        if t.startswith("\\"):
            name = t[1:]
            if name in GREEK:
                g = GREEK[name]
                out.append(f"<i>{g}</i>" if italic and name[0].islower() else g)
                i += 1
            elif name in SYMBOLS:
                out.append(f" {SYMBOLS[name]} " if name in ("le", "leq", "ge", "geq", "ne", "neq", "approx", "to",
                                                             "rightarrow", "in", "propto", "mapsto", "equiv")
                           else SYMBOLS[name])
                i += 1
            elif name in SPACES:
                out.append(SPACES[name])
                i += 1
            elif name in FUNCS:
                out.append(("mod" if name == "bmod" else name) + "&#8239;")
                i += 1
            elif name in ("mathrm", "text", "operatorname", "textrm", "mathsf", "textsf", "mbox", "unit"):
                arg, i = _group(tokens, i + 1)
                out.append(("&#8239;" if name == "unit" else "") + _upright_text(arg))
            elif name in ("mathit", "textit"):
                arg, i = _group(tokens, i + 1)
                out.append(f"<i>{_upright_text(arg)}</i>")
            elif name in ("bm", "boldsymbol", "mathbf", "textbf"):
                arg, i = _group(tokens, i + 1)
                out.append(f"<b>{_text_of(arg, italic and name in ('bm', 'boldsymbol'))}</b>")
            elif name in ACCENTS:
                arg, i = _group(tokens, i + 1)
                inner = _text_of(arg, italic)
                plain = re.sub(r"<[^>]+>", "", inner)
                if len(plain) != 1:
                    raise _NoText
                out.append(inner.replace(plain, plain + ACCENTS[name]))
            elif name == "dd":
                out.append("d")
                i += 1
            else:
                raise _NoText
            continue
        if re.fullmatch(r"[A-Za-z]", t):
            j = i
            while j < len(tokens) and re.fullmatch(r"[A-Za-z]", tokens[j]):
                j += 1
            word = "".join(tokens[i:j])
            out.append(f"<i>{word}</i>" if italic else word)
            i = j
            continue
        if t == "-":
            out.append("−")
        elif t in "=<>+":
            out.append(f" {html.escape(t)} ")
        elif t == "/":
            out.append("/")
        elif t == "~":
            out.append("&nbsp;")
        elif t in "&\\":
            raise _NoText
        else:
            out.append(html.escape(t))
        i += 1
    return "".join(out)


def math_text(tex: str) -> str | None:
    """Simple inline TeX as HTML text (sub/superscripts, Greek, accents, symbols); None if it needs to be drawn."""
    if re.search(r"\\(frac|tfrac|dfrac|sqrt|sum|prod|int|oint|left|right|begin|big|Big|bigg|Bigg|over|stackrel|"
                 r"underbrace|overbrace|binom|lim)\b", tex):
        return None
    try:
        return re.sub(r"\s+", " ", _text_of(_tokens(tex))).strip()
    except _NoText:
        return None


BRACED = {"frac": 2, "tfrac": 2, "dfrac": 2, "sqrt": 1, "bm": 1, "boldsymbol": 1, "mathrm": 1, "mathbf": 1,
          "mathit": 1, "mathsf": 1, "underline": 1, "overline": 1, "hat": 1, "widehat": 1, "bar": 1, "tilde": 1,
          "dot": 1, "ddot": 1, "vec": 1, "text": 1, "operatorname": 1}


def _braced(tex: str) -> str:
    """Single-token arguments in braces (``\\frac12`` -> ``\\frac{1}{2}``): mathtext needs them."""
    out, i = [], 0
    while i < len(tex):
        m = re.match(r"\\([A-Za-z]+)", tex[i:])
        if not m or m.group(1) not in BRACED:
            out.append(tex[i])
            i += 1
            continue
        out.append(m.group(0))
        i += m.end()
        for _ in range(BRACED[m.group(1)]):
            while i < len(tex) and tex[i] == " ":
                i += 1
            if i >= len(tex):
                break
            if tex[i] == "{":
                depth, j = 0, i
                while j < len(tex):
                    depth += tex[j] == "{"
                    depth -= tex[j] == "}"
                    if depth == 0:
                        break
                    j += 1
                out.append("{" + _braced(tex[i + 1:j]) + "}")
                i = j + 1
            else:
                mm = re.match(r"\\[A-Za-z]+|\\.|.", tex[i:])
                out.append("{" + mm.group(0) + "}")
                i += mm.end()
    return "".join(out)


def mathtext_tex(tex: str) -> str:
    """TeX of the documents in the subset Matplotlib's mathtext draws."""
    t = _braced(tex)
    t = re.sub(r"\\(tfrac|dfrac)(?![A-Za-z])", r"\\frac", t)
    t = re.sub(r"\\code\{([^{}]*)\}", lambda m: r"\mathtt{" + m.group(1).replace("_", r"\_") + "}", t)
    t = re.sub(r"\\(bigl|bigr|Bigl|Bigr|biggl|biggr|bigg|Bigg|big|Big)(?![A-Za-z])", "", t)
    t = re.sub(r"\\bm(?![A-Za-z])", r"\\boldsymbol", t)
    t = re.sub(r"\\(text|textrm|mbox)\{([^{}]*)\}", lambda m: r"\mathrm{" + m.group(2).replace(" ", r"\ ") + "}", t)
    t = re.sub(r"\\unit\{([^{}]*)\}", r"\\,\\mathrm{\1}", t)
    t = re.sub(r"\\dd\b", r"\\mathrm{d}", t)
    t = re.sub(r"\\bmod\b", r"\\ \\mathrm{mod}\\ ", t)
    t = t.replace(r"\notag", "").replace(r"\nonumber", "")
    t = re.sub(r"\\degree\b", r"^\\circ", t)
    t = re.sub(r"\\(ne|le|ge|in|to)(?=\d)", r"\\\1 ", t)
    t = re.sub(r"\\le(?![A-Za-z])", r"\\leq", re.sub(r"\\ge(?![A-Za-z])", r"\\geq", t))
    return re.sub(r"\s+", " ", t).strip()


def math_image(tex: str, display: bool, missing: list) -> str:
    """``<img>`` of a formula (cached by its TeX)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image

    src = mathtext_tex(tex)
    size = 11.5 if display else 10.5
    key = hashlib.sha1(f"{src}|{size}|{TEXT_COLOR}".encode()).hexdigest()[:16]
    path = MATH / f"{key}.png"
    if not path.is_file():
        MATH.mkdir(parents=True, exist_ok=True)
        try:
            math_to_image(f"${src}$", str(path), prop=FontProperties(size=size, math_fontfamily="cm"), dpi=MATH_DPI,
                          format="png", color=TEXT_COLOR)
        except Exception as e:  # noqa: BLE001 – reported, shown as TeX
            missing.append(f"formula not drawn ({' '.join(str(e).split())[:110]}): {tex[:90]}")
            return f'<code class="tex">{html.escape(tex)}</code>'
    USED_MATH.add(path.name)
    from PySide6.QtGui import QImage

    img = QImage(str(path))
    w, h = img.width() * CSS_PX_PER_IMG_PX, img.height() * CSS_PX_PER_IMG_PX
    align = "" if display else ' style="vertical-align: middle"'
    return f'<img src="../math/{path.name}" width="{w:.0f}" height="{h:.0f}"{align}>'


USED_MATH: set = set()


def render_math(text: str, missing: list, eqnum: dict) -> str:
    def inline(m):
        tex = html.unescape(m.group(1))
        t = math_text(tex)
        return t if t is not None else math_image(tex, False, missing)

    text = re.sub(r'&lt;span class="m"&gt;(.*?)&lt;/span&gt;', r'<span class="m">\1</span>', text)  # (converted)
    text = re.sub(r'<span class="m">(.*?)</span>', inline, text, flags=re.DOTALL)

    def display(m):
        cls, attrs, body = m.group(1), m.group(2), html.unescape(m.group(3)).strip()
        lines = [body]
        if "align" in cls.split() or re.search(r"\\\\(?!\w)", body) and r"\begin" not in body:
            lines = [ln.replace("&", " ") for ln in re.split(r"\\\\(?:\[[^\]]*\])?", body) if ln.strip()]
        imgs = "<br>".join(math_image(ln, True, missing) for ln in lines)
        idm = re.search(r'id="([^"]+)"', attrs)
        num = eqnum.get(idm.group(1)) if idm else None
        anchor = f'<a name="{idm.group(1)}"></a>' if idm else ""
        if num:
            return (f'{anchor}<table class="eq" width="100%" cellspacing="0" cellpadding="2"><tr><td width="10%"></td>'
                    f'<td align="center">{imgs}</td><td width="10%" align="right">({num})</td></tr></table>')
        return f'{anchor}<p class="eq" align="center">{imgs}</p>'

    return re.sub(r'<div class="(eq[^"]*)"([^>]*)>(.*?)</div>', display, text, flags=re.DOTALL)


# =========================================================================================================== markdown
def markdown_html(md: str) -> str:
    """The Markdown of docs/scripting as HTML (headings, paragraphs, lists, tables, fenced code, inline code,
    emphasis, links)."""
    lines = md.replace("\r\n", "\n").split("\n")
    out, i, para = [], 0, []

    def inline(s: str) -> str:
        codes = []
        s = re.sub(r"`([^`]+)`", lambda m: codes.append(m.group(1)) or f"\x00{len(codes) - 1}\x00", s)
        s = html.escape(s, quote=False)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{_md_link(m.group(2))}">{m.group(1)}</a>', s)
        return re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{html.escape(codes[int(m.group(1))])}</code>", s)

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para.clear()

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append('<pre class="code">' + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
            continue
        m = re.match(r"(#{1,4})\s+(.*)", ln)
        if m:
            flush()
            lvl = len(m.group(1))
            title = m.group(2).strip()
            slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-")
            out.append(f'<h{lvl} id="{slug}">{inline(title)}</h{lvl}>')
            i += 1
            continue
        if ln.strip().startswith("|") and i + 1 < len(lines) and re.match(r"\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            flush()
            rows = [ln]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(lines[j])
                j += 1

            def cells(r):
                return [c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]

            t = ['<table class="data" width="100%" cellspacing="0" cellpadding="3">']
            t.append("<tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells(rows[0])) + "</tr>")
            for r in rows[1:]:
                t.append("<tr>" + "".join(f"<td>{inline(c.replace(chr(92) + '|', '|'))}</td>" for c in cells(r))
                         + "</tr>")
            t.append("</table>")
            out.append("".join(t))
            i = j
            continue
        m = re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", ln)
        if m:
            flush()
            tag = "ol" if m.group(2)[0].isdigit() else "ul"
            items = []
            j = i
            while j < len(lines):
                mm = re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", lines[j])
                if mm:
                    items.append(mm.group(3))
                elif lines[j].startswith("  ") and lines[j].strip() and items:
                    items[-1] += " " + lines[j].strip()
                else:
                    break
                j += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
            i = j
            continue
        if not ln.strip():
            flush()
        elif ln.startswith(">"):
            flush()
            out.append(f'<div class="note">{inline(ln.lstrip("> "))}</div>')
        else:
            para.append(ln.strip())
        i += 1
    flush()
    return "\n".join(out)


def _md_link(target: str) -> str:
    """Links between the scripting pages: README.md#x -> api_readme.html#x."""
    m = re.match(r"(?:\./)?(README|reference|results)\.md(#.*)?$", target)
    if m:
        return f"{MD_FILES[m.group(1)]}.html{m.group(2) or ''}"
    return html.escape(target)


MD_FILES = {"README": "010_scripting", "reference": "020_reference", "results": "030_results"}


# =========================================================================================================== params
PARAM_GROUPS = (  # (tab, (module attribute, …)) – the order of the reference
    ("Geometry › Stator", ("catalog.STATOR_PARAMS", "catalog.STATOR_OUTER_PARAMS", "catalog.STATOR_DOUBLE_PARAMS")),
    ("Geometry › Rotor", ("rotor",)),
    ("Geometry › Rotor: Sleeve, Halbach, Pole Radii, Skew",
     ("catalog.SLEEVE_PARAMS", "catalog.HALBACH_PARAMS", "catalog.POLE_RADII", "catalog.SKEW_PARAMS")),
    ("Windings", ("extra", "settings.WINDING_PARAMS", "settings.RESISTANCE_PARAMS", "settings.COIL_TEMP_PARAMS")),
    ("Windings › AC Winding Losses", ("settings.AC_PARAMS",)),
    ("Operating Point", ("settings.OPERATING_PARAMS", "settings.EXCITATION_PARAMS", "settings.STATOR_EXCITATION_PARAMS",
                         "settings.FIELD_EXCITATION_PARAMS")),
    ("Operating Point › Load Profile", ("loadprofile.LOAD_PROFILE_PARAMS",)),
    ("Materials", ("settings.MATERIAL_PARAMS", "settings.LOSS_PARAMS")),
    ("Analyses", ("settings.ANALYSIS_PARAMS",)),
    ("Calibration", ("settings.CALIBRATION_PARAMS",)),
    ("FEMM", ("settings.FEMM_PARAMS",)),
)
# inputs of the GUI that are no Param (ParamForm.add_extra_row): the same texts as there
EXTRA_PARAMS = {
    "Zp": SimpleNamespace(key="Zp", label="Pole Pairs Z_p", kind="int", default="per machine type", choices=(), minimum=1, maximum=40,
                          help="Pole pairs of the rotor (2·Z_p poles; a double-rotor machine: both rotors). The stator "
                               "winding is laid out for this pole count – see Pole Slot Combination Matrix."),
    "coil_span": SimpleNamespace(
        key="coil_span", label="Coil Span y", kind="int", default="y with the largest k_w1", choices=(),
        minimum=None, maximum=None,
        help="Coil span in slots of the stator coils, with the fundamental winding factor k<sub>w1</sub> (best "
             "first). The slot layout and the harmonics are shown in the Winding view; y = 1 is a concentrated "
             "(tooth-coil) winding."),
}
HOST_TEXT = re.compile(r"\s*\(\d+ on this computer\)")  # labels of the build machine (cores) are left out
# theory of the inputs: (key prefix or key, chapter id of the handbook) – the first match
PARAM_THEORY = (
    ("ac_", "ch-ac"), ("em_", "ch-eff"), ("run_effmap", "ch-eff"), ("cl_", "ch-lp"), ("run_cycle", "ch-lp"),
    ("lp_", "ch-lp"), ("map_", "ch-fluxmap"), ("run_fluxmap", "ch-fluxmap"), ("ts_", "ch-ts"), ("mech", "ch-mech"),
    ("run_mech", "ch-mech"), ("demag", "sec-demag"), ("run_demag", "sec-demag"), ("cal_", "sec-cal"),
    ("rot_", "ch-static"), ("oc_", "sec-oc"), ("run_oc", "sec-oc"), ("run_rot", "ch-static"), ("skew", "sec-skew"),
    ("mesh", "ch-femm"), ("femm", "ch-femm"), ("sim", "ch-results"), ("winding", "ch-wdg"), ("coil", "ch-cu"),
    ("r_end", "ch-cu"), ("connection", "sec-connection"), ("paths", "ch-wdg"), ("turns", "ch-wdg"),
)
TAB_THEORY = {"Geometry › Stator": "sec-stator", "Geometry › Rotor": "ch-geo", "Windings": "ch-wdg",
              "Windings › AC Winding Losses": "ch-ac", "Operating Point": "ch-exc",
              "Operating Point › Load Profile": "ch-lp", "Materials": "ch-exc", "Analyses": "ch-plan",
              "Calibration": "sec-cal", "FEMM": "ch-femm"}


PARAM_WORDS = {
    "de": {"title": "Parameterreferenz", "default": "Standard", "choice": "Auswahl: ", "range": "Bereich",
           "theory": "Grundlagen: Kapitel", "on": "an", "off": "aus", "more": "und {n} weitere",
           "rest": "Weitere Eingaben",
           "intro": ("<p>Alle Eingaben des Programms, nach den Tabs geordnet, wie das Programm sie definiert (dieser "
                     "Anhang wird aus den Parameterdefinitionen erzeugt). Je Eingabe: die Beschriftung in der "
                     "Oberfläche, der Name in der Skript-Schnittstelle (<code>model.update({name: …})</code>, "
                     "Kapitel {ref:ch-api}), der Standardwert, die Auswahl und der Hilfetext des „?“ im Programm "
                     "(englisch, wie im Programm). Der Verweis „Grundlagen“ führt zum Kapitel mit dem "
                     "Berechnungsverfahren.</p>")},
    "en": {"title": "Parameter reference", "default": "Default", "choice": "Choices: ", "range": "Range",
           "theory": "Background: Chapter", "on": "on", "off": "off", "more": "and {n} more",
           "rest": "Further inputs",
           "intro": ("<p>Every input of the program, ordered by the tabs, as the program defines it (this appendix is "
                     "generated from the parameter definitions). For each input: the label in the program, the name "
                     "in the scripting interface (<code>model.update({name: …})</code>, Chapter {ref:ch-api}), the "
                     "default, the choices and the help text of its \"?\". The link \"Background\" leads to the "
                     "chapter with the method.</p>")},
}


def param_reference(lang: str = "de") -> tuple[str, dict]:
    """The generated chapter "Parameterreferenz" / "Parameter reference" and {key: anchor}."""
    W = PARAM_WORDS[lang]
    from torqueforge import loadprofile, naming
    from torqueforge.femm import settings
    from torqueforge.geometry import catalog

    mods = {"catalog": catalog, "settings": settings, "loadprofile": loadprofile}
    done, anchors = set(), {}
    parts = [f'<h1 id="ch-param">{W["title"]}</h1>', W["intro"]]

    variants: dict = {}  # key -> [(label, help, [machine types])]: rotor inputs differ by machine type

    def entries(tab: str, params) -> list[str]:
        out = []
        for p in params:
            if p.key in done:
                continue
            done.add(p.key)
            anchors[p.key] = f"p-{p.key}"
            try:
                name = naming.public_name(p.key)
            except KeyError:
                name = ""
            default = p.default
            if p.kind == "choice":
                labels = {v: HOST_TEXT.sub("", str(lab)) for v, lab in p.choices}
                default = labels.get(p.default, p.default)
                choice = " · ".join(html.escape(lab) for lab in labels.values())
            elif p.kind == "bool":
                default, choice = (W["on"] if p.default else W["off"]), ""
            else:
                choice = ""
                lo_v = p.minimum if p.minimum is not None and abs(p.minimum) < 1e8 else None
                hi_v = p.maximum if p.maximum is not None and abs(p.maximum) < 1e8 else None
                if lo_v is not None or hi_v is not None:
                    lo = "" if lo_v is None else f"{lo_v:g}"
                    hi = "" if hi_v is None else f"{hi_v:g}"
                    choice = f"{W['range']} {lo} … {hi}"
            theory = next((ch for pre, ch in PARAM_THEORY if p.key.startswith(pre)), TAB_THEORY.get(tab))
            meta = [f"{W['default']}: <b>{html.escape(str(default))}</b>"]
            if choice:
                meta.append((W["choice"] if p.kind == "choice" else "") + choice)
            if theory:
                meta.append(f"{W['theory']} {{ref:{theory}}}")
            out.append(f'<h4 id="p-{p.key}">{html.escape(p.label)}'
                       + (f' <span class="pname"><code>{html.escape(name)}</code></span>' if name else "") + "</h4>")
            var = variants.get(p.key, [])
            if len(var) > 1:
                for label, help_, types in var:
                    who = ", ".join(types) if len(types) <= 6 else ", ".join(types[:6]) + " " + W["more"].format(n=len(types) - 6)
                    head = f"<b>{html.escape(who)}</b>" + ("" if label == p.label else f" ({html.escape(label)})")
                    out.append(f'<p class="phelp">{head}: {help_ or "–"}</p>')
            elif p.help:
                out.append(f'<p class="phelp">{p.help}</p>')
            out.append(f'<p class="pmeta">{" · ".join(meta)}</p>')
        return out

    for tab, sources in PARAM_GROUPS:
        params = []
        for s in sources:
            if s == "rotor":
                params.append(EXTRA_PARAMS["Zp"])
                for mt in catalog.MACHINE_TYPES.values():
                    params += list(mt.rotor_params)
                    for q in mt.rotor_params:
                        var = variants.setdefault(q.key, [])
                        hit = next((v for v in var if v[0] == q.label and v[1] == q.help), None)
                        if hit is None:
                            var.append((q.label, q.help, [mt.name]))
                        else:
                            hit[2].append(mt.name)
            elif s == "extra":
                params += [p for k, p in EXTRA_PARAMS.items() if k != "Zp"]
            else:
                mod, attr = s.split(".")
                params += list(getattr(mods[mod], attr, ()) or ())
        block = entries(tab, params)
        if block:
            parts.append(f'<h2 id="pt-{re.sub(r"[^a-z]+", "-", tab.lower()).strip("-")}">{html.escape(tab)}</h2>')
            parts += block
    import gc

    rest = [o for o in gc.get_objects() if isinstance(o, catalog.Param) and o.key not in done]
    block = entries("", sorted(rest, key=lambda p: p.key))
    if block:
        parts.append(f'<h2 id="pt-weitere">{W["rest"]}</h2>')
        parts += block
    return "\n".join(parts) + "\n", anchors


# =========================================================================================================== books
def load_books() -> list[dict]:
    spec = json.loads((HERE / "book.json").read_text(encoding="utf-8"))
    books = []
    for b in spec["books"]:
        chapters = []
        for part in b["parts"]:
            for c in part["chapters"]:
                c = c if isinstance(c, dict) else {"file": c}
                chapters.append({"file": c["file"], "src": c.get("src"), "part": part["title"],
                                 "appendix": part.get("appendix", False)})
        books.append({**b, "chapters": chapters})
    return books


def chapter_source(book: dict, chapter: dict, generated: dict) -> str:
    file = chapter["file"]
    if file in generated:
        return generated[file]
    if chapter.get("src"):
        text = (ROOT / book["dir"] / chapter["src"]).read_text(encoding="utf-8")
        return markdown_html(text) if chapter["src"].endswith(".md") else text
    src = ROOT / book["dir"] / file
    for suffix in (".html", ".md"):
        p = src.with_suffix(suffix)
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            return markdown_html(text) if suffix == ".md" else text
    raise FileNotFoundError(src)


def number_book(book: dict, generated: dict, refs: dict, lang: str) -> list[dict]:
    """Pass 1: numbers of chapters, sections, figures, tables and equations; refs[id] = (book, file, text)."""
    words = {"de": ("Abbildung", "Tabelle", "Anhang"), "en": ("Figure", "Table", "Appendix")}[lang]
    out, n_ch, n_app, n_fig, n_tab, n_eq = [], 0, 0, 0, 0, 0
    for c in book["chapters"]:
        try:
            text = chapter_source(book, c, generated)
        except FileNotFoundError:
            text = (f'<h1 id="{c["file"]}">{c["file"]}</h1>'
                    '<p><span class="missing">(Kapitel fehlt)</span></p>')
        if c["appendix"]:
            num = chr(ord("A") + n_app)
            n_app += 1
        else:
            n_ch += 1
            num = str(n_ch)
        sec = [0, 0]
        heads = []

        def heading(m, num=num, sec=sec, heads=heads, c=c):
            lvl, attrs, title = int(m.group(1)), m.group(2), m.group(3)
            plain = html.unescape(re.sub(r"<[^>]+>", "", title)).strip()
            if lvl == 1:
                label = num
            elif lvl == 2:
                sec[0] += 1
                sec[1] = 0
                label = f"{num}.{sec[0]}"
            elif lvl == 3:
                sec[1] += 1
                label = f"{num}.{sec[0]}.{sec[1]}"
            else:
                label = ""
            idm = re.search(r'id="([^"]+)"', attrs)
            hid = idm.group(1) if idm else f"s-{c['file']}-{len(heads)}"
            if not idm:
                attrs += f' id="{hid}"'
            if label:
                refs[hid] = (book["id"], c["file"], label)
            heads.append({"level": lvl, "num": label, "title": plain, "id": hid})
            pre = f"{words[2]} {label}: " if lvl == 1 and c["appendix"] else (f"{label}&nbsp;&nbsp;" if label else "")
            return f'<a name="{hid}"></a><h{lvl}{attrs}>{pre}{title}</h{lvl}>'

        text = re.sub(r"<h([1-4])([^>]*)>(.*?)</h\1>", heading, text, flags=re.DOTALL)
        ch_id = heads[0]["id"] if heads else c["file"]
        refs[f"ch:{c['file']}"] = (book["id"], c["file"], num)

        def figure(m, c=c):
            nonlocal n_fig
            n_fig += 1
            attrs, body = m.group(1), m.group(2)
            idm = re.search(r'id="(?:fig-)?([^"]+)"', attrs)
            if idm:
                full = re.search(r'id="([^"]+)"', attrs).group(1)
                refs[full] = (book["id"], c["file"], str(n_fig))
                refs[f"fig:{idm.group(1)}"] = (book["id"], c["file"], f"{words[0]} {n_fig}")
                anchor = f'<a name="{full}"></a>'
            else:
                anchor = ""
            body = re.sub(r'<p class="caption">', f'<p class="caption"><b>{words[0]} {n_fig}:</b> ', body, count=1)
            return f'{anchor}<div class="figure"{attrs}>{body}</div>'

        text = re.sub(r'<div class="figure"([^>]*)>(.*?)</div>', figure, text, flags=re.DOTALL)

        def tcaption(m, c=c):
            nonlocal n_tab
            n_tab += 1
            attrs, body = m.group(1), m.group(2)
            idm = re.search(r'id="([^"]+)"', attrs)
            anchor = ""
            if idm:
                refs[idm.group(1)] = (book["id"], c["file"], str(n_tab))
                refs["tab:" + idm.group(1).removeprefix("tab-")] = (book["id"], c["file"], f"{words[1]} {n_tab}")
                anchor = f'<a name="{idm.group(1)}"></a>'
            return f'{anchor}<p class="tcaption"{attrs}><b>{words[1]} {n_tab}:</b> {body}</p>'

        text = re.sub(r'<p class="tcaption"([^>]*)>(.*?)</p>', tcaption, text, flags=re.DOTALL)
        eqnum = {}
        for m in re.finditer(r'<div class="eq[^"]*"[^>]*id="([^"]+)"', text):
            n_eq += 1
            eqnum[m.group(1)] = str(n_eq)
            refs[m.group(1)] = (book["id"], c["file"], str(n_eq))
        for m in re.finditer(r'<(?:p|div|table|span|li|td)[^>]*\bid="([^"]+)"', text):
            refs.setdefault(m.group(1), (book["id"], c["file"], ""))
        for m in re.finditer(r'<a name="([^"]+)"></a>', text):
            refs.setdefault(m.group(1), (book["id"], c["file"], ""))
        out.append({**c, "num": num, "text": text, "heads": heads, "eqnum": eqnum, "id": ch_id})
    return out


def resolve_refs(text: str, here: tuple, refs_by_book: dict, missing: list) -> str:
    """{ref:ID} and the 3D forms as links: a target of the same book first (the two editions of the handbook share
    their ids), else of the first book that has it."""
    def link(key: str, shown: str | None = None) -> str:
        refs = refs_by_book.get(here[0], {})
        if key not in refs:
            refs = next((r for r in refs_by_book.values() if key in r), {})
        if key not in refs:
            missing.append(f"reference {key} ({here[0]}/{here[1]})")
            return f"[?{html.escape(key)}]"
        book, file, label = refs[key]
        anchor = key if not key.startswith(("fig:", "tab:", "ch:")) else ""
        href = (f"{file}.html" if book == here[0] else f"../{book}/{file}.html") + (f"#{anchor}" if anchor else "")
        if key.startswith("ch:") or (not anchor and key.startswith(("fig:", "tab:"))):
            href = (f"{file}.html" if book == here[0] else f"../{book}/{file}.html")
        return f'<a href="{href}">{shown if shown is not None else (label or "↗")}</a>'

    text = re.sub(r"\{\{((?:fig|tab|ch|ref):[\w:-]+)\}\}", lambda m: f"&#123;{m.group(1)}&#125;", text)
    text = re.sub(r"\{ref:([\w:-]+)\}", lambda m: link(m.group(1)), text)
    return re.sub(r"\{((?:fig|tab|ch):[\w-]+)\}", lambda m: link(m.group(1)), text)


def finish(text: str, book: dict, missing: list) -> str:
    """Images (copied next to the pages), code and note boxes (Qt rich text has no box model for <div>)."""
    fig_dir = ROOT / book["dir"] / book.get("figures", "figures")

    def img(m):
        tag = m.group(0)
        src = re.search(r'src="([^"]+)"', tag).group(1)
        if src.startswith("../math/"):
            return tag
        w = re.search(r'width="([\d.]+)(%?)"', tag)
        path = fig_dir / Path(src).name if src.startswith("figures/") else (ROOT / book["dir"] / src)
        if book.get("lang") == "en" and path.with_name(f"{path.stem}_en{path.suffix}").is_file():
            path = path.with_name(f"{path.stem}_en{path.suffix}")  # the English variant of a figure with text
        if not path.is_file():
            missing.append(f"image {src} ({book['id']})")
            return f'<span class="missing">[Abbildung fehlt: {html.escape(src)}]</span>'
        dest = OUT / book["id"] / "figures" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file() or dest.stat().st_mtime < path.stat().st_mtime:
            shutil.copy2(path, dest)
        USED_FIGS.add((book["id"], path.name))
        width = ""
        if w:
            width = f' width="{w.group(1)}{w.group(2)}"' if not w.group(2) else f' width="{w.group(1)}%"'
        return f'<img src="figures/{path.name}"{width}>'

    text = re.sub(r"<img\b[^>]*>", img, text)
    text = re.sub(r'<pre class="code">(.*?)</pre>',
                  lambda m: ('<table class="code" width="100%" cellspacing="0" cellpadding="6"><tr><td>'
                             f"<pre>{m.group(1).strip(chr(10))}</pre></td></tr></table>"), text, flags=re.DOTALL)

    def box(m):
        cls, body = m.group(1), m.group(2)
        return (f'<table class="{cls}" width="100%" cellspacing="0" cellpadding="7"><tr><td>{body}</td></tr>'
                "</table>")

    for _ in range(2):  # (a box may hold a figure div)
        text = re.sub(r'<div class="(note|assume)">((?:(?!<div class="(?:note|assume)">).)*?)</div>', box, text,
                      flags=re.DOTALL)
    return text


USED_FIGS: set = set()


def plain_text(fragment: str) -> str:
    t = re.sub(r"<img[^>]*>", " ", fragment)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def page(title: str, body: str, nav: str) -> str:
    css = (HERE / "style.css").read_text(encoding="utf-8")
    return (f'<html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{css}</style></head>'
            f"<body>{nav}{body}{nav.replace('nav top', 'nav bottom')}</body></html>")


def build(pdf: bool = False) -> int:
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 – QImage needs no more
    missing: list = []
    books = load_books()
    # the generated parameter reference of each edition of the handbook (the books with a "param" chapter)
    generated, anchors, param_books = {}, {}, {}
    for b in books:
        if any(c["file"] == "900_parameter" for c in b["chapters"]):
            text, anchors = param_reference(b.get("lang", "de"))
            generated[b["id"]] = {"900_parameter": text}
            param_books[b.get("lang", "de")] = b["id"]
    refs: dict = {}  # book -> {id: (book, file, label)}
    numbered = {b["id"]: number_book(b, generated.get(b["id"], {}), refs.setdefault(b["id"], {}),
                                     b.get("lang", "de")) for b in books}
    if OUT.exists():
        for p in OUT.glob("*/*.html"):
            p.unlink()
    toc, search = [], []
    for b in books:
        chs = numbered[b["id"]]
        (OUT / b["id"]).mkdir(parents=True, exist_ok=True)
        btoc = {"id": b["id"], "title": b["title"], "lang": b.get("lang", "de"), "parts": []}
        for k, c in enumerate(chs):
            text = resolve_refs(c["text"], (b["id"], c["file"]), refs, missing)
            text = render_math(text, missing, c["eqnum"])
            text = finish(text, b, missing)
            prev_ = chs[k - 1] if k else None
            next_ = chs[k + 1] if k + 1 < len(chs) else None
            lab = (lambda x: f"{x['num']}&nbsp;&nbsp;{html.escape(x['heads'][0]['title'])}" if x and x["heads"] else "")
            words = ("‹ zurück", "weiter ›", "Inhalt") if b.get("lang", "de") == "de" else ("‹ previous", "next ›",
                                                                                              "Contents")
            nav = ('<table class="nav top" width="100%" cellspacing="0" cellpadding="2"><tr>'
                   f'<td width="40%">{f"<a href=\"{prev_["file"]}.html\">{words[0]}: {lab(prev_)}</a>" if prev_ else ""}</td>'
                   f'<td width="20%" align="center"><a href="index.html">{words[2]}</a></td>'
                   f'<td width="40%" align="right">{f"<a href=\"{next_["file"]}.html\">{words[1]}: {lab(next_)}</a>" if next_ else ""}</td>'
                   "</tr></table>")
            (OUT / b["id"] / f"{c['file']}.html").write_text(page(c["heads"][0]["title"] if c["heads"] else c["file"],
                                                                  text, nav), encoding="utf-8")
            # toc and search: chapter, its sections
            part = c["part"]
            if not btoc["parts"] or btoc["parts"][-1]["title"] != part:
                btoc["parts"].append({"title": part, "chapters": []})
            entry = {"file": c["file"], "num": c["num"], "title": c["heads"][0]["title"] if c["heads"] else c["file"],
                     "appendix": c["appendix"], "sections": []}
            for h in c["heads"][1:]:
                if h["level"] in (2, 3):
                    entry["sections"].append({"num": h["num"], "title": h["title"], "id": h["id"],
                                              "level": h["level"]})
            btoc["parts"][-1]["chapters"].append(entry)
            pieces = re.split(r'(?=<a name="[^"]+"></a><h[1-4])', text)
            for piece in pieces:
                hm = re.match(r'<a name="([^"]+)"></a><h([1-4])[^>]*>(.*?)</h\2>', piece, flags=re.DOTALL)
                if not hm:
                    continue
                search.append({"book": b["id"], "file": c["file"], "id": hm.group(1),
                               "title": plain_text(hm.group(3)), "text": plain_text(piece[hm.end():])[:4000]})
        # index page of the book
        rows = []
        for part in btoc["parts"]:
            rows.append(f'<h2>{html.escape(part["title"])}</h2><table class="toc" width="100%">')
            for ch in part["chapters"]:
                rows.append(f'<tr><td class="toc1n" width="7%">{ch["num"]}</td><td class="toc1"><a href="{ch["file"]}'
                            f'.html">{html.escape(ch["title"])}</a></td></tr>')
            rows.append("</table>")
        intro = b.get("intro", "")
        (OUT / b["id"] / "index.html").write_text(page(b["title"], f'<h1>{html.escape(b["title"])}</h1><p>{intro}'
                                                       "</p>" + "".join(rows), ""), encoding="utf-8")
        toc.append(btoc)
    (OUT / "toc.json").write_text(json.dumps(toc, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "search.json").write_text(json.dumps(search, ensure_ascii=False), encoding="utf-8")
    (OUT / "params.json").write_text(json.dumps(
        {k: {lang: f"{book}/900_parameter.html#{a}" for lang, book in param_books.items()} for k, a in anchors.items()},
        ensure_ascii=False, indent=0), encoding="utf-8")
    # unused images of earlier builds
    for p in MATH.glob("*.png"):
        if p.name not in USED_MATH:
            p.unlink()
    for b in books:
        for p in (OUT / b["id"] / "figures").glob("*"):
            if (b["id"], p.name) not in USED_FIGS:
                p.unlink()
    n_pages = sum(len(numbered[b["id"]]) for b in books)
    print(f"{OUT}: {len(books)} books, {n_pages} chapters, {len(USED_MATH)} formula images, {len(USED_FIGS)} figures, "
          f"{len(anchors)} inputs")
    for m in sorted(set(missing)):
        print("  missing:", m)
    if pdf:
        from pdf import build_pdfs

        build_pdfs(books, OUT)
    return 1 if any(m.startswith("reference") for m in missing) else 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace", encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figures", action="store_true", help="run make_figures.py first")
    ap.add_argument("--pdf", action="store_true", help="also write a PDF of every book")
    ap.add_argument("--out", help="output folder (default: torqueforge/help) – a check build elsewhere")
    a = ap.parse_args(argv)
    if a.out:
        global OUT, MATH
        OUT = Path(a.out).resolve()
        MATH = OUT / "math"
    if a.figures:
        subprocess.run([sys.executable, str(HERE / "make_figures.py")], check=False, cwd=ROOT)
    t0 = time.time()
    r = build(a.pdf)
    print(f"{time.time() - t0:.1f} s")
    return r


if __name__ == "__main__":
    sys.exit(main())
