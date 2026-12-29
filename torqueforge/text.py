"""Title Case for names shown in the interface (table rows, graph and view names, choices, topology labels).

Words are capitalised except short function words (``of``, ``and``, ``per`` …) in the middle. Untouched: words that
already contain capitals (EMF, IPMSM, Halbach), single letters (symbols such as ``a``, ``y``, ``d-q``), units
(``rpm``, ``mm``, ``rms`` …), symbol parts (``R_s``, ``i_f``, ``k_ax``), abbreviations with a dot (``incl.``, ``vs.``)
and everything inside unit brackets ``[...]``.
"""

from __future__ import annotations

import re
from functools import lru_cache

_SMALL = frozenset({"a", "an", "the", "and", "or", "nor", "but", "of", "in", "on", "at", "to", "for", "by", "with",
                    "per", "from", "as", "into", "over", "vs", "via", "than", "off", "up", "is", "von"})
_KEEP = frozenset({"rpm", "krpm", "rms", "pk", "mm", "cm", "kg", "nm", "hz", "khz", "mh", "kw", "w", "v", "s", "ms",
                   "rad", "deg", "el", "mech", "kv", "pole-pitch"})
_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*(?:-[A-Za-z0-9][A-Za-z0-9'’]*)*")
_AFTER = (":", "–", "—", "›", "(")  # a new phrase starts after these: its small first word is capitalised too


def _word(w: str, first: bool) -> str:
    out = []
    for i, part in enumerate(w.split("-")):
        low = part.lower()
        if part != low or len(part) == 1 or low in _KEEP or not part[0].isalpha() or (low in _SMALL and not
                                                                                          (first and i == 0)):
            out.append(part)
        else:
            out.append(part[0].upper() + part[1:])
    return "-".join(out)


_UNITS = {"km", "rpm", "mm", "kW", "kWh", "Wh", "Nm", "Hz", "ms", "kg", "min", "h", "s", "m", "A", "V", "W", "T"}


@lru_cache(maxsize=4096)
def title_case(text: str) -> str:
    """``text`` in Title Case (see the module documentation)."""
    res, pos = [], 0
    for m in _WORD.finditer(text):
        start, end = m.span()
        before = text[pos:start]
        prev = text[start - 1] if start else ""
        nxt = text[end] if end < len(text) else ""
        w = m.group()
        symbol = (prev and prev in "_^.\\{$/=") or (nxt and nxt in "_^{") or prev.isdigit() or nxt == "."
        in_unit = text.rfind("[", 0, start) > text.rfind("]", 0, start) or (
            w in _UNITS and prev == " " and start >= 2 and text[start - 2].isdigit())  # "120 km/h", "9500 rpm"
        first = not res or before.rstrip().endswith(_AFTER) and not before.rstrip().endswith("(")
        res.append(before + (w if symbol or in_unit else _word(w, first)))
        pos = end
    res.append(text[pos:])
    return "".join(res)


def title_case_figure(fig) -> None:
    """Title Case for the titles and axis labels of a drawn matplotlib figure (text only: fonts and colours stay)."""
    texts = [getattr(fig, "_suptitle", None)]
    for ax in fig.axes:
        texts += [ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None),
                  ax.xaxis.label, ax.yaxis.label, getattr(getattr(ax, "zaxis", None), "label", None)]
    for t in texts:
        if t is not None and t.get_text():
            t.set_text(title_case(t.get_text()))
