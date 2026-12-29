"""Tables shown as rich text."""

from __future__ import annotations

from . import theme


def info_table(sections: list[tuple[str, list[tuple[str, str, str]]]], warnings: list[str] = ()) -> str:
    """Compact HTML table (quantity | value | unit) with section headers; warnings in red on top."""
    t = theme.current()
    html = "".join(f"<p style='color:{t.status['error'][1]}; margin:0 0 4px 0'>{w}</p>" for w in warnings)
    html += "<table width='100%' cellspacing='0' cellpadding='0'>"
    line = f"<tr><td colspan='3' bgcolor='{t.line}' style='font-size:1px; line-height:1px' height='1'></td></tr>"
    for n, (title, rows) in enumerate(sections):
        top = 14 if n else 4
        html += (f"<tr><td colspan='3' style='padding-top:{top}px; padding-bottom:6px; font-size:14px; "
                 f"font-weight:600'>{title}</td></tr>")
        for name, value, unit in rows:
            cell = "padding-top:5px; padding-bottom:5px"
            html += (f"<tr><td style='{cell}'>{name}</td><td align='right' style='{cell}'>{value}</td>"
                     f"<td width='52' style='{cell}; padding-left:8px; color:{t.muted}'>{unit}</td></tr>{line}")
    return html + "</table>"
