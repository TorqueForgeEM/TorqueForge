"""A minimal Excel workbook writer (.xlsx, Office Open XML SpreadsheetML), standard library only.

One sheet per table; numbers are stored as numbers and texts as inline strings, so the workbook opens the same in
Excel in every language and regional setting (a CSV file is read with the system's list separator and decimal
symbol: in de-DE ";" and ",", so a "," separated file lands in one column and "25.1" becomes a date). The first row
is bold and frozen. NaN is written as an empty cell, ±inf as the text "inf" / "-inf". No formulas, shared strings or
number formats.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import zipfile
from xml.sax.saxutils import escape

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_ILLEGAL_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
_BAD_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")
MAX_ROWS, MAX_COLUMNS = 1_048_576, 16_384

_STYLES = (
    f'{_HEAD}<styleSheet xmlns="{_MAIN}">'
    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
    '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
    '</fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
)


def column_letter(index: int) -> str:
    """0 -> "A", 25 -> "Z", 26 -> "AA"."""
    s, n = "", index + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _cell(ref: str, v, style: str = "") -> str:
    if v is None or (isinstance(v, str) and v == ""):
        return ""
    if isinstance(v, bool):
        return f'<c r="{ref}"{style} t="b"><v>{int(v)}</v></c>'
    if not isinstance(v, str):
        try:
            f = float(v)
        except (TypeError, ValueError):
            v = str(v)
        else:
            if math.isnan(f):
                return ""
            if math.isinf(f):
                v = "inf" if f > 0 else "-inf"
            else:
                return f'<c r="{ref}"{style}><v>{f!r}</v></c>'
    text = escape(_ILLEGAL_XML.sub("", v))
    return f'<c r="{ref}"{style} t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>'


def _sheet_xml(rows: list) -> str:
    if len(rows) > MAX_ROWS:
        raise ValueError(f"{len(rows)} rows: more than an Excel sheet holds ({MAX_ROWS}).")
    width = max((len(r) for r in rows), default=0)
    if width > MAX_COLUMNS:
        raise ValueError(f"{width} columns: more than an Excel sheet holds ({MAX_COLUMNS}).")
    letters = [column_letter(j) for j in range(width)]
    parts = [f'{_HEAD}<worksheet xmlns="{_MAIN}" xmlns:r="{_REL}">',
             ('<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
              'state="frozen"/></sheetView></sheetViews><sheetData>')]
    for i, row in enumerate(rows, start=1):
        style = ' s="1"' if i == 1 else ""
        cells = "".join(_cell(f"{letters[j]}{i}", v, style) for j, v in enumerate(row))
        parts.append(f'<row r="{i}">{cells}</row>')
    parts.append("</sheetData></worksheet>")
    return "".join(parts)


def _sheet_names(names: list[str]) -> list[str]:
    """Valid, unique sheet names (≤ 31 characters, none of []:*?/\\, unique ignoring case)."""
    out, seen = [], set()
    for name in names:
        base = _BAD_SHEET_CHARS.sub("_", str(name)).strip("'")[:31] or "Sheet"
        cand, k = base, 2
        while cand.lower() in seen:
            suffix = f"_{k}"
            cand, k = base[:31 - len(suffix)] + suffix, k + 1
        seen.add(cand.lower())
        out.append(cand)
    return out


def write_workbook(path: str, sheets: list[tuple[str, list]]) -> str:
    """Write ``sheets`` – ``[(name, rows)]``, rows: lists of numbers / texts / None – as an .xlsx file. The file is
    written to a temporary file next to it first: a failed export leaves no broken workbook (and an older one in place).
    Returns ``path``."""
    names = _sheet_names([n for n, _ in sheets])
    n = len(sheets)
    content_types = (
        f'{_HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                  'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                  for i in range(1, n + 1))
        + "</Types>")
    root_rels = (f'{_HEAD}<Relationships xmlns="{_PKG_REL}"><Relationship Id="rId1" '
                 f'Type="{_REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    workbook = (f'{_HEAD}<workbook xmlns="{_MAIN}" xmlns:r="{_REL}"><sheets>'
                + "".join(f'<sheet name="{escape(name, {chr(34): "&quot;"})}" sheetId="{i}" r:id="rId{i}"/>'
                          for i, name in enumerate(names, start=1))
                + "</sheets></workbook>")
    wb_rels = (f'{_HEAD}<Relationships xmlns="{_PKG_REL}">'
               + "".join(f'<Relationship Id="rId{i}" Type="{_REL}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                         for i in range(1, n + 1))
               + f'<Relationship Id="rId{n + 1}" Type="{_REL}/styles" Target="styles.xml"/></Relationships>')
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(suffix=".xlsx.tmp", dir=folder)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", root_rels)
            z.writestr("xl/workbook.xml", workbook)
            z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
            z.writestr("xl/styles.xml", _STYLES)
            for i, (_, rows) in enumerate(sheets, start=1):
                z.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(rows))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def read_workbook(path: str) -> dict[str, list[list]]:
    """The sheets of a workbook written by :func:`write_workbook` (``{name: rows}``; numbers as float, empty cells
    as None) – for tests and round trips."""
    import xml.etree.ElementTree as ET

    ns = {"m": _MAIN, "r": _REL}
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels}
        out = {}
        for sh in wb.find("m:sheets", ns):
            xml = ET.fromstring(z.read("xl/" + target[sh.get(f"{{{_REL}}}id")]))
            rows = []
            for row in xml.find("m:sheetData", ns):
                cells: dict[int, object] = {}
                for c in row:
                    ref = c.get("r")
                    col = 0
                    for ch in re.match(r"[A-Z]+", ref).group(0):
                        col = col * 26 + ord(ch) - 64
                    t = c.get("t")
                    if t == "inlineStr":
                        cells[col - 1] = "".join(x.text or "" for x in c.iter(f"{{{_MAIN}}}t"))
                    elif t == "b":
                        cells[col - 1] = c.find("m:v", ns).text == "1"
                    else:
                        cells[col - 1] = float(c.find("m:v", ns).text)
                width = max(cells) + 1 if cells else 0
                rows.append([cells.get(j) for j in range(width)])
            out[sh.get("name")] = rows
        return out
