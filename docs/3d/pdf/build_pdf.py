"""Build the TorqueForge 3D documentation PDF from the HTML chapters (PySide6 only, no other dependency).

    .venv/Scripts/python.exe docs/3d/pdf/build_pdf.py                 # PDF from the existing figures
    .venv/Scripts/python.exe docs/3d/pdf/build_pdf.py --figures       # first (re)make all figures
    .venv/Scripts/python.exe docs/3d/pdf/build_pdf.py --figures --no-gui --no-fem
    .venv/Scripts/python.exe docs/3d/pdf/build_pdf.py --png 1 5 12    # also render these pages to PNG (check)

Input
-----
* ``title.html`` – the title page (first page, no header/footer).
* ``chapters/*.html`` – **every** file, in name order (``10_overview.html``, ``20_…``, ``60_axial_flux.html``, …).
  A file whose name starts with ``9`` is an appendix (lettered A, B, …), the others are numbered chapters 1, 2, ….
  Each chapter is an HTML fragment that starts with one ``<h1>``; ``<h2>``/``<h3>`` are its sections. Chapter and
  section numbers, the table of contents and the figure/table numbers are generated here.
* ``style.css`` – the stylesheet (Qt's rich-text CSS subset).

Markup conventions in the chapters
----------------------------------
* Figure: ``<div class="figure" id="fig-NAME"><img src="figures/x.png" width="90%"><p class="caption">Text</p></div>``
  → "Figure n: Text"; ``width`` in % of the text width (default 100 %). Reference in the text: ``{fig:NAME}``.
* Table caption: ``<p class="tcaption" id="tab-NAME">Text</p>`` above the table → "Table n: Text"; ``{tab:NAME}``.
* Chapter reference: ``{ch:FILE_STEM}`` → the chapter number (e.g. ``{ch:50_fem}`` → "5").
* A literal ``{fig:x}`` (in a code example) is written ``{{fig:x}}``.
* Code: ``<pre class="code">…</pre>`` (shaded box), note box: ``<div class="note">…</div>``.
* A missing image is replaced by a visible placeholder line (the build does not fail).

Layout: A4, 20 mm side margins, header (chapter title) and footer (document title, page n / N), Segoe UI 10 pt.
The document is laid out at 96 px per inch (CSS px = 1/96 in) and drawn scaled into a 300 dpi QPdfWriter, so text
stays vector text and images are embedded at their own resolution.
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHAPTERS = HERE / "chapters"
OUT = HERE / "TorqueForge3D_Documentation.pdf"
DOC_TITLE = "TorqueForge 3D – Documentation"

MM_PER_IN = 25.4
LAYOUT_DPI = 96.0  # document units: CSS px
PDF_DPI = 300
PAGE_W_MM, PAGE_H_MM = 210.0, 297.0
MARGIN_L_MM = MARGIN_R_MM = 20.0
MARGIN_T_MM, MARGIN_B_MM = 22.0, 20.0


def mm_to_px(mm: float) -> float:
    return mm / MM_PER_IN * LAYOUT_DPI


TEXT_W = mm_to_px(PAGE_W_MM - MARGIN_L_MM - MARGIN_R_MM)
TEXT_H = mm_to_px(PAGE_H_MM - MARGIN_T_MM - MARGIN_B_MM)


# ----------------------------------------------------------------------------------------------------------- HTML
def chapter_files() -> list[Path]:
    return sorted(p for p in CHAPTERS.glob("*.html") if not p.name.startswith("_"))


def number_chapters(files: list[Path]) -> list[tuple[Path, str]]:
    """(file, label): "1", "2", … for chapters, "A", "B", … for appendices (file name starting with 9)."""
    out, n, a = [], 0, 0
    for f in files:
        if f.name.startswith("9"):
            out.append((f, chr(ord("A") + a)))
            a += 1
        else:
            n += 1
            out.append((f, str(n)))
    return out


def img_width_px(attr: str | None) -> float:
    if not attr:
        return TEXT_W
    attr = attr.strip()
    if attr.endswith("%"):
        return TEXT_W * float(attr[:-1]) / 100.0
    return float(attr)


def process_chapter(text: str, label: str, appendix: bool, counters: dict, refs: dict) -> tuple[str, list]:
    """Numbers headings, figures and tables of one chapter; returns (html, headings)."""
    headings = []  # (level, number, title)
    sec = [0, 0]

    def heading(m):
        level, attrs, title = int(m.group(1)), m.group(2), m.group(3)
        plain = re.sub(r"<[^>]+>", "", title).strip()
        if level == 1:
            num = f"Appendix {label}" if appendix else label
            headings.append((1, num, plain))
            cls = ' style="page-break-before: always"'
            prefix = f"{num}  " if appendix else f"{num}&nbsp;&nbsp;"
            return f"<h1{attrs}{cls}>{prefix}{title}</h1>"
        if level == 2:
            sec[0] += 1
            sec[1] = 0
            num = f"{label}.{sec[0]}"
        elif level == 3:
            sec[1] += 1
            num = f"{label}.{sec[0]}.{sec[1]}"
        else:
            return m.group(0)
        headings.append((level, num, plain))
        return f"<h{level}{attrs}>{num}&nbsp;&nbsp;{title}</h{level}>"

    text = re.sub(r"<h([1-3])([^>]*)>(.*?)</h\1>", heading, text, flags=re.DOTALL)

    def figure(m):
        attrs, body = m.group(1), m.group(2)
        counters["fig"] += 1
        n = counters["fig"]
        idm = re.search(r'id="fig-([\w-]+)"', attrs)
        if idm:
            refs[f"fig:{idm.group(1)}"] = f"Figure {n}"
        body = re.sub(r'<p class="caption">', f'<p class="caption"><b>Figure {n}:</b> ', body, count=1)
        return f'<div class="figure"{attrs}>{body}</div>'

    text = re.sub(r'<div class="figure"([^>]*)>(.*?)</div>', figure, text, flags=re.DOTALL)

    def tcaption(m):
        attrs, body = m.group(1), m.group(2)
        counters["tab"] += 1
        n = counters["tab"]
        idm = re.search(r'id="tab-([\w-]+)"', attrs)
        if idm:
            refs[f"tab:{idm.group(1)}"] = f"Table {n}"
        return f'<p class="tcaption"{attrs}><b>Table {n}:</b> {body}</p>'

    text = re.sub(r'<p class="tcaption"([^>]*)>(.*?)</p>', tcaption, text, flags=re.DOTALL)
    return text, headings


def finish_html(text: str, refs: dict, missing: list) -> str:
    """References, image widths, code boxes, note boxes (Qt rich text has no box model for <div>)."""

    def ref(m):
        key = m.group(1)
        if key not in refs:
            missing.append(f"reference {{{key}}}")
            return f"[?{html.escape(key)}]"
        return refs[key]

    # {{fig:x}} is a literal "{fig:x}" (e.g. in code examples), {fig:x} a reference
    text = re.sub(r"\{\{((?:fig|tab|ch):[\w-]+)\}\}", lambda m: f"&#123;{m.group(1)}&#125;", text)
    text = re.sub(r"\{((?:fig|tab|ch):[\w-]+)\}", ref, text)

    def img(m):
        tag = m.group(0)
        src = re.search(r'src="([^"]+)"', tag).group(1)
        w = re.search(r'width="([^"]+)"', tag)
        path = HERE / src
        if not path.is_file():
            missing.append(f"image {src}")
            return f'<span class="missing">[figure missing: {html.escape(src)}]</span>'
        width = img_width_px(w.group(1) if w else None)
        IMAGES[src] = path
        return f'<img src="{src}" width="{width:.0f}">'

    text = re.sub(r"<img\b[^>]*>", img, text)
    text = re.sub(r'<pre class="code">(.*?)</pre>',
                  lambda m: ('<table class="code" width="100%" cellspacing="0" cellpadding="6"><tr><td>'
                             f"<pre>{m.group(1).strip(chr(10))}</pre></td></tr></table>"), text, flags=re.DOTALL)
    text = re.sub(r'<div class="note">(.*?)</div>',
                  lambda m: ('<table class="note" width="100%" cellspacing="0" cellpadding="7"><tr><td>'
                             f"{m.group(1)}</td></tr></table>"), text, flags=re.DOTALL)
    return text


IMAGES: dict[str, Path] = {}


def toc_html(entries: list, pages: list | None) -> str:
    rows = []
    for i, (level, num, title) in enumerate(entries):
        page = str(pages[i]) if pages else "00"
        if level == 1:
            num = num.split()[-1]  # "Appendix A" -> "A" (the column is narrow)
            rows.append(f'<tr><td class="toc1n" width="6%">{num}</td><td class="toc1">{html.escape(title)}</td>'
                        f'<td class="toc1p">{page}</td></tr>')
        else:
            rows.append(f'<tr><td class="toc2n" width="6%"></td><td class="toc2">{num}&nbsp;&nbsp;{html.escape(title)}</td>'
                        f'<td class="toc2p">{page}</td></tr>')
    return ('<p class="toctitle" style="page-break-before: always">Contents</p>'
            '<table class="toc" width="100%" cellspacing="0" cellpadding="1.5">' + "".join(rows) + "</table>")


def assemble(pages: list | None = None) -> tuple[str, list, list]:
    missing: list = []
    counters = {"fig": 0, "tab": 0}
    refs: dict = {}
    parts, toc = [], []
    for f, label in number_chapters(chapter_files()):
        refs[f"ch:{f.stem}"] = label
    for f, label in number_chapters(chapter_files()):
        text = f.read_text(encoding="utf-8")
        body, heads = process_chapter(text, label, f.name.startswith("9"), counters, refs)
        parts.append(body)
        toc += [h for h in heads if h[0] <= 2]
    title = (HERE / "title.html").read_text(encoding="utf-8")
    title = title.replace("{date}", time.strftime("%d %B %Y")).replace("{chapters}", str(len(chapter_files())))
    body = title + toc_html(toc, pages) + "".join(parts)
    body = finish_html(body, refs, missing)
    css = (HERE / "style.css").read_text(encoding="utf-8")
    doc = f"<html><head><style>{css}</style></head><body>{body}</body></html>"
    return doc, toc, missing


# ----------------------------------------------------------------------------------------------------------- Qt
def make_document(html_text: str):
    from PySide6.QtCore import QSizeF, QUrl
    from PySide6.QtGui import QFont, QImage, QTextDocument

    doc = QTextDocument()
    dev = QImage(8, 8, QImage.Format.Format_RGB32)  # paint device fixing the layout resolution to 96 dpi
    dpm = round(LAYOUT_DPI / 0.0254)
    dev.setDotsPerMeterX(dpm)
    dev.setDotsPerMeterY(dpm)
    doc.documentLayout().setPaintDevice(dev)
    DEVICES.append(dev)
    font = QFont("Segoe UI", 10)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    doc.setDefaultFont(font)
    doc.setDocumentMargin(0)
    for src, path in IMAGES.items():
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(src), QImage(str(path)))
    doc.setPageSize(QSizeF(TEXT_W, TEXT_H))
    doc.setHtml(html_text)
    doc.setPageSize(QSizeF(TEXT_W, TEXT_H))
    return doc


DEVICES: list = []  # keep the layout paint devices alive


def heading_positions(doc) -> list[tuple[int, int, str]]:
    """(level, page index (0-based), text) of every h1/h2 block, in document order."""
    out = []
    lay = doc.documentLayout()
    block = doc.begin()
    while block.isValid():
        lvl = block.blockFormat().headingLevel()
        if lvl in (1, 2):
            y = lay.blockBoundingRect(block).top()
            if block.layout() is not None and block.layout().lineCount():
                y += block.layout().lineAt(0).y()  # first line (a page break moves it, not the block top)
            out.append((lvl, int((y + 2.0) // TEXT_H), block.text()))  # +2 px: rounding at page tops
        block = block.next()
    return out


def render_pdf(doc, toc_entries: list, path: Path) -> int:
    from PySide6.QtCore import QMarginsF, QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen

    writer = QPdfWriter(str(path))
    writer.setResolution(PDF_DPI)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
    writer.setTitle(DOC_TITLE)
    writer.setCreator("docs/3d/pdf/build_pdf.py (PySide6 QTextDocument + QPdfWriter)")
    n_pages = doc.pageCount()
    heads = heading_positions(doc)
    chapter_of_page = {}
    current = ""
    h1 = [(p, t) for lvl, p, t in heads if lvl == 1]
    for page in range(n_pages):
        for p, t in h1:
            if p <= page:
                current = t
        chapter_of_page[page] = current
    chapter_start = {p for p, _ in h1}

    scale = PDF_DPI / LAYOUT_DPI
    dev_mm = PDF_DPI / MM_PER_IN
    painter = QPainter(writer)
    small = QFont("Segoe UI", 8)
    grey = QColor("#6b7280")
    for page in range(n_pages):
        if page:
            writer.newPage()
        painter.save()
        painter.translate(MARGIN_L_MM * dev_mm, MARGIN_T_MM * dev_mm)
        painter.scale(scale, scale)
        painter.translate(0, -page * TEXT_H)
        doc.drawContents(painter, QRectF(0, page * TEXT_H, TEXT_W, TEXT_H))
        painter.restore()
        if page == 0:
            continue  # title page: no header / footer
        painter.save()
        painter.setFont(small)
        painter.setPen(QPen(grey))
        x0, x1 = MARGIN_L_MM * dev_mm, (PAGE_W_MM - MARGIN_R_MM) * dev_mm
        y_head = (MARGIN_T_MM - 9) * dev_mm
        y_foot = (PAGE_H_MM - MARGIN_B_MM + 9) * dev_mm
        if page not in chapter_start and chapter_of_page.get(page):
            painter.drawText(QRectF(x0, y_head - 40, x1 - x0, 40), int(Qt.AlignmentFlag.AlignRight |
                                                                      Qt.AlignmentFlag.AlignBottom),
                             chapter_of_page[page])
            painter.setPen(QPen(QColor("#d1d5db"), 3))
            painter.drawLine(QPointF(x0, y_head + 12), QPointF(x1, y_head + 12))
            painter.setPen(QPen(grey))
        painter.setPen(QPen(QColor("#d1d5db"), 3))
        painter.drawLine(QPointF(x0, y_foot - 52), QPointF(x1, y_foot - 52))
        painter.setPen(QPen(grey))
        painter.drawText(QRectF(x0, y_foot - 45, x1 - x0, 50), int(Qt.AlignmentFlag.AlignLeft |
                                                                   Qt.AlignmentFlag.AlignTop), DOC_TITLE)
        painter.drawText(QRectF(x0, y_foot - 45, x1 - x0, 50), int(Qt.AlignmentFlag.AlignRight |
                                                                   Qt.AlignmentFlag.AlignTop),
                         f"{page + 1} / {n_pages}")
        painter.restore()
    painter.end()
    return n_pages


def render_png(pdf: Path, pages: list[int], out_dir: Path) -> list[Path]:
    """Render pages (1-based) of the PDF to PNG with QtPdf (a visual check)."""
    from PySide6.QtCore import QSize
    from PySide6.QtPdf import QPdfDocument

    pdoc = QPdfDocument()
    pdoc.load(str(pdf))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in pages:
        if not 1 <= p <= pdoc.pageCount():
            continue
        size = pdoc.pagePointSize(p - 1)
        img = pdoc.render(p - 1, QSize(int(size.width() * 1.6), int(size.height() * 1.6)))
        path = out_dir / f"page_{p:02d}.png"
        img.save(str(path))
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figures", action="store_true", help="run make_figures.py first")
    ap.add_argument("--no-gui", action="store_true", help="with --figures: no GUI screenshots")
    ap.add_argument("--no-fem", action="store_true", help="with --figures: no figure that runs a 3D FEM solve")
    ap.add_argument("--out", default=str(OUT), help="output PDF")
    ap.add_argument("--png", nargs="*", type=int, help="also render these pages to PNG (docs/3d/pdf/_check/)")
    a = ap.parse_args(argv)

    if a.figures:
        cmd = [sys.executable, str(HERE / "make_figures.py")]
        cmd += ["--no-gui"] if a.no_gui else []
        cmd += ["--no-fem"] if a.no_fem else []
        print("make_figures:", " ".join(cmd[1:]), flush=True)
        r = subprocess.run(cmd, check=False, cwd=ROOT)
        if r.returncode:
            print("some figures failed (see docs/3d/pdf/figures/_log.txt) – building the PDF anyway")

    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 – fonts need an application

    # pass 1: layout with placeholder page numbers -> where the headings land; pass 2: with the numbers
    html_text, toc, missing = assemble(None)
    doc = make_document(html_text)
    pages = [p + 1 for lvl, p, _ in heading_positions(doc)]
    for _ in range(3):
        html_text, toc, missing = assemble(pages)
        doc = make_document(html_text)
        new = [p + 1 for lvl, p, _ in heading_positions(doc)]
        if new == pages:
            break
        pages = new
    if len(pages) != len(toc):
        print(f"warning: {len(toc)} TOC entries but {len(pages)} headings found in the layout")
    out = Path(a.out)
    n = render_pdf(doc, toc, out)
    print(f"{out}: {n} pages, {len(IMAGES)} images, {len(chapter_files())} chapters")
    for m in sorted(set(missing)):
        print(f"  missing: {m}")
    if a.png:
        for p in render_png(out, a.png, HERE / "_check"):
            print(f"  page image: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
