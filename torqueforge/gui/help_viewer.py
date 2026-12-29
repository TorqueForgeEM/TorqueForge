"""The documentation inside the program: a window with the contents of the books, a search and the pages.

The pages are built by ``docs/handbook/build.py`` into ``torqueforge/help`` (Qt rich text, formulas as images); this
module only shows them. ``show_help()`` opens the window (one per program) at a page, a section or the entry of an
input (``show_help(param="R_out")`` – the "?" of every input links there).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QGuiApplication, QImage, QKeySequence, QShortcut, QTextDocument
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

HELP_DIR = Path(__file__).resolve().parents[1] / "help"
HANDBOOK = {"de": "handbuch", "en": "handbook"}  # the two editions of the handbook; the other books are English
LANGUAGES = (("de", "Deutsch"), ("en", "English"))
PAGE_MAX_PX = 980  # width of the text column: long lines are hard to read
_window: HelpWindow | None = None


@lru_cache(maxsize=1)
def _toc() -> list:
    try:
        books = json.loads((HELP_DIR / "toc.json").read_text(encoding="utf-8"))
    except OSError:
        return []
    try:
        import torqueforge3d  # noqa: F401 – the 3D book only where the 3D additions are installed
    except ImportError:
        books = [b for b in books if b["id"] != "3d"]
    return books


def language() -> str:
    """Language of the handbook: the last choice in the Help window, else German on a German system, else English."""
    from PySide6.QtCore import QLocale, QSettings

    lang = QSettings("TorqueForge", "TorqueForge").value("help/language", "")
    if lang in HANDBOOK:
        return lang
    return "de" if QLocale.system().language() == QLocale.Language.German else "en"


def set_language(lang: str) -> None:
    from PySide6.QtCore import QSettings

    QSettings("TorqueForge", "TorqueForge").setValue("help/language", lang)


def books(lang: str | None = None) -> list:
    """The books shown: the handbook in ``lang`` first, then the English books (scripting API, 3D)."""
    lang = lang or language()
    own = HANDBOOK.get(lang)
    others = set(HANDBOOK.values()) - {own}
    shown = [b for b in _toc() if b["id"] not in others]
    if not any(b["id"] == own for b in shown):  # (an edition that is not built: the other one)
        shown = [b for b in _toc() if b["id"] in HANDBOOK.values()][:1] + [b for b in shown]
    return sorted(shown, key=lambda b: b["id"] not in HANDBOOK.values())


def start_page(lang: str | None = None) -> str:
    return f"{books(lang)[0]['id']}/index.html" if books(lang) else "handbuch/index.html"


def localized(target: str, lang: str | None = None) -> str:
    """``target`` in the handbook edition of ``lang`` (the pages of both editions have the same names)."""
    lang = lang or language()
    book, _, rest = target.partition("/")
    if book in HANDBOOK.values() and book != HANDBOOK[lang]:
        other = f"{HANDBOOK[lang]}/{rest}"
        if (HELP_DIR / other.partition("#")[0]).is_file():
            return other
    return target


@lru_cache(maxsize=1)
def _params() -> dict:
    try:
        return json.loads((HELP_DIR / "params.json").read_text(encoding="utf-8"))
    except OSError:
        return {}


@lru_cache(maxsize=1)
def _search_index() -> list:
    try:
        entries = json.loads((HELP_DIR / "search.json").read_text(encoding="utf-8"))
    except OSError:
        return []
    return entries


def has_help() -> bool:
    """The documentation is installed (the build output is present)."""
    return (HELP_DIR / "toc.json").is_file()


def param_target(key: str, lang: str | None = None) -> str | None:
    """Page and anchor of an input's entry in the parameter reference of the handbook in ``lang`` (None if it has
    none)."""
    entry = _params().get(key)
    if isinstance(entry, dict):
        return entry.get(lang or language()) or next(iter(entry.values()), None)
    return entry


def search(text: str, limit: int = 60) -> list[dict]:
    """Sections whose title or text contain every word of ``text`` (case ignored), best first: words in the title
    count most, then how often the words occur."""
    words = [w for w in re.split(r"\s+", text.lower().strip()) if w]
    if not words:
        return []
    shown = {b["id"] for b in books()}
    hits = []
    for e in _search_index():
        if e["book"] not in shown:
            continue
        title, body = e["title"].lower(), e["text"].lower()
        if not all(w in title or w in body for w in words):
            continue
        score = sum(10 * (w in title) + min(body.count(w), 10) for w in words)
        hits.append((score, e))
    hits.sort(key=lambda t: -t[0])
    return [e for _s, e in hits[:limit]]


def snippet(text: str, words: list[str], width: int = 150) -> str:
    """A piece of ``text`` around the first word found."""
    low = text.lower()
    pos = min((low.find(w) for w in words if low.find(w) >= 0), default=0)
    start = max(pos - width // 3, 0)
    piece = text[start:start + width]
    return ("…" if start else "") + piece + ("…" if start + width < len(text) else "")


class _Page(QTextBrowser):
    """The page: figure widths given in % of the column become pixels of the current width (Qt rich text knows
    only pixel widths); a resize lays the page out again."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._width = 0
        self._relayout = QTimer(self, singleShot=True, interval=150, timeout=self._reload_keep_place)
        self.anchor = ""  # the anchor opened last, while the reader has not scrolled away from it
        self.verticalScrollBar().sliderMoved.connect(self._scrolled)

    def _scrolled(self, *_a) -> None:
        self.anchor = ""

    def wheelEvent(self, event) -> None:
        self.anchor = ""
        super().wheelEvent(event)

    def show_anchor(self, anchor: str) -> None:
        self.anchor = anchor
        self.scrollToAnchor(anchor)

    def _column(self) -> int:
        return max(min(self.viewport().width() - 24, PAGE_MAX_PX), 300)

    def loadResource(self, kind: int, url: QUrl):
        if kind == QTextDocument.ResourceType.HtmlResource and url.isLocalFile():
            try:
                text = Path(url.toLocalFile()).read_text(encoding="utf-8")
            except OSError:
                return f"<p>Page not found: {url.toLocalFile()}</p>"
            self._width = self._column()
            col = self._width - 2 * self.document().documentMargin()
            text = re.sub(r'(<img\b[^>]*?)width="([\d.]+)%"',
                          lambda m: f'{m.group(1)}width="{float(m.group(2)) / 100 * col:.0f}"', text)
            self._img_width = {Path(src).name: float(w) for src, w in re.findall(
                r'<img src="([^"]+)"[^>]*?width="([\d.]+)"', text)}
            return text
        if kind == QTextDocument.ResourceType.ImageResource and url.isLocalFile():
            return self._image(url.toLocalFile())
        return super().loadResource(kind, url)

    def _image(self, path: str) -> QImage:
        """The image at its shown size, scaled smoothly for the screen (Qt rich text scales without smoothing:
        thin strokes such as the bars of "=" in a formula would vanish)."""
        img = QImage(path)
        width = getattr(self, "_img_width", {}).get(Path(path).name)
        if img.isNull() or not width:
            return img
        dpr = self.devicePixelRatioF()
        px = max(round(width * dpr), 1)
        if px < img.width():
            img = img.scaledToWidth(px, Qt.TransformationMode.SmoothTransformation)
        img.setDevicePixelRatio(img.width() / width)
        return img

    def resizeEvent(self, event) -> None:
        # a centred column of at most PAGE_MAX_PX (long lines are hard to read): margins beside the viewport
        full = event.size().width() + sum(self._margins())
        side = max((full - PAGE_MAX_PX) // 2, 0)
        if self._margins() != (side, side):
            self.setViewportMargins(side, 0, side, 0)
        super().resizeEvent(event)
        if self._width and abs(self._column() - self._width) > 24:
            self._relayout.start()

    def _margins(self) -> tuple[int, int]:
        m = self.viewportMargins()
        return m.left(), m.right()

    def _reload_keep_place(self) -> None:
        bar = self.verticalScrollBar()
        frac = bar.value() / max(bar.maximum(), 1)
        anchor = self.anchor
        self.reload()
        if anchor:
            self.show_anchor(anchor)
        else:
            bar.setValue(round(frac * bar.maximum()))


class HelpWindow(QWidget):
    """Contents (books, parts, chapters, sections) or search results on the left, the page on the right."""

    def __init__(self):
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("TorqueForge – Documentation")
        self.resize(1280, 860)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        split = QSplitter()
        root.addWidget(split)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(8, 8, 4, 8)
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search the documentation…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(lambda _t: self._search_timer.start())
        self._search_timer = QTimer(self, singleShot=True, interval=200, timeout=self._run_search)
        sv.addWidget(self.search_box)
        self.side_stack = QStackedWidget()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemClicked.connect(self._on_item)
        self.tree.itemActivated.connect(self._on_item)
        self.results = QTreeWidget()
        self.results.setHeaderHidden(True)
        self.results.setRootIsDecorated(False)
        self.results.setWordWrap(True)
        self.results.itemClicked.connect(self._on_item)
        self.results.itemActivated.connect(self._on_item)
        self.side_stack.addWidget(self.tree)
        self.side_stack.addWidget(self.results)
        sv.addWidget(self.side_stack, 1)
        split.addWidget(side)

        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(4, 8, 8, 8)
        bar = QHBoxLayout()
        self.back_btn, self.fwd_btn, home = QToolButton(), QToolButton(), QToolButton()
        for b, text, tip in ((self.back_btn, "‹ Back", "Back (Alt+Left)"), (self.fwd_btn, "Forward ›",
                                                                            "Forward (Alt+Right)"),
                             (home, "Contents", "The start page of the handbook")):
            b.setText(text)
            b.setToolTip(tip)
            bar.addWidget(b)
        self.where = QLabel()
        self.where.setObjectName("hint")
        bar.addSpacing(12)
        bar.addWidget(self.where, 1)
        self.lang_combo = QComboBox()
        for code, name in LANGUAGES:
            self.lang_combo.addItem(name, code)
        self.lang_combo.setCurrentIndex(max(self.lang_combo.findData(language()), 0))
        self.lang_combo.setToolTip("Language of the handbook (the scripting API and TorqueForge 3D are in English)")
        self.lang_combo.currentIndexChanged.connect(self._on_language)
        bar.addWidget(self.lang_combo)
        mv.addLayout(bar)
        self.page = _Page()
        self.page.setSearchPaths([str(HELP_DIR)])
        mv.addWidget(self.page, 1)
        split.addWidget(main)
        split.setStretchFactor(1, 1)
        split.setSizes([320, 960])

        self.back_btn.clicked.connect(self.page.backward)
        self.fwd_btn.clicked.connect(self.page.forward)
        home.clicked.connect(lambda: self.open(start_page()))
        self.page.backwardAvailable.connect(self.back_btn.setEnabled)
        self.page.forwardAvailable.connect(self.fwd_btn.setEnabled)
        self.page.sourceChanged.connect(self._on_source)
        self.back_btn.setEnabled(False)
        self.fwd_btn.setEnabled(False)
        QShortcut(QKeySequence.StandardKey.Find, self, activated=lambda: (self.search_box.setFocus(),
                                                                          self.search_box.selectAll()))
        QShortcut(QKeySequence("Esc"), self.search_box, activated=self.search_box.clear)
        self._items: dict[str, QTreeWidgetItem] = {}
        self._fill_tree()

    # ------------------------------------------------------------------ contents
    def _on_language(self, _i: int) -> None:
        set_language(self.lang_combo.currentData())
        self.tree.clear()
        self._items.clear()
        self._fill_tree()
        url = self.page.source()
        try:
            rel = Path(url.toLocalFile()).resolve().relative_to(HELP_DIR).as_posix()
        except ValueError:
            rel = start_page()
        self.open(rel + (f"#{url.fragment()}" if url.fragment() else ""))
        self._run_search()

    def _fill_tree(self) -> None:
        bold = self.tree.font()
        bold.setBold(True)
        shown = books()
        for b in shown:
            book = QTreeWidgetItem([b["title"]])
            book.setFont(0, bold)
            book.setData(0, Qt.ItemDataRole.UserRole, f"{b['id']}/index.html")
            self.tree.addTopLevelItem(book)
            for part in b["parts"]:
                pit = QTreeWidgetItem([part["title"]])
                pit.setData(0, Qt.ItemDataRole.UserRole, f"{b['id']}/{part['chapters'][0]['file']}.html")
                book.addChild(pit)
                for ch in part["chapters"]:
                    target = f"{b['id']}/{ch['file']}.html"
                    label = f"{'Anhang ' if ch['appendix'] and b['lang'] == 'de' else ''}{ch['num']}  {ch['title']}"
                    cit = QTreeWidgetItem([label])
                    cit.setData(0, Qt.ItemDataRole.UserRole, target)
                    cit.setToolTip(0, ch["title"])
                    pit.addChild(cit)
                    self._items[target] = cit
                    for s in ch["sections"]:
                        if s["level"] != 2:
                            continue
                        sit = QTreeWidgetItem([f"{s['num']}  {s['title']}"])
                        sit.setData(0, Qt.ItemDataRole.UserRole, f"{target}#{s['id']}")
                        sit.setToolTip(0, s["title"])
                        cit.addChild(sit)
                        self._items[f"{target}#{s['id']}"] = sit
            book.setExpanded(b is shown[0])
            if b is shown[0]:
                for i in range(book.childCount()):
                    book.child(i).setExpanded(True)

    def _on_item(self, item: QTreeWidgetItem, _col: int = 0) -> None:
        target = item.data(0, Qt.ItemDataRole.UserRole)
        if target:
            self.open(target)

    def _on_source(self, url: QUrl) -> None:
        try:
            rel = Path(url.toLocalFile()).resolve().relative_to(HELP_DIR).as_posix()
        except ValueError:
            return
        frag = url.fragment()
        item = self._items.get(f"{rel}#{frag}") or self._items.get(rel)
        if item is not None and self.side_stack.currentWidget() is self.tree:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)
            self.tree.blockSignals(False)
        book = next((b["title"] for b in books() if rel.startswith(b["id"] + "/")), "")
        self.where.setText(book)

    # ------------------------------------------------------------------ search
    def _run_search(self) -> None:
        text = self.search_box.text().strip()
        if len(text) < 2:
            self.side_stack.setCurrentWidget(self.tree)
            return
        self.results.clear()
        words = [w for w in text.lower().split() if w]
        titles = {b["id"]: b["title"] for b in books()}
        hits = search(text)
        for e in hits:
            it = QTreeWidgetItem([e["title"]])
            it.setData(0, Qt.ItemDataRole.UserRole, f"{e['book']}/{e['file']}.html#{e['id']}")
            it.setToolTip(0, f"<b>{e['title']}</b> – {titles.get(e['book'], '')}<br>{snippet(e['text'], words)}")
            self.results.addTopLevelItem(it)
        if not hits:
            it = QTreeWidgetItem(["No matches"])
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.results.addTopLevelItem(it)
        self.side_stack.setCurrentWidget(self.results)

    # ------------------------------------------------------------------ navigation
    def open(self, target: str = "") -> None:
        """Show ``book/page.html#anchor`` (relative to the help folder; a page of the handbook in the chosen
        language)."""
        path, _, frag = localized(target or start_page()).partition("#")
        url = QUrl.fromLocalFile(str(HELP_DIR / path))
        if frag:
            url.setFragment(frag)
        self.page.setSource(url)
        self.page.anchor = frag
        if frag:  # (the page is laid out now: scroll the anchor to the top)
            QTimer.singleShot(0, lambda: self.page.show_anchor(frag))

    def changeEvent(self, event) -> None:  # the page keeps its white paper in the dark theme
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self.page.setStyleSheet("QTextBrowser { background: #ffffff; color: #1f2937; }")


def show_help(target: str = "", param: str = "") -> HelpWindow:
    """Open the documentation window (one per program) at ``target`` (``book/page.html#anchor``) or at the entry
    of the input ``param``; the start page if neither is given or found."""
    global _window
    if _window is None:
        _window = HelpWindow()
        _window.page.setStyleSheet("QTextBrowser { background: #ffffff; color: #1f2937; }")
    if param:
        target = param_target(param) or target
    _window.open(target)
    _window.show()
    if _window.isMinimized():
        _window.showNormal()
    _window.raise_()
    _window.activateWindow()
    return _window


class HelpPopup(QFrame):
    """The text of a "?" with a link into the documentation; closes on a click outside or Esc."""

    def __init__(self, text: str, key: str | None, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("helpPopup")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(8)
        body = QLabel(text)
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setFixedWidth(380)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(body)
        if has_help():
            link = QLabel('<a href="#">Open in the documentation ›</a>')
            link.setTextFormat(Qt.TextFormat.RichText)
            link.setToolTip("The entry of this input in the handbook, with the method behind it (F1)")
            link.linkActivated.connect(lambda _h: (self.close(), show_help(param=key or "")))
            v.addWidget(link, 0, Qt.AlignmentFlag.AlignRight)

    def show_at(self, pos: QPoint) -> None:
        self.adjustSize()
        screen = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        x = min(pos.x(), area.right() - self.width())
        y = pos.y() if pos.y() + self.height() <= area.bottom() else pos.y() - self.height() - 22
        self.move(max(x, area.left()), max(y, area.top()))
        self.show()
