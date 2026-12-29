"""TorqueForge design identity: colours derived from the logo (deep blue → sky blue → orange),
a light and a dark theme, the Qt style sheet and matching Matplotlib settings.

Widgets do not hard-code colours; they get an object name or a ``kind`` property that the style
sheet below styles, and HTML/plots take their colours from :func:`current`.
"""

from __future__ import annotations

from dataclasses import dataclass

# Brand colours sampled from the logo
BRAND_BLUE_DARK = "#1B4F9C"
BRAND_BLUE = "#2A86D8"
BRAND_ORANGE = "#F7931E"


@dataclass(frozen=True)
class Theme:
    name: str
    window: str  # main background
    surface: str  # inputs, tables, panels
    surface_alt: str  # alternating rows, info boxes
    text: str
    muted: str
    border: str
    accent: str  # primary actions, selection (brand blue)
    accent_hover: str
    accent_text: str
    highlight: str  # brand orange: current tab, focus, emphasis
    section: str  # table section rows
    status: dict  # kind -> (background, text)
    plot_bg: str
    plot_axes: str
    plot_fg: str
    plot_grid: str
    line: str  # hairlines between rows and sections
    head: str  # the head of a card
    tint: str  # selected tiles, quiet buttons of the brand colour
    ring: str  # the ring around the field being edited
    ink: str  # the brand colour as text (links, values)

    @property
    def dark(self) -> bool:
        return self.name == "dark"


LIGHT = Theme(
    name="light", window="#F3F5F8", surface="#FFFFFF", surface_alt="#F3F5F8", text="#16202E", muted="#56637A",
    border="#CBD2DD", accent=BRAND_BLUE_DARK, accent_hover="#163F7D", accent_text="#FFFFFF",
    highlight=BRAND_ORANGE, section="#E9F0FA",
    status={"idle": ("#EDF0F4", "#16202E"), "info": ("#E9F0FA", "#16202E"), "busy": ("#FFF3DF", "#8A4B00"),
            "ok": ("#DDF2E3", "#17703A"), "warn": ("#FBE6E2", "#A1311C"), "error": ("#FAD9D9", "#B3201A")},
    plot_bg="#FFFFFF", plot_axes="#FFFFFF", plot_fg="#16202E", plot_grid="#EEF1F5",
    line="#DDE2EA", head="#F1F4F8", tint="#E9F0FA", ring="#CFE0F6", ink=BRAND_BLUE_DARK,
)

DARK = Theme(
    name="dark", window="#121826", surface="#1B2333", surface_alt="#222C3F", text="#E3E9F2", muted="#93A1B5",
    border="#334158", accent=BRAND_BLUE, accent_hover="#3D97E6", accent_text="#FFFFFF",
    highlight=BRAND_ORANGE, section="#23365A",
    status={"idle": ("#1F2B40", "#E3E9F2"), "info": ("#1F2B40", "#E3E9F2"), "busy": ("#3D2E12", "#F9C27A"),
            "ok": ("#16351F", "#7EDB9A"), "warn": ("#3F1F18", "#F4A08C"), "error": ("#451B1B", "#FF9C9C")},
    plot_bg="#1B2333", plot_axes="#1B2333", plot_fg="#E3E9F2", plot_grid="#2A364A",
    line="#2C3850", head="#222C3F", tint="#23365A", ring="#2B4A78", ink="#8FBDF0",
)

THEMES = {"light": LIGHT, "dark": DARK}
_current = LIGHT


def current() -> Theme:
    return _current


def resolve(choice: str) -> Theme:
    """``"light"``, ``"dark"`` or ``"system"`` (follows the operating system)."""
    if choice in THEMES:
        return THEMES[choice]
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        dark = QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:  # noqa: BLE001 – older Qt: no colour-scheme hint
        dark = False
    return DARK if dark else LIGHT


def stylesheet(t: Theme) -> str:
    s = t.status
    status_rules = "".join(
        f'QLabel[kind="{k}"] {{ background:{bg}; color:{fg}; padding:6px 10px; border-radius:6px; }}\n'
        for k, (bg, fg) in s.items())
    hover = "#243049" if t.dark else "#F3F5F8"
    fields = ("QLineEdit", "QSpinBox", "QDoubleSpinBox", "QComboBox")
    every = lambda state: ", ".join(f + state for f in fields)
    return f"""
QWidget {{ color:{t.text}; }}
QMainWindow, QTabWidget::pane, QScrollArea, QScrollArea > QWidget > QWidget,
QStackedWidget, QSplitter {{ background:{t.window}; }}
QDialog, QWidget#leftPanel, QWidget#leftPanel QStackedWidget, QWidget#leftPanel QTabWidget::pane,
QWidget#leftPanel QScrollArea, QWidget#leftPanel QScrollArea > QWidget > QWidget,
QDialog QScrollArea, QDialog QScrollArea > QWidget > QWidget, QDialog QTabWidget::pane {{ background:{t.surface}; }}
QWidget#leftPanel {{ border-right:1px solid {t.line}; }}
QSplitter::handle {{ background:transparent; }}
QSplitter#cardSplit {{ background:{t.surface}; }}
QSplitter#cardSplit::handle {{ background:{t.line}; }}
QFrame#hairline {{ background:{t.line}; border:none; }}
QFrame#plotCard, QWidget#plotCard {{ background:{t.surface}; border:1px solid {t.line}; border-radius:8px; }}
QTabWidget::pane {{ border:none; border-top:1px solid {t.line}; top:0; }}
QTabBar {{ qproperty-drawBase:0; }}
QTabBar::tab {{ background:transparent; color:{t.muted}; padding:8px 10px 7px 10px; border:none;
               border-bottom:2px solid transparent; }}
QTabBar::tab:hover {{ color:{t.text}; }}
QTabBar::tab:selected {{ color:{t.text}; border-bottom:2px solid {t.highlight}; font-weight:600; }}
QTabBar#mainTabs::tab {{ padding:14px 14px 13px 14px; }}
QGroupBox {{ border:1px solid {t.border}; border-radius:8px; margin-top:4px; padding:26px 6px 6px 6px;
             background:{t.surface}; }}
QGroupBox::title {{ subcontrol-origin:padding; subcontrol-position:top left; left:11px; top:7px; padding:0;
                    color:{t.text}; font-weight:600; }}
QGroupBox#card, QGroupBox#section {{ border:none; margin:0; padding:0; background:transparent; }}
{", ".join(fields)} {{ min-height:26px; max-height:26px; }}
{", ".join(fields)}, QPlainTextEdit, QTextEdit {{
    background:{t.surface}; border:1px solid {t.border}; border-radius:6px; padding:0 8px;
    selection-background-color:{t.accent}; selection-color:{t.accent_text}; }}
QPlainTextEdit, QTextEdit {{ padding:4px 6px; }}
QSpinBox, QDoubleSpinBox {{ padding:0; }}
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit {{ border:none; background:transparent; min-height:0; padding:0; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width:0; height:0; border:none; background:transparent; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image:none; width:0; height:0; }}
{every(':disabled')} {{ color:{t.muted}; background:{t.surface_alt}; }}
QSpinBox[derived="true"], QDoubleSpinBox[derived="true"] {{ color:{t.muted}; background:{t.surface_alt};
                                                          border:1px dashed {t.border}; }}
{every(':hover')} {{ border-color:{t.muted}; }}
{every(':focus')} {{ border:1px solid {t.accent}; }}
QLabel#unit {{ color:{t.muted}; background:transparent; padding:0; }}
QComboBox::drop-down {{ border:none; width:24px; background:transparent; }}
QComboBox::down-arrow {{ image:url(tfres:down_{t.name}.svg); width:14px; height:14px; }}
QComboBox QAbstractItemView {{ background:{t.surface}; border:1px solid {t.border}; outline:0;
                               selection-background-color:{t.accent}; selection-color:{t.accent_text}; }}
QMenu {{ background:{t.surface}; border:1px solid {t.border}; padding:5px; }}
QMenu::item {{ padding:6px 22px 6px 12px; border-radius:5px; }}
QMenu::item:selected {{ background:{t.tint}; color:{t.text}; }}
QMenu::item:disabled {{ color:{t.muted}; }}
QMenu::separator {{ height:1px; background:{t.line}; margin:5px 4px; }}
QPushButton {{ background:{t.surface}; border:1px solid {t.border}; border-radius:6px; padding:4px 12px;
               min-height:20px; }}
QPushButton:hover {{ border-color:{t.muted}; background:{hover}; }}
QPushButton:disabled {{ color:{t.muted}; }}
QPushButton:checked {{ background:{t.tint}; border-color:{t.accent}; }}
QPushButton::menu-indicator {{ image:url(tfres:down_{t.name}.svg); width:13px; height:13px;
                               subcontrol-origin:padding; subcontrol-position:right center; right:7px; }}
QPushButton#menuButton {{ padding-right:26px; }}
QPushButton#small {{ font-size:12px; padding:2px 10px; min-height:20px; }}
QPushButton#primary, QPushButton#next {{ background:{t.accent}; color:{t.accent_text}; border:1px solid {t.accent};
                                         font-weight:600; padding:6px 14px; }}
QPushButton#primary:hover, QPushButton#next:hover {{ background:{t.accent_hover}; border-color:{t.accent_hover}; }}
QPushButton#primary:disabled {{ background:{t.border}; border-color:{t.border}; color:{t.muted}; }}
QPushButton#back {{ padding:6px 14px; }}
QPushButton#secondary {{ background:{t.surface}; color:{t.text}; border:1px solid {t.border}; padding:6px 14px; }}
QPushButton#secondary:hover {{ background:{hover}; border-color:{t.muted}; }}
QToolButton#tile {{ background:{t.surface}; border:1px solid {t.border}; border-radius:8px; padding:12px 4px 9px 4px; }}
QToolButton#tile:hover {{ border-color:{t.muted}; }}
QToolButton#tile:checked {{ background:{t.tint}; border:2px solid {t.accent}; padding:11px 3px 8px 3px; font-weight:600; }}
QToolButton#tile:disabled {{ color:{t.muted}; background:{t.surface_alt}; }}
QWidget#segments {{ background:{t.surface_alt if t.dark else '#EDF0F4'}; border-radius:7px; }}
QPushButton#segment {{ background:transparent; border:1px solid transparent; border-radius:6px; color:{t.muted}; padding:3px 10px; min-height:22px; }}
QPushButton#segment:hover {{ color:{t.text}; }}
QPushButton#segment:checked {{ background:{t.section if t.dark else t.surface}; border-color:{t.border}; color:{t.text}; font-weight:600; }}
QWidget#staleBox {{ background:{t.surface}; border:1px solid {t.border}; border-radius:10px; }}
QLabel#staleTitle {{ font-weight:600; font-size:14px; }}
QPushButton#runBig {{ background:{t.accent}; color:{t.accent_text}; border:none; font-weight:600; font-size:15px;
                      padding:0 14px; min-height:44px; border-radius:8px; }}
QPushButton#runBig:hover {{ background:{t.accent_hover}; }}
QPushButton#runBig:disabled {{ background:{t.border}; color:{t.muted}; }}
QTableWidget, QTableView, QListWidget, QTreeView {{ background:{t.surface}; alternate-background-color:{t.surface_alt};
    gridline-color:{t.line}; border:1px solid {t.line}; border-radius:6px;
    selection-background-color:{t.accent}; selection-color:{t.accent_text}; }}
QHeaderView::section {{ background:{t.surface}; color:{t.muted}; border:none; border-bottom:1px solid {t.line};
                        padding:5px; font-weight:600; }}
QTableWidget#matrix {{ border:none; border-radius:0; background:{t.surface}; font-size:12px; }}
QTableWidget#matrix QHeaderView::section {{ border:none; color:{t.text}; padding:0; font-size:12px; }}
QTableWidget#matrix QTableCornerButton::section {{ background:{t.surface}; border:none; }}
QToolTip {{ background:{t.surface}; color:{t.text}; border:1px solid {t.border}; border-radius:6px; padding:5px; }}
QCheckBox {{ spacing:8px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width:14px; height:14px; border:1px solid {t.muted};
    border-radius:3px; background:{t.surface}; }}
QRadioButton::indicator {{ border-radius:8px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background:{t.accent}; border:1px solid {t.accent}; }}
QCheckBox::indicator:checked {{ image:url(tfres:check.svg); }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color:{t.accent}; }}
QCheckBox::indicator:disabled {{ border-color:{t.border}; }}
QCheckBox::indicator:checked:disabled {{ background:{t.muted}; border-color:{t.muted}; }}
QSlider::groove:horizontal {{ height:4px; background:{t.line}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ height:4px; background:{t.accent}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:{t.accent}; width:14px; margin:-5px 0; border-radius:7px; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background:{t.border}; }}
QScrollBar:vertical {{ background:transparent; width:10px; }}
QScrollBar::handle:vertical {{ background:{t.border}; border-radius:4px; min-height:24px; margin:1px 1px; }}
QScrollBar:horizontal {{ background:transparent; height:10px; }}
QScrollBar::handle:horizontal {{ background:{t.border}; border-radius:4px; min-width:24px; margin:1px 1px; }}
QScrollBar::handle:hover {{ background:{t.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QToolButton {{ border:1px solid transparent; border-radius:6px; background:transparent; padding:3px; }}
QToolButton:hover {{ background:{hover}; }}
QToolButton:checked {{ background:{t.tint}; }}
QToolButton#disclosure {{ color:{t.muted}; border:none; padding:4px 2px; }}
QToolButton#disclosure:hover {{ color:{t.text}; background:transparent; }}
QToolButton#disclosure:checked {{ background:transparent; }}
QPushButton#viewButton {{ padding:5px 30px 5px 12px; }}
QPushButton[drop="true"] {{ padding-right:30px; }}
QScrollArea#viewMenu {{ background:{t.surface}; border:1px solid {t.border}; border-radius:8px; }}
QScrollArea#viewMenu > QWidget > QWidget#viewMenuPage {{ background:transparent; }}
QToolButton#menuRow {{ border:none; background:transparent; padding:5px 0; min-height:18px; min-width:120px; }}
QToolButton#menuRow::menu-indicator {{ image:none; width:0; }}
QTabWidget#mainView {{ background:{t.surface}; }}
QTabWidget#mainView::tab-bar {{ left:9px; }}
QTabWidget#resultViews::pane, QFrame#plotCard QStackedWidget, QFrame#plotCard QTabWidget::pane, QFrame#plotCard QSplitter,
QFrame#plotCard QScrollArea, QFrame#plotCard QScrollArea > QWidget > QWidget {{ background:{t.surface}; }}
QLabel#runStatus {{ background:transparent; padding:2px 0; }}
QTabWidget#resultViews QTabBar#resultTabs {{ font-size:12px; }}
QListWidget#graphList {{ border:none; border-right:1px solid {t.line}; border-radius:0; padding:10px 8px; outline:none; background:transparent; }}
QTableWidget#resultTable {{ border:none; border-radius:0; outline:none; background:transparent; }}
QTableWidget#resultTable QHeaderView::section {{ font-weight:400; border:none; padding:5px 5px 5px 0; font-size:12px; }}
QTableWidget#resultTable QHeaderView::section:last {{ padding-left:5px; }}
QLabel#tableNotes {{ background:{t.surface_alt}; padding:8px 10px; border-radius:6px; }}
QFrame#plotCard QScrollArea#notesBox > QWidget > QLabel#tableNotes, QFrame#plotCard QScrollArea#notesBox {{ background:{t.surface_alt};
    border-radius:6px; }}
QPushButton#run {{ background:{t.accent}; color:{t.accent_text}; border:1px solid {t.accent}; font-weight:600; padding:5px 12px; }}
QPushButton#run:hover {{ background:{t.accent_hover}; border-color:{t.accent_hover}; }}
QPushButton#run:disabled {{ background:{t.border}; border-color:{t.border}; color:{t.muted}; }}
QPushButton#top {{ padding:5px 12px; }}
QPushButton#top:disabled {{ background:transparent; border-color:{t.line if t.dark else t.border}; }}
QPushButton#playRound {{ background:{t.accent}; border:none; border-radius:16px; padding:0; min-height:32px; }}
QPushButton#playRound:hover {{ background:{t.accent_hover}; }}
QWidget#innerTabs QTabBar::tab {{ padding:11px 12px 10px 12px; }}
QWidget#innerTabs QTabWidget::tab-bar {{ left:5px; }}
QWidget#innerTabs QStackedWidget {{ background:{t.surface}; }}
QToolBar#plotTools {{ background:transparent; border:none; spacing:4px; padding:0; }}
QToolBar#plotTools QToolButton {{ padding:6px; }}
QLabel#plotTitle {{ font-weight:600; }}
QLabel#coordinates {{ color:{t.muted}; font-size:11px; background:{t.surface}; padding:0 3px; }}
QFrame#plotPart {{ background:transparent; border:none; }}
QWidget#innerTabs QTabWidget::pane {{ background:{t.surface}; }}
QToolButton#flat {{ padding:4px 2px 4px 1px; }}
QToolButton#version {{ color:{t.muted}; font-size:11px; padding:2px 3px; }}
QToolButton#version:hover {{ color:{t.text}; }}
QLineEdit#hex {{ border-color:transparent; background:transparent; color:{t.muted}; font-size:12px; padding:0 2px;
                  min-height:22px; max-height:22px; }}
QLineEdit#hex:hover {{ border-color:{t.border}; }}
QLineEdit#hex:focus {{ border-color:{t.accent}; color:{t.text}; }}
QLabel#hint, QLabel#pageSub {{ color:{t.muted}; }}
QLabel#small {{ color:{t.muted}; font-size:12px; }}
QLabel#infoBox {{ background:transparent; border:none; padding:0; }}
QLabel#sectionHead, QLabel#groupHead {{ color:{t.text}; font-weight:600; font-size:14px; }}
QLabel#groupHead {{ color:{t.muted}; font-size:13px; margin-top:6px; }}
QLabel#brand {{ font-size:17px; font-weight:600; color:{t.text}; }}
QLabel#accentValue {{ font-size:14px; font-weight:600; color:{t.ink}; }}
QToolButton#help {{ border:none; background:transparent; padding:0; }}
QToolButton#help:hover {{ background:{t.tint}; border-radius:6px; }}
QFrame#helpPopup {{ background:{t.surface}; border:1px solid {t.border}; border-radius:6px; }}
QFrame#helpPopup QLabel {{ color:{t.text}; background:transparent; }}
QLabel#analysesTitle {{ font-size:19px; font-weight:600; color:{t.text}; }}
QLabel#cardSub, QLabel#cardAbout {{ color:{t.muted}; font-size:12px; }}
QLabel#cardAbout {{ padding:0 0 2px 0; }}
QFrame#analysisCard {{ border:none; border-bottom:1px solid {t.line}; background:transparent; }}
QFrame#runLog {{ border:none; background:transparent; }}
QLabel#analysisName {{ font-weight:600; }}
QLabel#analysisName[off="true"] {{ color:{t.muted}; }}
QPushButton#linkBtn {{ border:none; background:transparent; color:{t.ink}; padding:1px 4px; min-height:0; }}
QPushButton#linkBtn:hover {{ text-decoration:underline; }}
QToolButton#chevron {{ border:none; background:transparent; color:{t.muted}; padding:0; }}
QPushButton#cardRun {{ background:{t.surface}; color:{t.text}; border:1px solid {t.border}; padding:0; min-height:28px;
                       font-weight:600; }}
QPushButton#cardRun:hover {{ border-color:{t.accent}; color:{t.ink}; }}
QPushButton#cardRun:disabled, QPushButton#cardRun[off="true"] {{ color:{t.muted}; border-color:{t.line}; font-weight:400; }}
QPushButton#cardRun[off="true"]:hover:!disabled {{ border-color:{t.accent}; color:{t.ink}; }}
QPushButton#cardResults {{ background:{t.tint}; color:{t.ink}; font-weight:600; border:1px solid {t.tint}; padding:0; min-height:28px; }}
QPushButton#cardResults:hover {{ border-color:{t.accent}; }}
QPushButton#cardResults:disabled {{ color:{t.muted}; }}
QToolButton#pillBtn {{ background:{t.surface}; border:1px solid {t.border}; border-radius:6px; padding:4px 10px;
                          color:{t.text}; }}
QToolButton#pillBtn:hover {{ border-color:{t.muted}; }}
QToolButton#pillBtn:checked {{ background:{t.tint}; border-color:{t.accent}; }}
QLabel[kind="valid"] {{ color:{s["ok"][1]}; background:transparent; padding:0; font-weight:600; }}
{status_rules}
"""


def app_font(app) -> None:
    """The type size of the program: 13 px at 100 % scaling (Segoe UI on Windows)."""
    font = app.font()
    font.setPointSizeF(9.75)
    app.setFont(font)


def palette(t: Theme):
    from PySide6.QtGui import QColor, QPalette

    p = QPalette()
    roles = {
        QPalette.ColorRole.Window: t.window, QPalette.ColorRole.WindowText: t.text,
        QPalette.ColorRole.Base: t.surface, QPalette.ColorRole.AlternateBase: t.surface_alt,
        QPalette.ColorRole.Text: t.text, QPalette.ColorRole.Button: t.surface,
        QPalette.ColorRole.ButtonText: t.text, QPalette.ColorRole.ToolTipBase: t.surface,
        QPalette.ColorRole.ToolTipText: t.text, QPalette.ColorRole.Highlight: t.accent,
        QPalette.ColorRole.HighlightedText: t.accent_text, QPalette.ColorRole.PlaceholderText: t.muted,
        QPalette.ColorRole.Link: t.accent, QPalette.ColorRole.BrightText: t.highlight,
    }
    for role, color in roles.items():
        p.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.muted))
    return p


def _plot_font() -> dict:
    """The typeface of the program in the plots too, where it is installed (else Matplotlib's own)."""
    from matplotlib import font_manager

    out = {"font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9}
    if "Segoe UI" in font_manager.get_font_names():
        out |= {"font.family": ["Segoe UI", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Segoe UI",
                "mathtext.it": "Segoe UI:italic", "mathtext.bf": "Segoe UI:bold"}
    return out


def matplotlib_rc(t: Theme) -> dict:
    from cycler import cycler

    return {
        **_plot_font(),
        "figure.facecolor": t.plot_bg, "axes.facecolor": t.plot_axes, "savefig.facecolor": t.plot_bg,
        "axes.edgecolor": t.border, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
        "axes.titleweight": "semibold", "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 6, "axes.axisbelow": True, "grid.linewidth": 0.8, "axes.labelcolor": t.plot_fg, "text.color": t.plot_fg,
        "xtick.color": t.muted, "ytick.color": t.muted, "grid.color": t.plot_grid,
        "legend.facecolor": t.surface, "legend.edgecolor": t.border, "legend.frameon": False, "legend.labelcolor": t.plot_fg,
        "axes.prop_cycle": cycler(color=["#8FBDF0", BRAND_ORANGE, "#4CC38A", "#F0716A", "#B79AE8", "#5DB4C9", "#E0B020",
                                         "#93A1B5"] if t.dark else
                                  [BRAND_BLUE_DARK, "#C96A00", "#2E8F55", "#D9483B", "#7C5FC9", "#0E8AB8", "#A07800",
                                   "#56637A"]),
    }


class _Repolisher:
    """The hidden widgets of a theme switch, polished with the new sheet afterwards: a few at a time while the
    application is idle (≈ 8 ms per step, so nothing stutters), or all at once by :func:`flush_pending` before a page is
    shown. Qt re-polishes every polished widget at a sheet switch (≈ 0.1 ms each, ≈ 8 000 widgets: ≈ 1 s); only the
    shown ones (a few hundred) need it at once."""

    BUDGET_S = 0.008

    def __init__(self):
        self.pending: list = []
        self.ids: set = set()
        self.timer = self.guard = None

    def defer_hidden(self, app) -> None:
        """Take the hidden polished widgets out of the next sheet switch (Qt re-polishes only polished widgets)."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication

        polished = Qt.WidgetAttribute.WA_WState_Polished
        hidden = [w for w in QApplication.allWidgets() if w.testAttribute(polished) and not w.isVisible()]
        for w in hidden:
            w.setAttribute(polished, False)
        self.pending.extend(hidden)
        self.ids = {id(w) for w in self.pending}

    def swap(self, app, sheet: str) -> None:
        """``app.setStyleSheet`` without the style-change events of the deferred widgets: Qt sends one to every
        widget at each step (≈ 8 000 × 2, ≈ 0.4 s); a deferred widget gets its own when it is polished."""
        from PySide6.QtCore import QEvent, QObject

        style_change, ids = QEvent.Type.StyleChange, self.ids

        class _Mute(QObject):
            def eventFilter(self, obj, event):
                return event.type() == style_change and id(obj) in ids

        mute = _Mute()
        app.installEventFilter(mute)
        try:
            app.setStyleSheet("")
            app.setStyleSheet(sheet)
        finally:
            app.removeEventFilter(mute)

    def start(self) -> None:
        from PySide6.QtCore import QEvent, QObject, QTimer
        from PySide6.QtWidgets import QApplication

        if self.timer is None:
            self.timer = QTimer()
            self.timer.setInterval(0)
            self.timer.timeout.connect(self._step)
            rep = self

            class _ShowGuard(QObject):  # a pending widget about to be shown: everything left is polished first
                def eventFilter(self, obj, event):
                    if event.type() == QEvent.Type.Show and id(obj) in rep.ids:
                        rep.flush()
                    return False

            self.guard = _ShowGuard()
        if self.pending:
            QApplication.instance().installEventFilter(self.guard)
            self.timer.start()

    def _polish(self, w) -> None:
        import shiboken6
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QApplication

        polished = Qt.WidgetAttribute.WA_WState_Polished
        if not shiboken6.isValid(w) or w.testAttribute(polished):
            return
        w.setAttribute(polished, True)
        w.style().polish(w)  # (what Qt does at the switch: polish with the new sheet, then the style-change event)
        QApplication.sendEvent(w, QEvent(QEvent.Type.StyleChange))

    def _step(self) -> None:
        import time

        end = time.perf_counter() + self.BUDGET_S
        while self.pending and time.perf_counter() < end:
            self._polish(self.pending.pop())
        if not self.pending:
            self._done()

    def flush(self) -> None:
        while self.pending:
            self._polish(self.pending.pop())
        self._done()

    def _done(self) -> None:
        from PySide6.QtWidgets import QApplication

        self.ids = set()
        if self.timer is not None:
            self.timer.stop()
            QApplication.instance().removeEventFilter(self.guard)


_repolisher = _Repolisher()


def flush_pending() -> None:
    """Polish the widgets a theme switch left for later now (before a page that may hold them is shown)."""
    if _repolisher.pending:
        _repolisher.flush()


def set_style_sheet(app, sheet: str, lazy: bool = False) -> None:
    """Replace the application style sheet by ``sheet``. A sheet replaced in place makes Qt re-polish every styled
    widget once per ancestor (≈ 7 s for the ≈ 10 000 widgets of the main window); removing it first and then
    setting the new one polishes each widget once (≈ 1 s) – with the same result. ``lazy`` (the light / dark switch):
    the shown widgets at once, the hidden ones afterwards (:class:`_Repolisher`)."""
    if app.styleSheet() == sheet:
        return
    if lazy and app.styleSheet() and sheet:
        _repolisher.defer_hidden(app)
        _repolisher.swap(app, sheet)
        _repolisher.start()
        return
    if app.styleSheet() and sheet:
        app.setStyleSheet("")
    app.setStyleSheet(sheet)


class deferred_style_sheet:
    """``with deferred_style_sheet(app):`` builds widgets without the application style sheet, which is set once
    afterwards: polishing every new widget under the sheet (and re-polishing it at each property or local sheet
    change on the way) makes building the main window take ≈ 6 s instead of ≈ 1.5 s. The widgets look the same
    once the sheet is back; nothing is painted in between."""

    def __init__(self, app):
        self.app, self.sheet = app, ""

    def __enter__(self):
        self.sheet = self.app.styleSheet()
        set_style_sheet(self.app, "")
        return self

    def __exit__(self, *_exc) -> None:
        # (the theme may have been switched meanwhile: its sheet, not the one put aside)
        set_style_sheet(self.app, stylesheet(_current) if self.sheet else "")


def apply(app, choice: str, lazy: bool = False) -> Theme:
    """Apply a theme to the whole application (Fusion style, palette, style sheet, Matplotlib). ``lazy``: the hidden
    widgets get the new sheet after the shown ones (:func:`set_style_sheet`)."""
    global _current
    import os

    import matplotlib
    from PySide6.QtCore import QDir

    t = resolve(choice)
    _current = t
    QDir.addSearchPath("tfres", os.path.join(os.path.dirname(__file__), "resources"))  # (the spin box arrows)
    if not app.property("tf_fusion"):  # once: setting it again re-polishes every widget (≈ 1 s)
        app.setStyle("Fusion")
        app.setProperty("tf_fusion", True)
    if not app.property("tf_font"):
        app_font(app)
        app.setProperty("tf_font", True)
    app.setPalette(palette(t))
    set_style_sheet(app, stylesheet(t), lazy=lazy)
    matplotlib.rcParams.update(matplotlib_rc(t))
    return t


def set_kind(label, kind: str) -> None:
    """Status colours via the ``kind`` property (re-polished so the style sheet picks it up)."""
    from PySide6.QtCore import QCoreApplication, QEvent

    label.setProperty("kind", kind)
    label.style().unpolish(label)
    label.style().polish(label)
    QCoreApplication.sendEvent(label, QEvent(QEvent.Type.StyleChange))  # (else it keeps the padding of the last kind)
