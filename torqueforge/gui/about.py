"""About TorqueForge: program version, edition, the license texts shipped with the program and the contact.

The texts are read where they are: in the installed program (``licenses\\`` and ``THIRD_PARTY_NOTICES.txt`` next to
TorqueForge3D.exe, as ``packaging/installer.iss`` installs them) or, in a source run, in the source tree (``LICENSE…``,
``packaging/…``) and the environment's package metadata. They are shown read-only, never changed.
"""

from __future__ import annotations

import os
import platform
import re
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)

from .. import __version__, edition
from .widgets import Combo

RESOURCES = os.path.join(os.path.dirname(__file__), "resources")
OWN_SOLVER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "femm", "own")
SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# build tools the installer leaves out of licenses\python-packages (packaging/build.ps1): not part of the program
_BUILD_ONLY = re.compile(r"^(nuitka|ordered[_-]set|zstandard|setuptools|pip)$", re.IGNORECASE)
_LICENSE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.IGNORECASE)


def program_dir() -> str:
    """Folder of the installed program (TorqueForge3D.exe); the source tree in a source run."""
    return os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else SOURCE_ROOT


def _first(*paths: str) -> str | None:
    return next((p for p in paths if os.path.isfile(p)), None)


def license_documents() -> list[tuple[str, str]]:
    """The license texts of this installation as ``(title, file)``: TorqueForge's license and
    disclaimer, the third-party notices, then the licenses of the Python runtime and packages that are part of the
    program."""
    app, src = program_dir(), SOURCE_ROOT
    lic = os.path.join(app, "licenses")
    docs = [(title, path) for title, path in (
        ("TorqueForge – PolyForm Strict License 1.0.0",
         _first(os.path.join(lic, "TorqueForge-LICENSE.txt"), os.path.join(src, "LICENSE"))),
        ("TorqueForge – Disclaimer",
         _first(os.path.join(lic, "TorqueForge-DISCLAIMER.txt"), os.path.join(RESOURCES, "DISCLAIMER.txt"))),
        ("TorqueForge – Disclaimer (German)",
         _first(os.path.join(lic, "TorqueForge-DISCLAIMER_DE.txt"), os.path.join(RESOURCES, "DISCLAIMER_DE.txt"))),
        ("Third-party software (FEMM, Python runtime and libraries, drive cycles)",
         _first(os.path.join(app, "THIRD_PARTY_NOTICES.txt"),
                os.path.join(src, "packaging", "THIRD_PARTY_NOTICES.txt"))),
        ("pyfemm-qt (FEMM's Python interface)",
         _first(os.path.join(lic, "python-packages", "pyfemm_qt", "LICENSE.txt"),
                os.path.join(src, "packaging", "licenses", "pyfemm-qt-LICENSE.txt"))),
        ("tangle (mesh generator of the built-in field solver)",
         _first(os.path.join(OWN_SOLVER, "LICENSE-tangle.txt"))),
    ) if path]
    texts = os.path.join(lic, "texts") if os.path.isdir(os.path.join(lic, "texts")) else os.path.join(src, "packaging", "licenses")
    if os.path.isdir(texts):  # the license texts the notices refer to
        docs += [(f"License text: {name}", os.path.join(texts, name)) for name in sorted(os.listdir(texts))
                 if name != "pyfemm-qt-LICENSE.txt"]
    packages = os.path.join(lic, "python-packages")
    if os.path.isdir(packages):  # installed: the files the build collected
        for root, _dirs, files in sorted(os.walk(packages)):
            rel = os.path.relpath(root, packages)
            if rel.split(os.sep)[0] == "pyfemm_qt":
                continue
            for name in sorted(files):
                where = name if rel == "." else f"{rel.replace(os.sep, ' › ')} › {name}"
                docs.append((f"Python package: {where}", os.path.join(root, name)))
    else:  # source run: the license files of the environment's packages (the same choice as the build)
        docs += _environment_licenses()
    return docs


def _environment_licenses() -> list[tuple[str, str]]:
    from importlib import metadata

    out = {}
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").strip()
        if not name or _BUILD_ONLY.match(name):
            continue
        for f in dist.files or ():
            parts = f.parts
            if not parts or ".dist-info" not in parts[0]:
                continue
            if _LICENSE_FILE.match(f.name) or "licenses" in parts[1:-1]:
                path = str(f.locate())
                if os.path.isfile(path):
                    out.setdefault(f"Python package: {name} › {f.name}", path)
    return sorted(out.items(), key=lambda kv: kv[0].lower())


def read_text(path: str) -> str:
    """A license file as text (UTF-8, with or without BOM; other encodings: Latin-1, nothing is lost)."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def edition_text() -> str:
    if edition.is_demo():
        return f"Demo edition – valid up to and including {edition.backstop_text()}"
    return "Full version"


class AboutDialog(QDialog):
    """Version, edition, contact and the license texts (read-only)."""

    def __init__(self, contact: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About TorqueForge")
        from PySide6 import __version__ as pyside_version
        from PySide6.QtCore import qVersion

        from ..femm.locate import find_femm_dir

        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(QIcon(os.path.join(RESOURCES, "torqueforge.svg")).pixmap(48, 48))
        head.addWidget(logo, 0, Qt.AlignmentFlag.AlignTop)
        femm = find_femm_dir()
        mail, _, web = contact.partition(" / ")
        links = f"<a href='mailto:{mail}'>{mail}</a>" + (f" · <a href='{web}'>{web}</a>" if web else "")
        info = QLabel(
            f"<b style='font-size:15px'>TorqueForge {__version__}</b><br>{edition_text()}<br>"
            f"Contact: {links}<br>"
            f"<span>Python {platform.python_version()} · Qt {qVersion()} · PySide6 {pyside_version}</span><br>"
            + (f"FEMM 5: {femm} (a separate program with its own license)" if femm else
               "FEMM 5: not found (a separate program with its own installer and license)"))
        info.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        info.setOpenExternalLinks(True)
        info.setWordWrap(True)
        head.addWidget(info, 1)

        self.docs = license_documents()
        self.choice = Combo()
        for title, _path in self.docs:
            self.choice.addItem(title)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.where = QLabel()
        self.where.setObjectName("small")
        self.where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.where.setWordWrap(True)
        self.choice.currentIndexChanged.connect(self._show)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.addLayout(head)
        v.addWidget(QLabel("<b>License texts</b> (shipped with the program):"))
        v.addWidget(self.choice)
        v.addWidget(self.text, 1)
        v.addWidget(self.where)
        v.addWidget(buttons)
        if self.docs:
            self._show(0)
        else:
            self.text.setPlainText("The license texts were not found next to the program.")
        fm = self.text.fontMetrics()
        width, height = fm.horizontalAdvance("M") * 108 + 60, fm.lineSpacing() * 34 + 220
        screen = (parent.screen() if parent is not None else None) or QApplication.primaryScreen()
        if screen is not None:  # (a small screen or a large scaling: the text scrolls, the button stays visible)
            avail = screen.availableGeometry()
            width, height = min(width, avail.width() - 16), min(height, avail.height() - 48)
        self.resize(width, height)

    def _show(self, index: int) -> None:
        if not 0 <= index < len(self.docs):
            return
        path = self.docs[index][1]
        try:
            self.text.setPlainText(read_text(path))
        except OSError as e:
            self.text.setPlainText(f"The file could not be read: {e}")
        self.where.setText(path)


def show_about(parent, contact: str) -> None:
    AboutDialog(contact, parent).exec()
