"""Dialog of the results export (Export CSV… / Export Excel…): which analyses go into the export – one checkbox per
analysis with tables – and, for the drive-cycle losses, which quantities over the time of the load profile (every
quantity its graphs plot) go into the table load_profile."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .analysis_style import STYLE, badge_icon

# the quantities of the profile itself; the others come from the efficiency map along it
PROFILE_KEYS = ("vehicle_speed", "acceleration", "f_inertia", "f_rolling", "f_aerodynamic", "f_gradient", "f_wheel",
                "p_wheel", "t_wheel", "speed", "torque", "torque_demand", "p_shaft", "p_brake")


def _buttons(keys_of, set_state) -> QHBoxLayout:
    row = QHBoxLayout()
    for text, state in (("All", True), ("None", False)):
        b = QPushButton(text)
        b.setAutoDefault(False)
        b.clicked.connect(lambda _=False, s=state: set_state(keys_of(), s))
        row.addWidget(b)
    row.addStretch(1)
    return row


class ResultsExportDialog(QDialog):
    """``groups``: (key, title, table names) of the analyses with tables (``femm.report.export_groups``);
    ``quantities``: key -> (label, unit) of the load profile (``loadprofile.export_quantities``; None: no load
    profile); ``chosen`` / ``chosen_quantities``: the keys ticked first (None: all)."""

    def __init__(self, title: str, groups, quantities=None, chosen=None, chosen_quantities=None, parent=None,
                 extra_title: str = "", extra_keys=()):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._groups = [k for k, _, _ in groups]
        self._quantities = list(quantities or {})
        self.checks: dict[str, QCheckBox] = {}
        self.q_checks: dict[str, QCheckBox] = {}
        chosen = set(self._groups if chosen is None else chosen)
        v = QVBoxLayout(self)
        head = QLabel("Choose what to export. The file export_info.txt (the sheet “info” of the workbook) always "
                      "says what every table holds.")
        head.setWordWrap(True)
        v.addWidget(head)

        box = QGroupBox("Analyses")
        bl = QVBoxLayout(box)
        bl.addLayout(_buttons(lambda: self._groups, self._set))
        for key, gtitle, names in groups:
            n = len(names)
            cb = QCheckBox(f"{gtitle}  ({n} table{'s' if n != 1 else ''})")
            badge = {"summary": "model"}.get(key, key)
            if badge in STYLE:
                cb.setIcon(badge_icon(badge, 16))
            cb.setToolTip("Tables: " + ", ".join(names))
            cb.setChecked(key in chosen)
            cb.toggled.connect(self._update)
            bl.addWidget(cb)
            self.checks[key] = cb
        v.addWidget(box)

        self.q_box = None
        if self._quantities and "load_profile" in self.checks:
            chosen_q = set(self._quantities if chosen_quantities is None else chosen_quantities)
            self.q_box = QGroupBox("Drive-cycle losses: quantities over time in the table load_profile (time always "
                                   "first)")
            ql = QVBoxLayout(self.q_box)
            ql.addLayout(_buttons(lambda: self._quantities, self._set_q))
            body = QWidget()
            bv = QVBoxLayout(body)
            bv.setContentsMargins(0, 0, 0, 0)
            extra_keys = set(extra_keys)
            for sub, keys in (("Load profile", [k for k in self._quantities if k in PROFILE_KEYS]),
                              ("Along the efficiency map", [k for k in self._quantities
                                                            if k not in PROFILE_KEYS and k not in extra_keys]),
                              (extra_title or "More along the profile",
                               [k for k in self._quantities if k in extra_keys])):
                if not keys:
                    continue
                lab = QLabel(f"<b>{sub}</b>")
                bv.addWidget(lab)
                grid = QGridLayout()
                cols = 2 if len(keys) > 8 else 1
                rows = -(-len(keys) // cols)
                for i, key in enumerate(keys):
                    label, unit = quantities[key]
                    cb = QCheckBox(f"{label} [{unit}]" if unit not in ("", "-") else label)
                    cb.setToolTip(key)
                    cb.setChecked(key in chosen_q)
                    cb.toggled.connect(self._update)
                    grid.addWidget(cb, i % rows, i // rows)
                    self.q_checks[key] = cb
                bv.addLayout(grid)
            bv.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(body)
            bar = scroll.verticalScrollBar().sizeHint().width()
            scroll.setMinimumWidth(min(1000, body.sizeHint().width() + bar + 2 * scroll.frameWidth() + 4))
            scroll.setMinimumHeight(min(420, body.sizeHint().height() + 10))
            ql.addWidget(scroll, 1)
            v.addWidget(self.q_box, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("small")
        v.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export…")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)
        self._update()

    def _set(self, keys, state: bool) -> None:
        for k in keys:
            if k in self.checks:
                self.checks[k].setChecked(state)

    def _set_q(self, keys, state: bool) -> None:
        for k in keys:
            if k in self.q_checks:
                self.q_checks[k].setChecked(state)

    def selected(self) -> list[str]:
        """The ticked analyses (in the order given)."""
        return [k for k in self._groups if self.checks[k].isChecked()]

    def selected_quantities(self) -> list[str] | None:
        """The ticked quantities of the load profile (in the order given); None without a load profile."""
        if not self.q_checks:
            return None
        return [k for k in self._quantities if self.q_checks[k].isChecked()]

    def _update(self) -> None:
        groups = self.selected()
        if self.q_box is not None:
            self.q_box.setEnabled("load_profile" in groups)
        qs = self.selected_quantities()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(groups))
        text = f"{len(groups)} of {len(self._groups)} analyses."
        if qs is not None and "load_profile" in groups:
            text += f" Load profile: {len(qs)} of {len(self._quantities)} quantities + time."
        self.status.setText(text)
