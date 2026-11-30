"""app/targets_panel.py -- the Targets mode's editor, shown in the dock's
Coloring tab while the focused pane is in Targets mode.

Edits Session.targets (app.targets.TargetsConfig) in place and reports each
change through `on_change(compute: bool)`: True when the label image changes
(seed, a target's value or match rule, tolerance -- a re-render, or a cache
hit), False for a colour, label or shading change (a recolour, never a
render). An invalid seed or target keeps what was typed, shows the error, and
applies nothing until it is fixed.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QColorDialog, QComboBox, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QPushButton,
                               QSpinBox, QTableWidget, QVBoxLayout, QWidget)

from app import theme
from app.targets import (BLACK, MATCH_CHOICES, MATCH_LABELS, MATCH_TOOLTIPS, ROW_PALETTE, SHADING_CHOICES,
                         SHADING_LABELS, TargetRow, TargetsConfig, attractors_preset,
                         expression_error, family_preset, is_infinity, legacy_preset)

EDIT_DEBOUNCE_MS = 350
SEED_KIND_LABELS = {"expression": "expression in a", "critical_point": "free critical point",
                    "critical_value": "critical value"}
COL_VALUE, COL_COLOR, COL_LABEL, COL_MATCH = range(4)


class ColorSwatch(QPushButton):
    """A button showing a colour; clicking picks a new one."""

    def __init__(self, color: str, on_pick: Callable[[str], None], parent: QWidget | None = None):
        super().__init__(parent)
        self._on_pick = on_pick
        self.setFixedSize(34, 22)
        self.set_color(color)
        self.clicked.connect(self._pick)

    def set_color(self, color: str) -> None:
        self._color = color
        self.setStyleSheet(f"QPushButton {{ background: {color}; border: 1px solid "
                           f"{theme.color('border_strong').name()}; border-radius: 4px; }}")
        self.setToolTip(color)
        self.setAccessibleName(f"Colour {color}")

    def color(self) -> str:
        return self._color

    def _pick(self) -> None:
        c = QColorDialog.getColor(QColor(self._color), self, "Target colour")
        if c.isValid():
            self.set_color(c.name())
            self._on_pick(c.name())


class TargetsPanel(QWidget):
    def __init__(self, session, on_change: Callable[[bool], None],
                 family_name: Callable[[], str] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.session = session
        self._on_change = on_change
        self._family_name = family_name or (lambda: session.map.name)
        self._loading = False
        self._plane = "parameter"
        # Typed seed/target text waits for a pause, then applies if valid.
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(EDIT_DEBOUNCE_MS)
        self._edit_timer.timeout.connect(self.apply_pending)
        self._build_ui()
        self.refresh_from_session()

    # ---- construction --------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(20)

        # Left: seed and the catch-all colours.
        left = QWidget(self)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(6)
        heading = QLabel("TARGETS", left)
        heading.setProperty("role", "section")
        lv.addWidget(heading)
        form = QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(4)

        self.seed_row = QWidget(left)
        sh = QHBoxLayout(self.seed_row)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(6)
        self.seed_kind = QComboBox(self.seed_row)
        for k, text in SEED_KIND_LABELS.items():
            self.seed_kind.addItem(text, k)
        self.seed_kind.setToolTip("What to iterate at each parameter a")
        self.seed_kind.currentIndexChanged.connect(self._on_seed_kind_changed)
        sh.addWidget(self.seed_kind)
        self.seed_edit = QLineEdit(self.seed_row)
        self.seed_edit.setProperty("mono", True)
        self.seed_edit.setPlaceholderText("0")
        self.seed_edit.setToolTip("The seed z₀ as an expression in a (e.g. 0, a, -a/3)")
        self.seed_edit.setAccessibleName("Seed expression")
        self.seed_edit.textEdited.connect(lambda _t: self._edit_timer.start())
        self.seed_edit.editingFinished.connect(self.apply_pending)
        sh.addWidget(self.seed_edit, 1)
        self.seed_index = QSpinBox(self.seed_row)
        self.seed_index.setRange(0, 63)
        self.seed_index.setPrefix("#")
        self.seed_index.setToolTip("critical_index: the same labelling as Per-critical")
        self.seed_index.valueChanged.connect(lambda _v: self._commit(compute=True))
        sh.addWidget(self.seed_index)
        self.seed_label = QLabel("Seed:", left)
        form.addRow(self.seed_label, self.seed_row)
        self.seed_error = QLabel("", left)
        self.seed_error.setProperty("role", "error")
        self.seed_error.setWordWrap(True)
        self.seed_error.hide()
        form.addRow("", self.seed_error)

        self.other_swatch = ColorSwatch(BLACK, lambda c: self._set_color("other_color", c), left)
        self.other_swatch.setToolTip("Settled onto an attracting cycle that matches no target")
        form.addRow("Other attractor:", self.other_swatch)
        self.undecided_swatch = ColorSwatch(BLACK, lambda c: self._set_color("undecided_color", c),
                                            left)
        self.undecided_swatch.setToolTip("Not settled within max_iter (neutral, parabolic, slow)")
        form.addRow("Undecided:", self.undecided_swatch)
        self.shading = QComboBox(left)
        for k in SHADING_CHOICES:
            self.shading.addItem(SHADING_LABELS[k], k)
        self.shading.setToolTip("by speed: each target's colour darkened by the smooth "
                                "iteration count")
        self.shading.currentIndexChanged.connect(self._on_shading_changed)
        form.addRow("Shading:", self.shading)
        self.tolerance = QLineEdit(left)
        self.tolerance.setProperty("mono", True)
        self.tolerance.setToolTip("Chordal match tolerance (∞ is a target like any other)")
        self.tolerance.editingFinished.connect(self._on_tolerance_edited)
        form.addRow("Tolerance:", self.tolerance)
        self.tolerance_error = QLabel("", left)
        self.tolerance_error.setProperty("role", "error")
        self.tolerance_error.hide()
        form.addRow("", self.tolerance_error)
        lv.addLayout(form)
        lv.addStretch(1)
        outer.addWidget(left, 0)

        # Right: the ordered target table.
        right = QWidget(self)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(4)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        caption = QLabel("First matching row wins", right)
        caption.setProperty("role", "caption")
        bar.addWidget(caption)
        bar.addStretch(1)
        self.add_button = QPushButton("Add", right)
        self.add_button.setToolTip("Add a target row")
        self.add_button.clicked.connect(self.add_row)
        self.remove_button = QPushButton("Remove", right)
        self.remove_button.clicked.connect(self.remove_selected)
        self.up_button = QPushButton("↑", right)
        self.up_button.setToolTip("Move the selected row up (earlier rows win conflicts)")
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button = QPushButton("↓", right)
        self.down_button.setToolTip("Move the selected row down")
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        self.presets_button = QPushButton("Presets ▾", right)
        self.presets_menu = QMenu(self.presets_button)
        self.presets_menu.aboutToShow.connect(self._fill_presets_menu)
        self.presets_button.setMenu(self.presets_menu)
        for b in (self.add_button, self.remove_button, self.up_button, self.down_button,
                  self.presets_button):
            bar.addWidget(b)
        rv.addLayout(bar)

        self.table = QTableWidget(0, 4, right)
        self.table.setHorizontalHeaderLabels(["Target", "Colour", "Label", "Match"])
        self.table.verticalHeader().setVisible(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(COL_VALUE, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(COL_COLOR, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(COL_COLOR, 56)
        hh.setSectionResizeMode(COL_LABEL, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(COL_MATCH, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(110)
        rv.addWidget(self.table, 1)
        self.table_error = QLabel("", right)
        self.table_error.setProperty("role", "error")
        self.table_error.setWordWrap(True)
        self.table_error.hide()
        rv.addWidget(self.table_error)
        outer.addWidget(right, 1)

    # ---- model -> widgets ----------------------------------------------------------
    @property
    def config(self) -> TargetsConfig:
        return self.session.targets

    def set_plane(self, plane: str) -> None:
        """The seed is a parameter-plane setting; the dynamical plane's seed
        is the pixel z."""
        self._plane = plane
        self.seed_row.setVisible(plane == "parameter")
        self.seed_label.setVisible(plane == "parameter")
        if plane != "parameter":
            self.seed_error.hide()

    def refresh_from_session(self) -> None:
        cfg = self.config
        self._loading = True
        try:
            self.seed_kind.setCurrentIndex(max(0, self.seed_kind.findData(cfg.seed_kind)))
            self.seed_edit.setText(cfg.seed)
            self.seed_index.setValue(cfg.seed_index)
            self._sync_seed_widgets()
            self.other_swatch.set_color(cfg.other_color)
            self.undecided_swatch.set_color(cfg.undecided_color)
            self.shading.setCurrentIndex(max(0, self.shading.findData(cfg.shading)))
            self.tolerance.setText(f"{cfg.tolerance:g}")
            self._rebuild_table()
            self._show_seed_error("")
            self._show_table_error("")
            self.tolerance_error.hide()
        finally:
            self._loading = False

    def _sync_seed_widgets(self) -> None:
        expr = self.seed_kind.currentData() == "expression"
        self.seed_edit.setVisible(expr)
        self.seed_index.setVisible(not expr)

    def _rebuild_table(self) -> None:
        rows = self.config.rows
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            value = QLineEdit(row.value, self.table)
            value.setProperty("mono", True)
            value.setFrame(False)
            value.setToolTip(row.warning or "An expression in a, or ∞ (also inf)")
            value.setAccessibleName(f"Target {i + 1} value")
            value.textEdited.connect(lambda _t: self._edit_timer.start())
            value.editingFinished.connect(self.apply_pending)
            self.table.setCellWidget(i, COL_VALUE, value)
            self.table.setCellWidget(i, COL_COLOR, ColorSwatch(
                row.color, lambda c, k=i: self._set_row_color(k, c), self.table))
            label = QLineEdit(row.label, self.table)
            label.setFrame(False)
            label.setPlaceholderText(row.display_label())
            label.setAccessibleName(f"Target {i + 1} label")
            label.editingFinished.connect(lambda k=i, w=label: self._set_row_label(k, w.text()))
            self.table.setCellWidget(i, COL_LABEL, label)
            match = QComboBox(self.table)
            for m in MATCH_CHOICES:
                match.addItem(MATCH_LABELS[m], m)
                match.setItemData(match.count() - 1, MATCH_TOOLTIPS[m], Qt.ItemDataRole.ToolTipRole)
            match.setCurrentIndex(match.findData(row.match))
            match.setToolTip(MATCH_TOOLTIPS[row.match])
            match.currentIndexChanged.connect(lambda _i, k=i, w=match: self._set_row_match(k, w))
            self.table.setCellWidget(i, COL_MATCH, match)
            header = "⚠" if row.warning else str(i + 1)
            item = self.table.verticalHeaderItem(i)
            if item is None:
                from PySide6.QtWidgets import QTableWidgetItem
                item = QTableWidgetItem()
                self.table.setVerticalHeaderItem(i, item)
            item.setText(header)
            item.setToolTip(row.warning)

    # ---- edits ---------------------------------------------------------------------
    def _commit(self, compute: bool) -> None:
        if self._loading:
            return
        if compute:
            self.apply_pending()
        else:
            self._on_change(False)

    def apply_pending(self) -> None:
        """Reads the seed and every target value; applies them (a compute
        change) if all are valid and anything changed."""
        self._edit_timer.stop()
        if self._loading:
            return
        cfg = self.config
        seed_kind = self.seed_kind.currentData()
        seed = self.seed_edit.text().strip() or "0"
        seed_err = expression_error(seed) if (seed_kind == "expression" and
                                              self._plane == "parameter") else ""
        values = []
        row_errs = []
        for i in range(self.table.rowCount()):
            w = self.table.cellWidget(i, COL_VALUE)
            text = w.text().strip() if w is not None else cfg.rows[i].value
            values.append(text)
            err = "" if is_infinity(text) else expression_error(text)
            theme.set_invalid(w, bool(err))
            if err:
                row_errs.append(f"Row {i + 1}: {err}")
        self._show_seed_error(seed_err)
        self._show_table_error("; ".join(row_errs))
        if seed_err or row_errs:
            return
        before = cfg.compute_key("parameter")
        cfg.seed_kind, cfg.seed, cfg.seed_index = seed_kind, seed, self.seed_index.value()
        for row, text in zip(cfg.rows, values):
            if text != row.value:
                row.value = text
                row.warning = ""
        if cfg.compute_key("parameter") != before:
            self._on_change(True)

    def _show_seed_error(self, msg: str) -> None:
        theme.set_invalid(self.seed_edit, bool(msg))
        self.seed_error.setText(msg)
        self.seed_error.setVisible(bool(msg))

    def _show_table_error(self, msg: str) -> None:
        self.table_error.setText(msg)
        self.table_error.setVisible(bool(msg))

    def _on_seed_kind_changed(self, _i: int) -> None:
        self._sync_seed_widgets()
        self._commit(compute=True)

    def _on_shading_changed(self, _i: int) -> None:
        if self._loading:
            return
        self.config.shading = self.shading.currentData()
        self._on_change(False)

    def _on_tolerance_edited(self) -> None:
        if self._loading:
            return
        try:
            tol = float(self.tolerance.text())
            ok = 0.0 < tol < 1.0
        except ValueError:
            ok = False
        theme.set_invalid(self.tolerance, not ok)
        self.tolerance_error.setText("" if ok else "a number in (0, 1)")
        self.tolerance_error.setVisible(not ok)
        if ok and tol != self.config.tolerance:
            self.config.tolerance = tol
            self._on_change(True)

    def _set_color(self, field: str, color: str) -> None:
        setattr(self.config, field, color)
        self._on_change(False)

    def _set_row_color(self, i: int, color: str) -> None:
        self.config.rows[i].color = color
        self._on_change(False)

    def _set_row_label(self, i: int, text: str) -> None:
        if self.config.rows[i].label != text:
            self.config.rows[i].label = text
            self._on_change(False)

    def _set_row_match(self, i: int, combo: QComboBox) -> None:
        if self._loading:
            return
        m = combo.currentData()
        combo.setToolTip(MATCH_TOOLTIPS[m])
        if self.config.rows[i].match != m:
            self.config.rows[i].match = m
            self._on_change(True)

    def selected_row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else self.table.currentRow()

    def add_row(self, row: TargetRow | None = None) -> None:
        n = len(self.config.rows)
        self.config.rows.append(row or TargetRow("0", ROW_PALETTE[n % len(ROW_PALETTE)]))
        self._rebuild_table()
        self.table.selectRow(n)
        self._on_change(True)

    def remove_selected(self) -> None:
        i = self.selected_row()
        if 0 <= i < len(self.config.rows):
            del self.config.rows[i]
            self._rebuild_table()
            self._on_change(True)

    def move_selected(self, direction: int) -> None:
        i = self.selected_row()
        j = i + direction
        rows = self.config.rows
        if 0 <= i < len(rows) and 0 <= j < len(rows):
            rows[i], rows[j] = rows[j], rows[i]
            self._rebuild_table()
            self.table.selectRow(j)
            self._on_change(True)

    # ---- presets -------------------------------------------------------------------
    def _fill_presets_menu(self) -> None:
        menu = self.presets_menu
        menu.clear()
        menu.addAction("Legacy: 0 → 1 white, ∞ blue, else black",
                       lambda: self.apply_preset(legacy_preset()))
        menu.addAction("Attractors at this a", self.apply_attractors_preset)
        fam = family_preset(self._family_name())
        if fam is not None:
            menu.addAction(f"Family preset ({self._family_name()})", lambda: self.apply_preset(fam))

    def apply_preset(self, cfg: TargetsConfig) -> None:
        self.session.targets = cfg.copy()
        self.refresh_from_session()
        self._on_change(True)

    def apply_attractors_preset(self) -> None:
        self.apply_preset(attractors_preset(self.session.map, self.session.param, self.config))
