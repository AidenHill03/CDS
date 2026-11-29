"""app/form_builders.py -- Build ▾ "From zeros & poles…" and "From poles & residues…".

Two small dialogs over app.forms:

    ZerosPolesBuilder     f(z) = k · ∏ (z − ζᵢ)^mᵢ / ∏ (z − πⱼ)^nⱼ
                          a table of zeros (location, multiplicity), a table
                          of poles (location, order) and the scale k
    PolesResiduesBuilder  f(z) = P(z) + Σⱼ Σₛ r_{j,s} / (z − πⱼ)^s
                          the polynomial part's coefficients, and per pole its
                          location, order and residues r₁ … r_n

Every entry is a number or an expression in a ("a", "2*a+1", "1.5-0.3i").
The preview shows the map exactly as entered (symbolic); Apply puts the
generated expression in the f(z) field and applies it, and the map
remembers the table (RationalMap.authored_form) -- so the Equation tab shows
it in this form, and a Library entry saved from it keeps it.

Opened pre-filled with the current map in that form: its own table when it
was built this way, else its zeros/poles or residues at the current a (the
dialog says so).

Modal dialogs are not testable through exec(), so these are non-modal and
expose set_spec / spec / apply / save for tests (the same split
app.library_panel uses).
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFormLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import cdx
from app import forms
from app.mathdisplay import FormulaView

RECOMPUTE_DEBOUNCE_MS = 120
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


class _SpecDialog(QDialog):
    """Shared frame: body, preview, stats/error lines, Apply / Save."""

    title = ""
    form = ""

    def __init__(self, on_apply: Callable[[object], bool],
                 on_save: Callable[[object, str], bool] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.title)
        self.setObjectName(type(self).__name__)
        self.setModal(False)
        self._on_apply = on_apply
        self._on_save = on_save
        self._built_degree: int | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(8)
        self.body = QVBoxLayout()
        self.body.setSpacing(8)
        root.addLayout(self.body)

        self.source_label = QLabel(self)
        self.source_label.setProperty("role", "caption")
        self.source_label.setWordWrap(True)
        root.addWidget(self.source_label)

        prev_title = QLabel("PREVIEW", self)
        prev_title.setProperty("role", "section")
        root.addWidget(prev_title)
        self.preview = FormulaView(self, compact=True, px=17, height=60, tooltip=True)
        self.preview.setMinimumWidth(460)
        root.addWidget(self.preview)
        self.stats_label = QLabel(self)
        self.stats_label.setProperty("role", "caption")
        root.addWidget(self.stats_label)
        self.error_label = QLabel(self)
        self.error_label.setProperty("role", "error")
        self.error_label.setWordWrap(True)
        root.addWidget(self.error_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.hide)
        self.save_button = QPushButton("Save as family", self)
        self.save_button.setToolTip("Apply, and add it to the Library (it keeps this form)")
        self.save_button.clicked.connect(self.save)
        self.save_button.setVisible(on_save is not None)
        self.apply_button = QPushButton("Apply", self)
        self.apply_button.setProperty("role", "primary")
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self.apply)
        for b in (self.close_button, self.save_button, self.apply_button):
            buttons.addWidget(b)
        root.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(RECOMPUTE_DEBOUNCE_MS)
        self._timer.timeout.connect(self.recompute)

    # ---- table helpers -------------------------------------------------------------------
    def _make_table(self, headers: list[str], name: str) -> QTableWidget:
        t = QTableWidget(0, len(headers), self)
        t.setHorizontalHeaderLabels(headers)
        t.setAccessibleName(name)
        t.verticalHeader().setVisible(False)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        t.setMinimumHeight(110)
        t.verticalHeader().setDefaultSectionSize(34)
        t.itemChanged.connect(self._schedule)
        return t

    def _spin(self, value: int) -> QSpinBox:
        s = QSpinBox(self)
        s.setRange(1, forms.MAX_ORDER)
        s.setValue(int(value))
        s.valueChanged.connect(self._schedule)
        return s

    def _row_buttons(self, add_text: str, add, remove) -> QHBoxLayout:
        row = QHBoxLayout()
        b_add = QPushButton(add_text, self)
        b_add.clicked.connect(add)
        b_rm = QPushButton("Remove", self)
        b_rm.clicked.connect(remove)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        row.addStretch(1)
        return row

    @staticmethod
    def _text(t: QTableWidget, r: int, c: int) -> str:
        it = t.item(r, c)
        return it.text().strip() if it is not None else ""

    def _remove_selected(self, t: QTableWidget) -> None:
        r = t.currentRow()
        if r < 0:
            r = t.rowCount() - 1
        if r >= 0:
            t.removeRow(r)
            self._schedule()

    # ---- state ---------------------------------------------------------------------------
    def spec(self):   # pragma: no cover - overridden
        raise NotImplementedError

    def set_spec(self, spec, source_note: str = "") -> None:   # pragma: no cover - overridden
        raise NotImplementedError

    def generated_name(self) -> str:
        d = f" (degree {self._built_degree})" if self._built_degree is not None else ""
        return f"{self.title.rstrip('…').replace('From ', '').capitalize()}{d}"

    def fill_from_map(self, rational_map: cdx.RationalMap, a: complex) -> None:
        """Pre-fills from the current map: its own table if it was built in
        this form, else its numbers at a."""
        spec = forms.spec_from_json(rational_map.authored_form)
        if spec is not None and spec.form == self.form:
            self.set_spec(spec, "Filled from the current map, as it was built.")
            return
        try:
            F = cdx.factored_form(rational_map, complex(a))
        except (ValueError, RuntimeError):
            return
        if F.is_zero():
            return
        spec = forms.factored_spec_at(F) if self.form == "factored" else \
            forms.partial_spec_at(cdx.partial_fractions(F))
        at = f" at a = {forms.pretty_number(a)}" if rational_map.has_parameter() else ""
        self.set_spec(spec, f"Filled from the current map{at} (numbers to 6 significant figures).")

    # ---- reactions -----------------------------------------------------------------------
    def _schedule(self, *_args) -> None:
        self._timer.start()

    def recompute(self) -> bool:
        self._timer.stop()
        self._built_degree = None
        try:
            spec = self.spec()
            disp = forms.spec_display(spec)
            m = forms.build_map(spec)
        except forms.FormError as e:
            self.error_label.setText(str(e))
            self.preview.set_source("")
            self.stats_label.setText("")
            self.apply_button.setEnabled(False)
            self.save_button.setEnabled(False)
            return False
        self.error_label.setText("")
        self.preview.set_node(disp.node, disp.key, disp.full_source)
        self.preview.set_caption(disp.caption)
        a = 0.71 + 0.29j if m.has_parameter() else 0j
        try:
            self._built_degree = m.degree(a)
        except (ValueError, RuntimeError):
            self._built_degree = None
        bits = [f"degree {self._built_degree}" if self._built_degree is not None else "degree ?"]
        bits.append("symbolic in a" if spec.is_symbolic() else "no parameter" if not m.has_parameter()
                    else "")
        if disp.total > disp.shown:
            bits.append(f"{disp.total} {'factors' if self.form == 'factored' else 'terms'}")
        self.stats_label.setText(" · ".join(b for b in bits if b))
        self.apply_button.setEnabled(True)
        self.save_button.setEnabled(True)
        return True

    # ---- actions -------------------------------------------------------------------------
    def apply(self) -> bool:
        if not self.recompute():
            return False
        ok = self._on_apply(self.spec())
        if ok:
            self.hide()
        return ok

    def save(self) -> bool:
        if not self.recompute() or self._on_save is None:
            return False
        ok = self._on_save(self.spec(), self.generated_name())
        if ok:
            self.hide()
        return ok


class ZerosPolesBuilder(_SpecDialog):
    title = "From zeros & poles…"
    form = "factored"

    def __init__(self, on_apply, on_save=None, parent=None):
        super().__init__(on_apply, on_save, parent)
        head = QLabel("f(z) = k · ∏ (z − ζᵢ)ᵐⁱ / ∏ (z − πⱼ)ⁿʲ   ·   each entry a number or an "
                      "expression in a", self)
        head.setProperty("role", "caption")
        head.setWordWrap(True)
        self.body.addWidget(head)
        kform = QFormLayout()
        self.k_field = QLineEdit("1", self)
        self.k_field.setProperty("mono", True)
        self.k_field.setAccessibleName("Scale k")
        self.k_field.textChanged.connect(self._schedule)
        kform.addRow("Scale k", self.k_field)
        self.body.addLayout(kform)

        z_title = QLabel("ZEROS", self)
        z_title.setProperty("role", "section")
        self.body.addWidget(z_title)
        self.zeros_table = self._make_table(["Location ζ", "Multiplicity"], "Zeros")
        self.body.addWidget(self.zeros_table)
        self.body.addLayout(self._row_buttons("Add zero", lambda: self.add_zero("0", 1),
                                              lambda: self._remove_selected(self.zeros_table)))
        p_title = QLabel("POLES", self)
        p_title.setProperty("role", "section")
        self.body.addWidget(p_title)
        self.poles_table = self._make_table(["Location π", "Order"], "Poles")
        self.body.addWidget(self.poles_table)
        self.body.addLayout(self._row_buttons("Add pole", lambda: self.add_pole("0", 1),
                                              lambda: self._remove_selected(self.poles_table)))
        self.set_spec(forms.FactoredSpec("1", [("1", 2), ("a", 1)], [("0", 1)]))

    def _add_row(self, t: QTableWidget, loc: str, n: int) -> None:
        t.blockSignals(True)
        r = t.rowCount()
        t.insertRow(r)
        t.setItem(r, 0, QTableWidgetItem(loc))
        t.setCellWidget(r, 1, self._spin(n))
        t.blockSignals(False)
        self._schedule()

    def add_zero(self, loc: str = "0", m: int = 1) -> None:
        self._add_row(self.zeros_table, loc, m)

    def add_pole(self, loc: str = "0", n: int = 1) -> None:
        self._add_row(self.poles_table, loc, n)

    def _rows(self, t: QTableWidget) -> list[tuple[str, int]]:
        return [(self._text(t, r, 0), t.cellWidget(r, 1).value()) for r in range(t.rowCount())]

    def spec(self) -> forms.FactoredSpec:
        return forms.FactoredSpec(self.k_field.text().strip() or "1", self._rows(self.zeros_table),
                                  self._rows(self.poles_table))

    def set_spec(self, spec: forms.FactoredSpec, source_note: str = "") -> None:
        self.k_field.blockSignals(True)
        self.k_field.setText(spec.k)
        self.k_field.blockSignals(False)
        for t, rows in ((self.zeros_table, spec.zeros), (self.poles_table, spec.poles)):
            t.setRowCount(0)
            for loc, n in rows:
                self._add_row(t, loc, n)
        self.source_label.setText(source_note)
        self.source_label.setVisible(bool(source_note))
        self.recompute()


class PolesResiduesBuilder(_SpecDialog):
    title = "From poles & residues…"
    form = "partial"

    def __init__(self, on_apply, on_save=None, parent=None):
        super().__init__(on_apply, on_save, parent)
        head = QLabel("f(z) = P(z) + Σⱼ Σₛ rⱼ,ₛ / (z − πⱼ)ˢ   ·   each entry a number or an "
                      "expression in a", self)
        head.setProperty("role", "caption")
        head.setWordWrap(True)
        self.body.addWidget(head)
        pform = QFormLayout()
        self.poly_field = QLineEdit("0, 0, 1", self)
        self.poly_field.setProperty("mono", True)
        self.poly_field.setPlaceholderText("c₀, c₁, c₂, …   (constant first; empty: P = 0)")
        self.poly_field.setToolTip("The polynomial part P(z) = c₀ + c₁z + c₂z² + …, constant first")
        self.poly_field.setAccessibleName("Polynomial part coefficients")
        self.poly_field.textChanged.connect(self._schedule)
        pform.addRow("P(z) coefficients", self.poly_field)
        self.body.addLayout(pform)

        p_title = QLabel("POLES", self)
        p_title.setProperty("role", "section")
        self.body.addWidget(p_title)
        self.poles_table = self._make_table(["Location π", "Order", "r₁"], "Poles and residues")
        self.body.addWidget(self.poles_table)
        self.body.addLayout(self._row_buttons("Add pole", lambda: self.add_pole("0", ["1"]),
                                              lambda: self._remove_selected(self.poles_table)))
        self.set_spec(forms.PartialSpec(["0", "0", "1"], [("0", ["0", "a"])]))

    # Columns: location, order, then r1 .. r_(max order). A row's cells
    # beyond its order are disabled and blank.
    def _max_order(self) -> int:
        t = self.poles_table
        return max([1] + [t.cellWidget(r, 1).value() for r in range(t.rowCount())])

    def _sync_columns(self) -> None:
        t = self.poles_table
        t.blockSignals(True)
        want = 2 + self._max_order()
        if t.columnCount() != want:
            t.setColumnCount(want)
            t.setHorizontalHeaderLabels(["Location π", "Order"]
                                        + [f"r{str(s).translate(_SUB)}" for s in range(1, want - 1)])
            for c in range(2, want):
                t.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
                t.setColumnWidth(c, 72)
        for r in range(t.rowCount()):
            order = t.cellWidget(r, 1).value()
            for c in range(2, want):
                it = t.item(r, c)
                if it is None:
                    it = QTableWidgetItem("0" if c - 1 <= order else "")
                    t.setItem(r, c, it)
                enabled = c - 1 <= order
                flags = it.flags()
                if enabled:
                    it.setFlags(flags | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsEditable)
                    if not it.text():
                        it.setText("0")
                else:
                    it.setText("")
                    it.setFlags(flags & ~Qt.ItemFlag.ItemIsEnabled & ~Qt.ItemFlag.ItemIsEditable)
        t.blockSignals(False)

    def _on_order_changed(self, *_args) -> None:
        self._sync_columns()
        self._schedule()

    def add_pole(self, loc: str = "0", residues: list[str] | None = None) -> None:
        residues = residues or ["1"]
        t = self.poles_table
        t.blockSignals(True)
        r = t.rowCount()
        t.insertRow(r)
        t.setItem(r, 0, QTableWidgetItem(loc))
        spin = self._spin(len(residues))
        spin.valueChanged.connect(self._on_order_changed)
        t.setCellWidget(r, 1, spin)
        t.blockSignals(False)
        self._sync_columns()
        t.blockSignals(True)
        for s, res in enumerate(residues, 1):
            t.item(r, 1 + s).setText(res)
        t.blockSignals(False)
        self._schedule()

    def spec(self) -> forms.PartialSpec:
        raw = self.poly_field.text().strip()
        poly = [c.strip() for c in raw.split(",")] if raw else []
        poles = []
        t = self.poles_table
        for r in range(t.rowCount()):
            order = t.cellWidget(r, 1).value()
            poles.append((self._text(t, r, 0), [self._text(t, r, 1 + s) or "0" for s in range(1, order + 1)]))
        return forms.PartialSpec(poly, poles)

    def set_spec(self, spec: forms.PartialSpec, source_note: str = "") -> None:
        self.poly_field.blockSignals(True)
        self.poly_field.setText(", ".join(spec.poly))
        self.poly_field.blockSignals(False)
        self.poles_table.setRowCount(0)
        for loc, res in spec.poles:
            self.add_pole(loc, list(res))
        self._sync_columns()
        self.source_label.setText(source_note)
        self.source_label.setVisible(bool(source_note))
        self.recompute()
