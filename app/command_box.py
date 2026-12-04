"""command_box.py -- the ⌘K / Ctrl+K command box (Edit ▸ Command…).

One field that takes any of:
  - a menu command, by name ("single view", "lyap", "find centre");
  - a Library family, by name ("mcmullen", "newton");
  - a new formula f(z) ("z^2 + c", "cz^3 + 1"), applied as the equation
    editor's Return would.

Matching is fuzzy (fuzzy_score): the typed characters must appear in order
in the candidate, case-insensitively; contiguous runs and word starts score
higher, so "sv" finds "Single view" and "pgre" finds "Parameter plane ▸
Green's". Enter runs the highlighted entry, Up/Down move, Esc closes.

The candidates are read from the window when the box opens (every enabled
leaf action of the menu bar, every Library name), so a menu item or family
added later needs nothing here. The box is a frameless tool window placed
by app.popups under the header bar, on the window's own screen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QFrame, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu,
                               QMenuBar, QVBoxLayout, QWidget)

from app import popups

MAX_RESULTS = 12
SEP = " ▸ "


@dataclass
class Candidate:
    kind: str             # "command" | "family" | "formula"
    label: str            # what is matched and shown ("View ▸ Single view")
    detail: str           # shown dimmed on the right (shortcut, "Library", ...)
    run: Callable[[], None]


def fuzzy_score(query: str, text: str) -> float | None:
    """None unless every character of `query` (spaces ignored) appears in
    `text` in order, case-insensitively; else a score, higher is better:
    +1 per matched character, +2 when it continues a run, +3 when it starts
    a word, minus a little for length (shorter candidates first)."""
    q = [c for c in query.lower() if not c.isspace()]
    if not q:
        return 0.0
    t = text.lower()
    score, ti, prev = 0.0, 0, -2
    for c in q:
        found = t.find(c, ti)
        if found < 0:
            return None
        score += 1.0
        if found == prev + 1:
            score += 2.0
        if found == 0 or not t[found - 1].isalnum():
            score += 3.0
        prev, ti = found, found + 1
    return score - 0.01 * len(t)


def _submenus(widget: QWidget) -> dict:
    """{its menuAction(): submenu} for `widget`'s direct child menus.
    (Never QAction.menu(): PySide6 hands the returned wrapper's ownership
    to Python, and the submenu is deleted when that wrapper is collected.)"""
    return {m.menuAction(): m
            for m in widget.findChildren(QMenu, options=Qt.FindChildOption.FindDirectChildrenOnly)}


def menu_commands(menu_bar: QMenuBar) -> list[Candidate]:
    """Every enabled, visible leaf action of the menu bar, labelled by its
    menu path ("View ▸ Parameter plane ▸ Green's")."""
    out: list[Candidate] = []

    def clean(text: str) -> str:
        text = text.split("\t", 1)[0]   # "Escape\t1": the part after a tab is a key label
        return text.replace("&&", "\0").replace("&", "").replace("\0", "&").strip()

    def walk(menu: QMenu, path: list[str]) -> None:
        subs = _submenus(menu)
        for action in menu.actions():
            text = clean(action.text())
            if action.isSeparator() or not text or not action.isVisible():
                continue
            if action in subs:
                walk(subs[action], path + [text])
                continue
            if not action.isEnabled():
                continue
            label = SEP.join(path + [text.rstrip(".").rstrip("…")])
            keys = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            if "\t" in action.text():   # a plane key shown in the menu ("1", "R")
                keys = action.text().split("\t", 1)[1] + (f" / {keys}" if keys else "")
            out.append(Candidate("command", label, keys, action.trigger))

    tops = _submenus(menu_bar)
    for top in menu_bar.actions():
        if top in tops and top.isVisible():
            walk(tops[top], [clean(top.text())])
    return out


def looks_like_formula(text: str) -> bool:
    """A formula rather than a command name: it mentions z, or has an
    operator, digit or bracket ("z^2+c", "2(z-1)"). Plain words ("escape",
    which would parse as a product of parameters) are names."""
    return "z" in text or any(c in text for c in "+-*/^()0123456789")


class CommandBox(QFrame):
    """The box. `window` is the SandboxWindow it drives; `formula_check`
    returns None for a formula cdx accepts, else its message;
    `apply_formula` applies one; `families`/`load_family` list and load
    Library entries."""

    ran = Signal(str)   # the label of the entry that ran

    def __init__(self, window, *, families: Callable[[], list[str]],
                 load_family: Callable[[str], object],
                 formula_check: Callable[[str], str | None],
                 apply_formula: Callable[[str], object], exclude: tuple[QAction, ...] = ()):
        super().__init__(window, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("CommandBox")
        self.setProperty("role", "popover")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._window = window
        self._families = families
        self._load_family = load_family
        self._formula_check = formula_check
        self._apply_formula = apply_formula
        self._exclude = exclude
        self._commands: list[Candidate] = []
        self._shown: list[Candidate] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)
        self.field = QLineEdit(self)
        self.field.setPlaceholderText("A command, a Library family, or a formula f(z)")
        self.field.setAccessibleName("Command box")
        self.field.textChanged.connect(self._refresh)
        self.field.installEventFilter(self)
        root.addWidget(self.field)
        self.results = QListWidget(self)
        self.results.setAccessibleName("Matches")
        self.results.setUniformItemSizes(True)
        self.results.itemActivated.connect(lambda _item: self.run_current())
        root.addWidget(self.results, 1)
        self.message = QLabel("", self)
        self.message.setProperty("role", "caption")
        self.message.setWordWrap(True)
        root.addWidget(self.message)

    # ---- opening -------------------------------------------------------------------
    def open(self) -> None:
        self._commands = [c for c in menu_commands(self._window.menuBar())
                          if not any(c.run == a.trigger for a in self._exclude)]
        self.field.clear()
        self._refresh("")
        anchor = getattr(self._window, "top_bar", self._window)
        popups.place(self, anchor, QSize(620, 380), 200)
        self.show()
        self.raise_()
        self.activateWindow()
        self.field.setFocus()

    # ---- matching ------------------------------------------------------------------
    def candidates(self, text: str) -> list[Candidate]:
        """The ranked matches for `text` (what the list shows)."""
        text = text.strip()
        pool = list(self._commands)
        pool += [Candidate("family", f"Library{SEP}{name}", "family",
                           (lambda n=name: self._load_family(n))) for name in self._families()]
        scored = []
        for c in pool:
            s = fuzzy_score(text, c.label.split(SEP)[-1])        # the name itself first
            whole = fuzzy_score(text, c.label)                   # else the full path
            best = max((x for x in (None if s is None else s + 5.0, whole) if x is not None),
                       default=None)
            if best is not None:
                scored.append((best, c))
        scored.sort(key=lambda sc: -sc[0])
        out = [c for _, c in scored[:MAX_RESULTS]]
        if text and self._formula_check(text) is None:
            formula = Candidate("formula", f"f(z) = {text}", "apply formula",
                                lambda t=text: self._apply_formula(t))
            # A name typed out ("mcmullen3") stays first; the formula reading
            # of the same text comes next.
            named = bool(out) and out[0].label.split(SEP)[-1].lower().startswith(text.lower())
            if not out or (looks_like_formula(text) and not named):
                out.insert(0, formula)
            elif looks_like_formula(text):
                out.insert(1, formula)
        return out

    def _refresh(self, text: str) -> None:
        self._shown = self.candidates(text)
        self.results.clear()
        for c in self._shown:
            item = QListWidgetItem(f"{c.label}    {c.detail}" if c.detail else c.label)
            item.setToolTip(c.label)
            self.results.addItem(item)
        if self._shown:
            self.results.setCurrentRow(0)
        err = self._formula_check(text.strip()) if text.strip() else None
        if not self._shown and err:
            self.message.setText(f"Not a command or family, and not a formula: {err}")
        else:
            self.message.setText("")

    # ---- running -------------------------------------------------------------------
    def run_current(self) -> bool:
        """Runs the highlighted entry and closes; False if there is none."""
        row = self.results.currentRow()
        if not 0 <= row < len(self._shown):
            return False
        c = self._shown[row]
        self.hide()
        c.run()
        self.ran.emit(c.label)
        return True

    def eventFilter(self, watched, event) -> bool:
        if watched is self.field and event.type() == event.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.run_current()
                return True
            if key == Qt.Key.Key_Escape:
                self.hide()
                return True
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up) and self.results.count():
                step = 1 if key == Qt.Key.Key_Down else -1
                row = (self.results.currentRow() + step) % self.results.count()
                self.results.setCurrentRow(row)
                return True
        return super().eventFilter(watched, event)

    def sizeHint(self) -> QSize:   # noqa: N802
        return QSize(620, 380)


def attach(window) -> tuple[CommandBox, QAction]:
    """Builds the box for a SandboxWindow and its Edit ▸ Command… action."""
    from app import controls
    from app.mathdisplay import cdx_error, map_parameter_names

    def check(text: str) -> str | None:
        return cdx_error(text, map_parameter_names(window.session.map))

    def apply(text: str) -> None:
        window.equation_panel.apply_expression(text)

    action = QAction("Command…", window)
    action.setShortcuts(controls.key_sequences("app.command_box"))
    box = CommandBox(window, families=lambda: list(window.session.library.names()),
                     load_family=window.library_panel.load_family,
                     formula_check=check, apply_formula=apply, exclude=(action,))
    action.triggered.connect(box.open)
    return box, action
