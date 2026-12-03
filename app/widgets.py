"""widgets.py -- small reusable pieces of the redesigned window.

  SegmentedControl  exclusive, checkable QToolButtons in a QButtonGroup; the
                    items carry data (e.g. RENDER_MODES ids), the buttons
                    only ever show friendly labels.
  TabbedDock        a QDockWidget holding an underline tab strip + stacked
                    pages, collapsible to just its tab strip (a vertical
                    strip when docked at the side).
  MapChip           the header bar's "family  formula" pill (opens the
                    equation editor).
  TopBar            the header bar: map chip, the value of a, the cursor
                    readout, the workspace switch, engine/render status.

Looks come from app/theme.py through dynamic properties; nothing here
hard-codes a color.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QDockWidget, QFrame, QHBoxLayout, QLabel, QLayout,
                               QMenu, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
                               QTabBar,
                               QToolButton, QVBoxLayout, QWidget)

from app import theme

QWIDGETSIZE_MAX = (1 << 24) - 1


# ---- flow layout ---------------------------------------------------------------------------------
class FlowLayout(QLayout):
    """Left-to-right, wrapping to a new row when out of width (Qt's flow-layout example)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _do_layout(self, rect: QRect, apply: bool) -> int:
        x, y, line_h = rect.x(), rect.y(), 0
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            if x + hint.width() > rect.right() + 1 and line_h > 0:
                x = rect.x()
                y += line_h + self._spacing
                line_h = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y()



# ---- segmented control ----------------------------------------------------------------
@dataclass(frozen=True)
class Segment:
    data: Any
    label: str
    tooltip: str = ""


class SegmentedControl(QFrame):
    """`selected(data)` fires on a user click only; set_current() is silent.

    `groups` lets one control hold several runs of segments separated by a
    thin divider (Single view's "Parameter ▸ … | Dynamical ▸ …").

    `overflow` (parallel to `groups`) puts further segments behind a "More ▾"
    button at the end of their group, as menu entries. While one of them is
    current, that button is checked and reads "<its label> ▾". items() and
    labels() are the visible segments; overflow_items() the menu's;
    trigger(data) selects any of them as a click would."""

    selected = Signal(object)

    def __init__(self, segments: Iterable[Segment] = (), parent: QWidget | None = None,
                 accessible_name: str = ""):
        super().__init__(parent)
        self.setProperty("role", "segmented")
        self.setAccessibleName(accessible_name)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.buttonClicked.connect(self._on_clicked)
        self._buttons: dict[Any, QToolButton] = {}
        self._overflow: dict[Any, tuple[QToolButton, Segment]] = {}   # data -> (More button, segment)
        self._more_buttons: list[QToolButton] = []
        self._last_selected: Any = None
        self.set_segments([list(segments)])
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    MORE_TEXT = "More ▾"

    def set_segments(self, groups: list[list[Segment]], titles: list[str] | None = None,
                     overflow: list[list[Segment]] | None = None) -> None:
        """`titles`: an optional small caption before each group (Single
        view's "Parameter ▸" / "Dynamical ▸"); `overflow`: see the class
        docstring."""
        current = self.current()
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()          # deleteLater alone leaves it painted until
                item.widget().deleteLater()   # the event loop next runs deferred deletes
        for button in list(self._group.buttons()):
            self._group.removeButton(button)
        self._buttons.clear()
        self._overflow.clear()
        self._more_buttons.clear()
        for gi, segments in enumerate(groups):
            if gi > 0 and segments:
                divider = QFrame(self)
                divider.setProperty("role", "segmentDivider")
                divider.setFixedWidth(1)
                self._layout.addWidget(divider)
            if titles and gi < len(titles) and titles[gi]:
                caption = QLabel(titles[gi], self)
                caption.setProperty("role", "segmentGroup")
                self._layout.addWidget(caption)
            for seg in segments:
                button = QToolButton(self)
                button.setProperty("role", "segment")
                button.setText(seg.label)
                button.setToolTip(seg.tooltip or seg.label)
                button.setAccessibleName(seg.tooltip or seg.label)
                button.setCheckable(True)
                button.setAutoRaise(False)
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
                button.setProperty("segmentData", seg.data)
                button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                self._group.addButton(button)
                self._layout.addWidget(button)
                self._buttons[seg.data] = button
            extra = overflow[gi] if overflow and gi < len(overflow) else []
            if extra:
                self._add_more_button(extra)
        if current in self._buttons:
            self._buttons[current].setChecked(True)
        elif current in self._overflow:
            self.set_current(current)

    def _add_more_button(self, segments: list[Segment]) -> None:
        more = QToolButton(self)
        more.setProperty("role", "segment")
        more.setText(self.MORE_TEXT)
        more.setToolTip("More modes: " + ", ".join(s.label for s in segments))
        more.setAccessibleName("More modes")
        more.setCheckable(True)
        more.setAutoRaise(False)
        more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        more.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(more)
        for seg in segments:
            action = menu.addAction(seg.label)
            action.setToolTip(seg.tooltip or seg.label)
            action.setCheckable(True)
            action.setData(seg.data)
            action.triggered.connect(lambda _checked=False, d=seg.data: self.trigger(d))
            self._overflow[seg.data] = (more, seg)
        menu.setToolTipsVisible(True)
        more.setMenu(menu)
        # In the exclusive group, so a click on an ordinary segment unchecks it.
        self._group.addButton(more)
        self._layout.addWidget(more)
        self._more_buttons.append(more)

    def _sync_more(self, data: Any) -> None:
        """Every More button reads "More ▾" except the one holding `data`,
        which reads "<label> ▾" and is checked; menu ticks follow."""
        for more in self._more_buttons:
            more.setText(self.MORE_TEXT)
            more.setProperty("segmentData", None)
            for action in more.menu().actions():
                action.setChecked(action.data() == data)
        if data in self._overflow:
            more, seg = self._overflow[data]
            more.setText(f"{seg.label} ▾")
            more.setProperty("segmentData", data)
            more.setChecked(True)

    def trigger(self, data: Any) -> None:
        """Selects `data` (a visible segment or an overflow entry) exactly as
        a user's click would: emits `selected` unless it is already current."""
        if data in self._buttons:
            self._buttons[data].click()
            return
        if data not in self._overflow:
            return
        self._sync_more(data)
        if data == self._last_selected:
            return
        self._last_selected = data
        self.selected.emit(data)

    def _on_clicked(self, button: QToolButton) -> None:
        if button in self._more_buttons:
            return   # the menu does the selecting (trigger)
        data = button.property("segmentData")
        self._sync_more(data)
        if data == self._last_selected:
            return   # re-clicking the selected segment changes nothing
        self._last_selected = data
        self.selected.emit(data)

    def set_current(self, data: Any) -> None:
        button = self._buttons.get(data)
        self._last_selected = data
        self._sync_more(data)
        if button is not None and not button.isChecked():
            button.setChecked(True)

    def current(self) -> Any:
        button = self._group.checkedButton() if hasattr(self, "_group") else None
        return None if button is None else button.property("segmentData")

    def button(self, data: Any) -> QToolButton | None:
        return self._buttons.get(data)

    def items(self) -> list[Any]:
        return list(self._buttons)

    def labels(self) -> list[str]:
        return [b.text() for b in self._buttons.values()]

    def overflow_items(self) -> list[Any]:
        return list(self._overflow)

    def more_buttons(self) -> list[QToolButton]:
        return list(self._more_buttons)


# ---- tabbed, collapsible dock -------------------------------------------------------------
class TabbedDock(QDockWidget):
    """A dock whose content is an underline tab strip over stacked pages.

    side="right": the strip sits at the top of the dock (tabs equal width);
    collapsed, the dock shrinks to a vertical strip of the same tabs.
    side="bottom": the strip (with an optional caps heading) is the dock's
    title bar; collapsed, only the strip remains.
    """

    currentChanged = Signal(int)
    collapsedChanged = Signal(bool)

    COLLAPSED_SIDE_WIDTH = 48

    def __init__(self, title: str, object_name: str, side: str, parent: QWidget | None = None,
                 heading: str | None = None):
        super().__init__(title, parent)
        self.setObjectName(object_name)
        self._side = side
        self._collapsed = False
        self._expanded_extent: int | None = None
        self._expanded_min_height = 0
        self._default_extent = 0   # bottom dock: height of a first expand (set_default_extent)
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea if side == "right"
                             else Qt.DockWidgetArea.BottomDockWidgetArea)

        self.tab_bar = QTabBar()
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setExpanding(side == "right")
        self.tab_bar.setUsesScrollButtons(False)
        self.tab_bar.setElideMode(Qt.TextElideMode.ElideNone)
        if side == "right":
            self.tab_bar.setProperty("role", "sidebarTabs")
        self.tab_bar.currentChanged.connect(self._on_tab_changed)
        self.tab_bar.tabBarClicked.connect(self._on_tab_clicked)

        self.stack = QStackedWidget()
        self._contents: list[QWidget] = []   # the tab widgets (pages may wrap them in a scroll area)

        self.collapse_button = QToolButton()
        self.collapse_button.setProperty("role", "icon")
        self.collapse_button.setAutoRaise(True)
        self.collapse_button.clicked.connect(lambda: self.set_collapsed(not self._collapsed))

        header = QWidget()
        header.setProperty("role", "surface")
        header_layout = QHBoxLayout(header)
        header_layout.setSpacing(4)
        if heading:
            self.heading_label = QLabel(heading.upper())
            self.heading_label.setProperty("role", "dockTitle")
            header_layout.addWidget(self.heading_label)
            header_layout.addSpacing(8)
        else:
            self.heading_label = None
        header_layout.addWidget(self.tab_bar, 1 if side == "right" else 0)
        if side != "right":
            header_layout.addStretch(1)
        header_layout.addWidget(self.collapse_button)
        self.header = header
        self._header_layout = header_layout
        # Summary mode (set_summary): the header becomes one summary line --
        # lead content, then one button per tab instead of the tab strip.
        self._summary_lead: QWidget | None = None
        self._summary_buttons: list[QPushButton] = []
        self._summary_box: QHBoxLayout | None = None
        self._summary_label: Callable[[str, bool], str] | None = None

        if side == "right":
            header_layout.setContentsMargins(0, 0, 4, 0)
            self.setTitleBarWidget(QWidget())   # the tab strip is the header
            self.side_bar = QTabBar()
            self.side_bar.setShape(QTabBar.Shape.RoundedEast)
            self.side_bar.setDrawBase(False)
            self.side_bar.setProperty("role", "sidebarTabs")
            self.side_bar.tabBarClicked.connect(self._on_side_tab_clicked)
            self.expand_button = QToolButton()
            self.expand_button.setProperty("role", "icon")
            self.expand_button.setAutoRaise(True)
            self.expand_button.clicked.connect(lambda: self.set_collapsed(False))

            expanded = QWidget()
            ev = QVBoxLayout(expanded)
            ev.setContentsMargins(0, 0, 0, 0)
            ev.setSpacing(0)
            ev.addWidget(header)
            ev.addWidget(self.stack, 1)
            collapsed = QWidget()
            collapsed.setProperty("role", "surface")
            cv = QVBoxLayout(collapsed)
            cv.setContentsMargins(4, 4, 4, 4)
            cv.setSpacing(4)
            cv.addWidget(self.expand_button, 0, Qt.AlignmentFlag.AlignHCenter)
            cv.addWidget(self.side_bar, 0, Qt.AlignmentFlag.AlignHCenter)
            cv.addStretch(1)
            self._pages = QStackedWidget()
            self._pages.addWidget(expanded)
            self._pages.addWidget(collapsed)
            self.setWidget(self._pages)
        else:
            header_layout.setContentsMargins(14, 0, 8, 0)
            self.side_bar = None
            self.setTitleBarWidget(header)
            self.setWidget(self.stack)
        self._update_collapse_icons()

    # ---- tabs ----
    def add_tab(self, widget: QWidget, title: str, tooltip: str = "", scroll: bool = True) -> int:
        return self.insert_tab(self.count(), widget, title, tooltip, scroll)

    def insert_tab(self, index: int, widget: QWidget, title: str, tooltip: str = "",
                   scroll: bool = True) -> int:
        """`scroll`: wrap the page in a scroll area, so a dock smaller than
        the page's own minimum size scrolls instead of refusing to shrink
        (everything stays reachable on a small screen)."""
        page = widget
        if scroll:
            page = QScrollArea()
            page.setWidgetResizable(True)
            page.setFrameShape(QFrame.Shape.NoFrame)
            page.setWidget(widget)
        self._contents.insert(index, widget)
        self.stack.insertWidget(index, page)
        index = self.tab_bar.insertTab(index, title)
        if tooltip:
            self.tab_bar.setTabToolTip(index, tooltip)
        if self.side_bar is not None:
            self.side_bar.insertTab(index, title)
        self.stack.setCurrentIndex(self.tab_bar.currentIndex())
        self._rebuild_summary_buttons()
        return index

    def set_tab_visible(self, index: int, visible: bool) -> None:
        self.tab_bar.setTabVisible(index, visible)
        if self.side_bar is not None:
            self.side_bar.setTabVisible(index, visible)
        if 0 <= index < len(self._summary_buttons):
            self._summary_buttons[index].setVisible(visible)

    def is_tab_visible(self, index: int) -> bool:
        return self.tab_bar.isTabVisible(index)

    # ---- summary mode (bottom dock, artboard D) ----
    def set_summary(self, lead: QWidget, label: Callable[[str, bool], str] | None = None) -> None:
        """Turns the bottom dock's header into one summary line: `lead` (e.g.
        EQUATION, the typeset f(z) and a) on the left, then one button per
        tab on the right in place of the tab strip and collapse chevron.
        A button expands the dock to its tab; clicking the button of the
        tab already open collapses it again. `label(title, open)` gives a
        button's text (default: the tab's title)."""
        self._summary_lead = lead
        self._summary_label = label
        layout = self._header_layout
        for w in (self.heading_label, self.tab_bar, self.collapse_button):
            if w is not None:
                w.hide()
        while layout.count():
            layout.takeAt(0)
        layout.setContentsMargins(18, 8, 18, 8)
        layout.setSpacing(10)
        layout.addWidget(lead, 1)
        self._summary_box = QHBoxLayout()
        self._summary_box.setSpacing(8)
        layout.addLayout(self._summary_box)
        self.header.setProperty("role", "dockSummary")
        self.header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.header.setMinimumHeight(48)
        self._rebuild_summary_buttons()

    def summary_buttons(self) -> list[QPushButton]:
        return list(self._summary_buttons)

    def summary_button(self, widget: QWidget) -> QPushButton | None:
        index = self.index_of(widget)
        return self._summary_buttons[index] if 0 <= index < len(self._summary_buttons) else None

    def _rebuild_summary_buttons(self) -> None:
        if self._summary_box is None:
            return
        for button in self._summary_buttons:
            self._summary_box.removeWidget(button)
            button.deleteLater()
        self._summary_buttons = []
        for i in range(self.count()):
            button = QPushButton(self.header)
            button.setProperty("role", "dockButton")
            button.setCheckable(True)
            button.setToolTip(self.tab_bar.tabToolTip(i))
            button.clicked.connect(lambda _c=False, w=self._contents[i]: self.toggle_tab(w))
            button.setVisible(self.tab_bar.isTabVisible(i))
            self._summary_box.addWidget(button)
            self._summary_buttons.append(button)
        self._sync_summary_buttons()

    def toggle_tab(self, widget: QWidget) -> None:
        """A summary button: open the dock on `widget`'s tab, or collapse it
        when that tab is already the open one."""
        if not self._collapsed and self.current_widget() is widget and not self.isHidden():
            self.set_collapsed(True)
        else:
            self.reveal(widget)

    def _sync_summary_buttons(self) -> None:
        for i, button in enumerate(self._summary_buttons):
            is_open = not self._collapsed and i == self.current_index()
            title = self.tab_bar.tabText(i)
            button.setText(self._summary_label(title, is_open) if self._summary_label else title)
            button.setAccessibleName(f"{title}: {'collapse' if is_open else 'open'}")
            if button.isChecked() != is_open:
                button.setChecked(is_open)

    def count(self) -> int:
        return self.tab_bar.count()

    def widget(self, index: int) -> QWidget | None:
        return self._contents[index] if 0 <= index < len(self._contents) else None

    def index_of(self, widget: QWidget) -> int:
        return self._contents.index(widget) if widget in self._contents else -1

    def tab_text(self, index: int) -> str:
        return self.tab_bar.tabText(index)

    def current_index(self) -> int:
        return self.tab_bar.currentIndex()

    def current_widget(self) -> QWidget | None:
        return self.widget(self.current_index())

    def set_current_index(self, index: int) -> None:
        self.tab_bar.setCurrentIndex(index)

    def set_current_widget(self, widget: QWidget) -> None:
        index = self.index_of(widget)
        if index >= 0:
            self.tab_bar.setCurrentIndex(index)

    def reveal(self, widget: QWidget | None = None) -> None:
        """Show the dock (reopening it if closed), expand it, and select
        `widget`'s tab -- what a menu item or shortcut that "goes to" a tab does."""
        if widget is not None:
            self.set_current_widget(widget)
        self.show()
        self.raise_()
        self.set_collapsed(False)

    def _on_tab_changed(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if self.side_bar is not None and self.side_bar.currentIndex() != index:
            self.side_bar.setCurrentIndex(index)
        self._sync_summary_buttons()
        self.currentChanged.emit(index)

    def _on_tab_clicked(self, index: int) -> None:
        # Bottom dock: clicking a tab of a collapsed dock opens it.
        if self._collapsed and index >= 0:
            self.set_collapsed(False)

    def _on_side_tab_clicked(self, index: int) -> None:
        if index >= 0:
            self.tab_bar.setCurrentIndex(index)
        self.set_collapsed(False)

    # ---- collapse ----
    def set_expanded_minimum_height(self, height: int) -> None:
        """A bottom dock's minimum height while EXPANDED (collapsed it is just
        its tab strip): e.g. so the Equation tab's field and a one-line
        preview are never cut off."""
        self._expanded_min_height = max(0, int(height))
        if not self._collapsed:
            self.setMinimumHeight(self._expanded_min_height)

    def set_default_extent(self, height: int) -> None:
        """A bottom dock's height the first time it expands (before the user
        has sized it), e.g. when it starts collapsed."""
        self._default_extent = max(0, int(height))

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        if collapsed == self._collapsed:
            return
        main = self.parentWidget()
        if self._side == "right":
            if collapsed:
                self._expanded_extent = self.width()
                self._pages.setCurrentIndex(1)
                self.setMinimumWidth(self.COLLAPSED_SIDE_WIDTH)
                self.setMaximumWidth(self.COLLAPSED_SIDE_WIDTH)
            else:
                self._pages.setCurrentIndex(0)
                self.setMinimumWidth(0)
                self.setMaximumWidth(QWIDGETSIZE_MAX)
                if main is not None and self._expanded_extent:
                    main.resizeDocks([self], [self._expanded_extent], Qt.Orientation.Horizontal)
        else:
            if collapsed:
                # Only a height the user could actually see counts as the
                # one to come back to (not a not-yet-laid-out dock's).
                if self.isVisible() and self.height() > self.header.sizeHint().height() + 8:
                    self._expanded_extent = self.height()
                # Zero height, NOT hide(): a QDockWidget whose content widget
                # is hidden takes its maximum WIDTH from the title bar alone,
                # and the collapsed dock then stops short of the window's
                # right edge instead of spanning it.
                self.stack.setMaximumHeight(0)
                self.setMinimumHeight(0)
                self.setMaximumHeight(self.header.sizeHint().height())
            else:
                self.stack.setMaximumHeight(QWIDGETSIZE_MAX)
                self.setMaximumHeight(QWIDGETSIZE_MAX)
                self.setMinimumHeight(self._expanded_min_height)
                extent = self._expanded_extent or self._default_extent
                if main is not None and extent:
                    main.resizeDocks([self], [max(extent, self._expanded_min_height)],
                                     Qt.Orientation.Vertical)
        self._collapsed = collapsed
        self._update_collapse_icons()
        self._sync_summary_buttons()
        self.collapsedChanged.emit(collapsed)

    def _update_collapse_icons(self) -> None:
        color = theme.color("muted")
        if self._side == "right":
            self.collapse_button.setIcon(chevron_icon("right", color))
            self.collapse_button.setToolTip("Collapse the sidebar to its tabs")
            self.expand_button.setIcon(chevron_icon("left", color))
            self.expand_button.setToolTip("Expand the sidebar")
        else:
            self.collapse_button.setIcon(chevron_icon("up" if self._collapsed else "down", color))
            self.collapse_button.setToolTip("Expand" if self._collapsed else "Collapse to the tab strip")
        self.collapse_button.setAccessibleName(self.collapse_button.toolTip())


# ---- icons (painted, so they follow the theme's colors) --------------------------------------
def _icon(paint, size: int = 16) -> QIcon:
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    paint(painter, size)
    painter.end()
    return QIcon(pixmap)


def reset_icon(color) -> QIcon:
    """A counter-clockwise arrow (mockup B's reset glyph)."""
    def paint(p: QPainter, s: int) -> None:
        pen = QPen(color, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        r = QRectF(2.5, 2.5, s - 5, s - 5)
        path = QPainterPath()
        path.arcMoveTo(r, 160)
        path.arcTo(r, 160, 290)
        p.drawPath(path)
        start = path.pointAtPercent(0)
        p.drawLine(start, start + QPointF(0, -3.6))
        p.drawLine(start, start + QPointF(3.6, 0.4))
    return _icon(paint)


def chevron_icon(direction: str, color) -> QIcon:
    def paint(p: QPainter, s: int) -> None:
        pen = QPen(color, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        c, d = s / 2, 3.0
        pts = {"right": [(c - d / 2, c - d), (c + d / 2, c), (c - d / 2, c + d)],
               "left": [(c + d / 2, c - d), (c - d / 2, c), (c + d / 2, c + d)],
               "down": [(c - d, c - d / 2), (c, c + d / 2), (c + d, c - d / 2)],
               "up": [(c - d, c + d / 2), (c, c - d / 2), (c + d, c + d / 2)]}[direction]
        p.drawPolyline([QPointF(x, y) for x, y in pts])
    return _icon(paint)


def more_icon(color) -> QIcon:
    """⋯ (row menus)."""
    def paint(p: QPainter, s: int) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        for x in (s / 2 - 5, s / 2, s / 2 + 5):
            p.drawEllipse(QPointF(x, s / 2), 1.4, 1.4)
    return _icon(paint)


# ---- a label that elides instead of clipping ----------------------------------------------
class ElidedLabel(QLabel):
    """Shows "…" when its text doesn't fit; the full text is in the tooltip."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:   # noqa: N802 (Qt naming)
        self._full = text
        self.setToolTip(text)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        width = max(0, self.width())
        shown = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, width) \
            if width > 0 else self._full
        super().setText(shown)


# ---- map chip ---------------------------------------------------------------------------
class MapChip(QPushButton):
    """'family  formula' in a pill; clicking it opens the equation editor. The
    formula is typeset (app.mathdisplay) in compact mode, fitted to the
    chip's height, middle-elided when too wide; hovering shows the full
    typeset formula."""

    FORMULA_PX = 15
    MAX_FORMULA_WIDTH = 440

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from app.mathdisplay import FormulaView
        self.setProperty("role", "mapChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(8)
        self.name_label = QLabel(self)
        self.name_label.setProperty("role", "muted")
        self.name_label.setProperty("mono", True)
        self.formula_view = FormulaView(self, compact=True, px=self.FORMULA_PX,
                                        height=theme.CHIP_HEIGHT - 6,
                                        max_natural_width=self.MAX_FORMULA_WIDTH, tooltip=False)
        self.formula_view.set_empty_text("(empty map)")
        for w in (self.name_label, self.formula_view):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(w)
        self._formula = ""
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_map(self, name: str, formula: str, declared=()) -> None:
        """`declared`: the map's parameter names (mathdisplay.map_parameter_names)."""
        self.name_label.setText(name)
        self._formula = formula
        if not self.formula_view.set_source(formula, declared):
            # Not displayable (cdx rejects it -- not expected for a map that
            # exists): show nothing rather than a stale formula.
            self.formula_view.set_source("")
        self.setAccessibleName(f"{name}: {formula}. Open the library")
        self.updateGeometry()

    def formula(self) -> str:
        return self._formula

    def text_shown(self) -> str:
        return f"{self.name_label.text()} {self.formula_view.plain_text()}"

    def event(self, e) -> bool:
        from app.mathdisplay import FormulaToolTip
        if e.type() == QEvent.Type.ToolTip and self._formula:
            FormulaToolTip.show_for(self, e.globalPos(), self._formula, self.toolTip(),
                                    self.formula_view.node())
            return True
        if e.type() in (QEvent.Type.Leave, QEvent.Type.MouseButtonPress):
            FormulaToolTip.hide_for(self)
        return super().event(e)

    def sizeHint(self) -> QSize:
        layout = self.layout()
        hint = layout.sizeHint()
        return QSize(hint.width(), max(theme.CONTROL_HEIGHT, hint.height()))

    def minimumSizeHint(self) -> QSize:
        # The formula may elide down to a short stub; the top bar caps the
        # chip to the room its other controls leave (TopBar._fit_chip).
        m = self.layout().contentsMargins()
        w = m.left() + m.right() + self.name_label.sizeHint().width() + self.layout().spacing() + 90
        return QSize(min(w, self.sizeHint().width()), self.sizeHint().height())


# ---- header bar ----------------------------------------------------------------------------
class TopBar(QWidget):
    """The header bar: the only always-visible control (the 1.0 design pass).

        [name  f(z)]  a = [value]   cursor readout           [Explore|…]  engine · status

    The chip shows the map's name and its typeset f(z); clicking it opens the
    equation editor. The value of the active parameter is edited in place
    (SandboxWindow puts its own `a` field here: set_param_field). Layout
    only: SandboxWindow wires every control."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 5, 14, 5)
        layout.setSpacing(12)

        self.map_chip = MapChip(self)
        layout.addWidget(self.map_chip)

        self.param_name_label = QLabel("a =", self)
        self.param_name_label.setProperty("mono", True)
        self.param_name_label.setProperty("role", "paramName")
        layout.addWidget(self.param_name_label)
        self._param_slot = QHBoxLayout()
        self._param_slot.setSpacing(0)
        layout.addLayout(self._param_slot)
        self.param_field: QWidget | None = None

        # The cursor's coordinates (the old status bar's one job).
        self.cursor_label = QLabel("", self)
        self.cursor_label.setProperty("mono", True)
        self.cursor_label.setProperty("role", "statusText")
        self.cursor_label.setAccessibleName("Cursor coordinates")
        self.cursor_label.setMinimumWidth(40)
        self.cursor_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.cursor_label, 1)

        self.workspace_switch = SegmentedControl(
            [Segment("explore", "Explore", "The parameter and dynamical planes")], self,
            accessible_name="Workspace")
        self.workspace_switch.set_current("explore")
        self.workspace_switch.hide()   # shown once a module registers a workspace
        layout.addWidget(self.workspace_switch)


    def set_param_field(self, field: QWidget) -> None:
        """Put the window's `a` field in the bar (edited in place)."""
        self.param_field = field
        field.setParent(self)
        field.setMaximumWidth(260)
        self._param_slot.addWidget(field)

    def set_param_name(self, name: str | None) -> None:
        """'a =' for the active parameter; no parameter hides the field."""
        self.param_name_label.setText(f"{name} =" if name else "")
        self.param_name_label.setVisible(bool(name))
        if self.param_field is not None:
            self.param_field.setVisible(bool(name))

    def _fit_chip(self) -> None:
        """Caps the map chip to the width the other controls leave at their
        preferred sizes, so a long formula elides inside the chip instead of
        squeezing the workspace/view switches."""
        layout = self.layout()
        m = layout.contentsMargins()
        others = 0
        visible = 0
        for i in range(layout.count()):
            item = layout.itemAt(i)
            w = item.widget()
            if w is None and item.layout() is not None:   # the `a` field's slot
                others += item.layout().sizeHint().width()
                visible += 1
                continue
            if (w is None or w is self.map_chip or w is self.cursor_label
                    or not w.isVisibleTo(self)):
                continue
            others += w.sizeHint().width()
            visible += 1
        room = self.width() - m.left() - m.right() - others - layout.spacing() * (visible + 1)
        cap = max(self.map_chip.minimumSizeHint().width(), room)
        if self.map_chip.maximumWidth() != cap:
            self.map_chip.setMaximumWidth(cap)

    def resizeEvent(self, event) -> None:   # noqa: N802
        self._fit_chip()
        super().resizeEvent(event)

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.LayoutRequest:
            self._fit_chip()
        return super().event(e)



class RenderBar(QProgressBar):
    """Render progress: a ~3 px bar across the bottom of the window (the 1.0
    design). The engine/status text that used to be a chip in the header
    is its tooltip ("CPU · 412 ms", "Rendering both planes · full · GPU
    tiles 40 %"). Busy: determinate when GPU tiles report a fraction,
    otherwise indeterminate. Idle: an empty track, so the layout never
    moves."""

    HEIGHT = 3

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("RenderBar")
        self.setTextVisible(False)
        self.setFixedHeight(self.HEIGHT)
        self.setAccessibleName("Render progress")
        self.setRange(0, 1)
        self.setValue(0)
        self._text = ""
        self._busy = False

    def set_render_status(self, text: str, busy: bool, fraction: float | None = None) -> None:
        self._text, self._busy = text, busy
        self.setToolTip(text)
        self.setAccessibleDescription(text)
        if not busy:
            self.setRange(0, 1)
            self.setValue(0)
        elif fraction is None:
            self.setRange(0, 0)
        else:
            self.setRange(0, 1000)
            self.setValue(round(1000 * max(0.0, min(1.0, fraction))))

    def status_text(self) -> str:
        return self._text

    def busy(self) -> bool:
        return self._busy
