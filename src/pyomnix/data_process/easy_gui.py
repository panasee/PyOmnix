"""PyQt GUI for interactive data loading, visualization, and splitting.

This GUI ports the main ideas from the previous tkinter prototype into a
PyQt-based application, while keeping logic layered and testable. Heavy data
manipulation is delegated to small utilities (e.g., DataSplitter). Plotting is
now driven by Plotly (served via Dash) using a WebGL backend for high-volume
data; users obtain a Figure via create_plotly_figure and then traces are added
and updated directly.

Focus in this iteration:
- File/Folder manager in a tree view (in-memory project)
- Load CSV/TXT and HDF5 (with project metadata preservation)
- Select X/Y columns and plot with Plotly
- Split sweeps using DataSplitter (into new virtual files)
- Export selected to CSV/Excel/HDF5

Notes:
- Input files are read only. Renaming, deleting, and splitting affect memory only.
- Exports require a new filename and never overwrite an existing file.
- No changes are made to existing APIs like data_manipulator.py
- This module can be run as a standalone utility for convenience
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import pandas as pd
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtWidgets import (  # type: ignore[attr-defined]
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    QWebEngineView = None  # type: ignore[assignment]

matplotlib.use("QtAgg")

from typing import cast

import plotly.graph_objects as go
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..omnix_logger import get_logger
from .data_manipulator import DataManipulator
from .data_splitter import DataSplitter
from .dialog_directories import dialog_path, remember_directory

logger = get_logger(__name__)


def apply_dark_fusion(app: QApplication) -> None:
    """Apply Fusion style with a polished dark palette and concise stylesheet."""
    try:
        # Prefer Fusion for consistent cross-platform appearance
        QtWidgets.QApplication.setStyle("Fusion")

        # Base dark palette
        palette = QtGui.QPalette()
        base = QtGui.QColor(30, 30, 30)
        alt_base = QtGui.QColor(40, 40, 40)
        window = QtGui.QColor(24, 24, 24)
        text = QtGui.QColor(230, 230, 230)
        disabled_text = QtGui.QColor(127, 127, 127)
        highlight = QtGui.QColor(53, 132, 228)  # accent blue
        button = QtGui.QColor(45, 45, 45)
        mid = QtGui.QColor(58, 58, 58)

        palette.setColor(QtGui.QPalette.ColorRole.Window, window)
        palette.setColor(QtGui.QPalette.ColorRole.WindowText, text)
        palette.setColor(QtGui.QPalette.ColorRole.Base, base)
        palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, alt_base)
        palette.setColor(QtGui.QPalette.ColorRole.ToolTipBase, base)
        palette.setColor(QtGui.QPalette.ColorRole.ToolTipText, text)
        palette.setColor(QtGui.QPalette.ColorRole.Text, text)
        palette.setColor(QtGui.QPalette.ColorRole.PlaceholderText, disabled_text)
        palette.setColor(QtGui.QPalette.ColorRole.Button, button)
        palette.setColor(QtGui.QPalette.ColorRole.ButtonText, text)
        palette.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor(255, 84, 84))
        palette.setColor(QtGui.QPalette.ColorRole.Highlight, highlight)
        palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(255, 255, 255))
        palette.setColor(QtGui.QPalette.ColorRole.Link, highlight)
        palette.setColor(QtGui.QPalette.ColorRole.Mid, mid)

        app.setPalette(palette)

        # Modern, restrained stylesheet for key widgets
        app.setStyleSheet(
            """
            QToolTip { color: #e6e6e6; background: #2a2a2a; border: 1px solid #3c3c3c; }
            QGroupBox { border: 1px solid #3c3c3c; border-radius: 6px; margin-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #cccccc; }
            QTreeWidget { alternate-background-color: #282828; }
            QHeaderView::section { background: #2b2b2b; padding: 6px; border: 0; border-right: 1px solid #3a3a3a; }
            QLineEdit, QComboBox, QTextEdit { background: #2a2a2a; border: 1px solid #3c3c3c; border-radius: 4px; padding: 4px; }
            QPushButton { background: #2e2e2e; border: 1px solid #3c3c3c; border-radius: 6px; padding: 6px 10px; }
            QPushButton:hover { background: #353535; }
            QPushButton:pressed { background: #3b3b3b; }
            QSplitter::handle { background: #3a3a3a; }
            QScrollBar:vertical { background: #262626; width: 10px; margin: 0; }
            QScrollBar::handle:vertical { background: #3d3d3d; min-height: 24px; border-radius: 5px; }
            QScrollBar:horizontal { background: #262626; height: 10px; margin: 0; }
            QScrollBar::handle:horizontal { background: #3d3d3d; min-width: 24px; border-radius: 5px; }
            """
        )

        # Comfortable default font on Windows; fallback otherwise
        default_font = QtGui.QFont("Segoe UI", 10)
        app.setFont(default_font)
    except Exception:
        # Non-fatal if styling fails
        pass

@dataclass
class FileNode:
    name: str
    is_folder: bool = False
    parent_folder: str | None = None
    children: list[str] = field(default_factory=list)
    tree_item: QTreeWidgetItem | None = None
    data: pd.DataFrame | None = None
    modified_data: pd.DataFrame | None = None
    is_modified: bool = False
    plot_data: pd.DataFrame | None = None  # Temporary calculations, never used for data export.


class InMemoryProject:
    """Simple project tree in memory with helper operations."""

    def __init__(self) -> None:
        self.nodes: dict[str, FileNode] = {}
        self.root_items: list[str] = []

    def add_folder(self, name: str, parent_folder: str | None = None) -> FileNode:
        if name in self.nodes:
            raise ValueError(f"An item named {name!r} already exists")
        node = FileNode(name=name, is_folder=True, parent_folder=parent_folder)
        self.nodes[name] = node
        if parent_folder and parent_folder in self.nodes:
            self.nodes[parent_folder].children.append(name)
        else:
            self.root_items.append(name)
        return node

    def add_file(self, name: str, data: pd.DataFrame, parent_folder: str | None = None) -> FileNode:
        if name in self.nodes:
            raise ValueError(f"An item named {name!r} already exists")
        node = FileNode(name=name, is_folder=False, parent_folder=parent_folder, data=data)
        self.nodes[name] = node
        if parent_folder and parent_folder in self.nodes:
            self.nodes[parent_folder].children.append(name)
        else:
            self.root_items.append(name)
        return node

    def rename_item(self, name: str, new_name: str) -> None:
        if new_name in self.nodes:
            raise ValueError(f"An item named {new_name!r} already exists")
        node = self.nodes.pop(name)
        node.name = new_name
        self.nodes[new_name] = node
        siblings = (self.nodes[node.parent_folder].children
                    if node.parent_folder else self.root_items)
        siblings[siblings.index(name)] = new_name
        for child in node.children:
            self.nodes[child].parent_folder = new_name

    def get_current_data(self, name: str) -> pd.DataFrame | None:
        node = self.nodes.get(name)
        if not node or node.is_folder:
            return None
        return node.modified_data if node.modified_data is not None else node.data

    def update_data(self, name: str, df: pd.DataFrame) -> None:
        node = self.nodes.get(name)
        if node and not node.is_folder:
            node.modified_data = df
            node.is_modified = True
            node.plot_data = None

    def get_plot_data(self, name: str) -> pd.DataFrame | None:
        node = self.nodes.get(name)
        if node is not None and node.plot_data is not None:
            return node.plot_data
        return self.get_current_data(name)

    def delete_item(self, name: str) -> None:
        node = self.nodes.get(name)
        if not node:
            return
        if node.is_folder:
            for child in list(node.children):
                self.delete_item(child)
        else:
            node.data = None
            node.modified_data = None
            node.plot_data = None
        # unlink from parent
        if node.parent_folder and node.parent_folder in self.nodes:
            self.nodes[node.parent_folder].children = [
                c for c in self.nodes[node.parent_folder].children if c != name
            ]
        else:
            self.root_items = [r for r in self.root_items if r != name]
        del self.nodes[name]

    def get_files_recursive(self, name: str) -> list[str]:
        node = self.nodes.get(name)
        if not node:
            return []
        if node.is_folder:
            out: list[str] = []
            for c in node.children:
                out.extend(self.get_files_recursive(c))
            return out
        return [name]

    def get_item_path(self, name: str) -> str:
        parts: list[str] = []
        cur = name
        while cur:
            parts.append(cur)
            n = self.nodes.get(cur)
            if n and n.parent_folder:
                cur = n.parent_folder
            else:
                break
        return "/".join(reversed(parts))


class MatplotWidget(QWidget):
    """Matplotlib Figure embedded in a QWidget."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        layout.addWidget(self.toolbar)

    def clear(self) -> None:
        self.figure.clear()
        self.canvas.draw_idle()

    def plot(self, plotter) -> None:
        plotter(self.figure)
        self.canvas.draw_idle()


class PlotlyDashWidget(QWidget):
    """Plotly Dash embedded in a QWidget via QWebEngineView."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if QWebEngineView is None:
            raise ImportError(
                "PyQt6-WebEngine is required. Install with: pip install PyQt6-WebEngine"
            )
        self.view = QWebEngineView(self)  # type: ignore[operator]
        layout = QVBoxLayout(self)
        layout.addWidget(self.view)

    def load_dash(self, url: str) -> None:
        self.view.setUrl(QtCore.QUrl(url))


class SplitDialog(QDialog):
    """Dialog to configure sweep splitting."""

    def __init__(self, columns: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Split Sweeps")
        self.setModal(True)

        form = QFormLayout(self)
        self.combo_field = QComboBox(self)
        self.combo_field.addItems(columns)
        form.addRow("Field column:", self.combo_field)

        self.combo_param = QComboBox(self)
        self.combo_param.addItem("None")
        self.combo_param.addItems(columns)
        form.addRow("Parameter column (optional):", self.combo_param)

        self.abbrev_edit = QLineEdit(self)
        form.addRow("Parameter abbrev (e.g., T, G):", self.abbrev_edit)

        self.min_points = QSpinBox(self)
        self.min_points.setRange(2, 10_000)
        self.min_points.setValue(10)
        form.addRow("Minimum points per sweep:", self.min_points)

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def values(self) -> tuple[str, str | None, str, int]:
        param = self.combo_param.currentText()
        return (
            self.combo_field.currentText(),
            None if param == "None" else param,
            self.abbrev_edit.text().strip(),
            int(self.min_points.value()),
        )


class EasyDataWindow(QMainWindow):
    """Main window for the PyQt-based data tool."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PyOmnix - Data Tool (PyQt)")
        self.resize(1400, 900)

        self.project = InMemoryProject()
        self.source_paths: set[Path] = set()
        self.splitter = DataSplitter()

        # Central layout: left tree, right plot panel
        central = QWidget(self)
        self.setCentralWidget(central)

        hsplit = QSplitter(QtCore.Qt.Orientation.Horizontal, central)
        left_panel = QWidget(hsplit)
        right_panel = QWidget(hsplit)
        hsplit.addWidget(left_panel)
        hsplit.addWidget(right_panel)
        hsplit.setStretchFactor(0, 0)
        hsplit.setStretchFactor(1, 1)
        try:
            hsplit.setHandleWidth(8)
            hsplit.setSizes([420, 980])
        except Exception:
            pass

        main_layout = QHBoxLayout(central)
        main_layout.addWidget(hsplit)

        # Left: controls and tree
        left_layout = QVBoxLayout(left_panel)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.btn_new_folder = QPushButton("New Folder")
        self.btn_add_files = QPushButton("Add Files")
        self.btn_import = QPushButton("Import Project")
        # Icons, tooltips, cursors
        try:
            style = self.style()
            if style is not None:
                self.btn_new_folder.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_FileDialogNewFolder))
                self.btn_add_files.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DirOpenIcon))
                self.btn_import.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_ArrowDown))
        except Exception:
            pass
        self.btn_new_folder.setToolTip("Create a new in-memory folder")
        self.btn_add_files.setToolTip("Load CSV/TXT or HDF5 files")
        self.btn_import.setToolTip("Import a saved HDF5 project")
        pointing = QtCore.Qt.CursorShape.PointingHandCursor
        for b in (self.btn_new_folder, self.btn_add_files, self.btn_import):
            try:
                b.setCursor(QtGui.QCursor(pointing))
            except Exception:
                pass
        toolbar.addWidget(self.btn_new_folder)
        toolbar.addWidget(self.btn_add_files)
        toolbar.addWidget(self.btn_import)
        left_layout.addLayout(toolbar)
        separator_form = QFormLayout()
        self.import_separator = QComboBox()
        self.import_separator.setEditable(True)
        self.import_separator.addItems(["Auto", ",", ";", r"\t", "|", r"\s+", "2+ spaces"])
        self.import_separator.setToolTip(
            r"Choose a delimiter or type one character. Use \t for tabs or \s+ for whitespace."
        )
        separator_form.addRow("Text file separator:", self.import_separator)
        left_layout.addLayout(separator_form)

        self.tree = QTreeWidget(left_panel)
        self.tree.setHeaderLabels(["Name", "Type", "Status", "Size"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setAnimated(True)
        self.tree.setAllColumnsShowFocus(True)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        try:
            header = self.tree.header()
            if header is not None:
                header.setStretchLastSection(False)
                header.setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
                header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
                for col in (1, 2, 3):
                    header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        except Exception:
            pass
        try:
            self.tree.setSortingEnabled(True)
            self.tree.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        except Exception:
            pass
        left_layout.addWidget(self.tree, 1)

        # Plot controls
        plot_group = QGroupBox("Plot Controls", left_panel)
        form = QFormLayout(plot_group)
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self.combo_x = QComboBox(plot_group)
        self.combo_y = QComboBox(plot_group)
        form.addRow("X Axis:", self.combo_x)
        form.addRow("Y Axis:", self.combo_y)
        left_layout.addWidget(plot_group)

        # Operations
        ops_group = QGroupBox("Operations", left_panel)
        ops_layout = QHBoxLayout(ops_group)
        ops_layout.setSpacing(8)
        self.btn_plot = QPushButton("Plot (Static)")
        self.btn_split = QPushButton("Split Sweeps")
        self.btn_export = QPushButton("Export")
        self.btn_calculate = QPushButton("Calculate")
        for b, tip in (
            (self.btn_plot, "Open a static figure editor using selected data and X/Y columns"),
            (self.btn_split, "Detect and split multi-sweep files"),
            (self.btn_export, "Export selected files/folders"),
            (self.btn_calculate, "Calculate temporary columns for plotting only"),
        ):
            b.setToolTip(tip)
            try:
                b.setCursor(QtGui.QCursor(pointing))
            except Exception:
                pass
        ops_layout.addWidget(self.btn_plot)
        ops_layout.addWidget(self.btn_split)
        ops_layout.addWidget(self.btn_export)
        left_layout.addWidget(ops_group)
        left_layout.addWidget(self.btn_calculate)

        # Debug log
        self.log_text = QTextEdit(left_panel)
        self.log_text.setReadOnly(True)
        left_layout.addWidget(self.log_text, 1)

        # Margins and spacing tweaks (applied after right_layout is created below)

        # Right: plot widget
        right_layout = QVBoxLayout(right_panel)
        # Switch to Plotly Dash embed
        self.plot_widget = PlotlyDashWidget(right_panel)
        right_layout.addWidget(self.plot_widget, 1)
        self.fig = DataManipulator.create_plotly_figure(
            1,
            1,
            pixel_height=700,
            pixel_width=900,
        )

        # Create DataManipulator and Dash app for the figure, then load in web view
        self.dm = DataManipulator(1)
        # Leave the measurement server's preferred port available.
        self.dm.create_dash(self.fig, port=0, browser_open=False)
        self._schedule_dash_load()

        # Connections
        self.btn_new_folder.clicked.connect(self.create_folder)
        self.btn_add_files.clicked.connect(self.add_files)
        self.btn_import.clicked.connect(self.import_project)
        self.btn_plot.clicked.connect(self.open_static_plot)
        self.btn_split.clicked.connect(self.split_sweeps)
        self.btn_export.clicked.connect(self.export_selected)
        self.btn_calculate.clicked.connect(self.calculate_plot_column)
        self.tree.itemSelectionChanged.connect(self.on_selection_changed)
        self.combo_x.currentIndexChanged.connect(self.plot_data)
        self.combo_y.currentIndexChanged.connect(self.plot_data)
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.show_context_menu)

        # Apply margins and spacing after all layouts exist
        try:
            for lay in (left_layout, right_layout, main_layout):
                lay.setContentsMargins(10, 10, 10, 10)
                lay.setSpacing(10)
        except Exception:
            pass

        # Status bar hint
        sb = None
        try:
            sb = self.statusBar()
        except Exception:
            sb = None
        if sb is not None:
            sb.showMessage("Ready", 2000)
        self._log("Initialized PyQt GUI")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # type: ignore[override]
        try:
            if getattr(self, "dm", None) is not None:
                self.dm.stop_dash()
        except TimeoutError as exc:
            self._log(str(exc), log_type="error")
            event.ignore()
            return
        super().closeEvent(event)

    # ------------------------------- UI helpers -------------------------------
    def _log(self, msg: str, log_type: str = "info") -> None:
        if log_type == "info":
            logger.info(msg)
        elif log_type == "error":
            logger.error(msg)
        elif log_type == "warning":
            logger.warning(msg)
        elif log_type == "debug":
            logger.debug(msg)
        else:
            raise ValueError(f"Invalid log type: {log_type}")
        self.log_text.append(msg)
        self.log_text.ensureCursorVisible()

    def _selected_items(self) -> list[QTreeWidgetItem]:
        return list(self.tree.selectedItems())

    def _item_name(self, item: QTreeWidgetItem) -> str | None:
        # Reverse-lookup by tree_item
        for name, node in self.project.nodes.items():
            if node.tree_item is item:
                return name
        return None

    def _update_axis_combos_from_name(self, name: str) -> None:
        df = self.project.get_plot_data(name)
        if df is None:
            return
        cols = list(map(str, df.columns))
        self.combo_x.clear()
        self.combo_x.addItems(cols)
        self.combo_y.clear()
        self.combo_y.addItems(cols)
        if cols:
            self.combo_x.setCurrentIndex(0)
        if len(cols) > 1:
            self.combo_y.setCurrentIndex(1)

    # ------------------------------ Tree actions ------------------------------
    def create_folder(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "New Folder", "Folder name:")
        if not ok:
            return
        name = name.strip()
        if not name:
            QMessageBox.warning(self, "Error", "Folder name cannot be empty")
            return
        if name in self.project.nodes:
            QMessageBox.warning(self, "Error", "An item with this name exists")
            return

        parent_item = self.tree.currentItem()
        parent_name = self._item_name(parent_item) if parent_item else None
        if parent_name and not self.project.nodes[parent_name].is_folder:
            parent_name = None
            parent_item = None

        node = self.project.add_folder(name, parent_name)
        item = QTreeWidgetItem([name, "Folder", "-", "-"])
        node.tree_item = item
        if parent_item:
            parent_item.addChild(item)
            parent_item.setExpanded(True)
        else:
            self.tree.addTopLevelItem(item)
        self._log(f"Created folder: {name}")

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select data files",
            dialog_path("data_import"),
            "Data files (*.txt *.csv *.dat *.tsv);;HDF5 files (*.h5 *.hdf5);;All files (*.*)",
        )
        if not paths:
            return
        remember_directory("data_import", Path(paths[0]).parent)
        parent_item = self.tree.currentItem()
        parent_name = self._item_name(parent_item) if parent_item else None
        if parent_name and not self.project.nodes[parent_name].is_folder:
            parent_name = None
            parent_item = None

        for p in paths:
            try:
                path = Path(p)
                if path.suffix.lower() in {".h5", ".hdf5"}:
                    self._import_hdf5(path, parent_name, parent_item)
                else:
                    choice = self.import_separator.currentText()
                    separator = {r"\t": "\t", "Auto": None, "2+ spaces": " {2,}"}.get(choice, choice)
                    df = self._load_text_file(path, separator=separator)
                    if df is not None:
                        node = self.project.add_file(path.name, df, parent_name)
                        item = QTreeWidgetItem([path.name, "File", "Original", f"{len(df):,} rows"])
                        node.tree_item = item
                        if parent_item:
                            parent_item.addChild(item)
                            parent_item.setExpanded(True)
                        else:
                            self.tree.addTopLevelItem(item)
                        self._log(f"Loaded: {path.name} ({len(df)} rows, {len(df.columns)} cols)")
            except Exception as e:
                self._log(f"Error loading {Path(p).name}: {e}")

    def import_project(self) -> None:
        p, _ = QFileDialog.getOpenFileName(
            self,
            "Import Project",
            dialog_path("project_import"),
            "Project files (*.h5 *.hdf5);;All files (*.*)",
        )
        if not p:
            return
        if self.tree.topLevelItemCount() > 0:
            if (
                QMessageBox.question(self, "Import Project", "Replace current project?")
                != QMessageBox.StandardButton.Yes
            ):
                return
        remember_directory("project_import", Path(p).parent)
        self._import_hdf5(Path(p), None, None, replace=True)

    def show_context_menu(self, pos: QtCore.QPoint) -> None:
        item = self.tree.itemAt(pos)
        menu = QMenu(self)
        act_rename = menu.addAction("Rename")
        act_delete = menu.addAction("Delete")
        viewport = self.tree.viewport()
        pos_global = viewport.mapToGlobal(pos) if viewport is not None else QtGui.QCursor.pos()
        act = menu.exec(pos_global)
        if act is act_rename and item:
            self._rename_item(item)
        elif act is act_delete and item:
            self._delete_items([item])

    def _rename_item(self, item: QTreeWidgetItem) -> None:
        name = self._item_name(item)
        if not name:
            return
        new_name, ok = QtWidgets.QInputDialog.getText(self, "Rename", "New name:", text=name)
        if not ok:
            return
        new_name = new_name.strip()
        if not new_name or new_name == name:
            return
        if new_name in self.project.nodes:
            QMessageBox.warning(self, "Error", "An item with this name exists")
            return
        self.project.rename_item(name, new_name)
        item.setText(0, new_name)
        self._log(f"Renamed '{name}' -> '{new_name}'")

    def _delete_items(self, items: list[QTreeWidgetItem]) -> None:
        if not items:
            return
        if len(items) == 1:
            prompt = f"Delete '{items[0].text(0)}'?"
        else:
            prompt = f"Delete {len(items)} items?"
        if QMessageBox.question(self, "Confirm Delete", prompt) != QMessageBox.StandardButton.Yes:
            return
        for it in items:
            name = self._item_name(it)
            if not name:
                continue
            self.project.delete_item(name)
            parent = it.parent()
            if parent:
                parent.removeChild(it)
            else:
                idx = self.tree.indexOfTopLevelItem(it)
                self.tree.takeTopLevelItem(idx)
        self._log("Deleted item(s)")

    # ------------------------------ Plot & update -----------------------------
    def calculate_plot_column(self) -> None:
        from .column_calculator import ColumnCalculatorDialog

        names = []
        for item in self._selected_items():
            name = self._item_name(item)
            if name:
                names.extend(self.project.get_files_recursive(name))
        names = list(dict.fromkeys(names))
        if not names:
            QMessageBox.information(self, "Calculate", "Select files or folders first.")
            return
        datasets = []
        for name in names:
            frame = self.project.get_plot_data(name)
            if frame is None:
                QMessageBox.warning(self, "Calculate", f"{name}: no data available")
                return
            datasets.append((name, frame))
        dialog = ColumnCalculatorDialog(datasets, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        # All files have been validated. Original/export data remain untouched.
        for name, frame in dialog.results.items():
            node = self.project.nodes[name]
            node.plot_data = frame
            if node.tree_item is not None:
                node.tree_item.setText(2, "Plot calculations")
        x = self.combo_x.currentText()
        with QtCore.QSignalBlocker(self.combo_x), QtCore.QSignalBlocker(self.combo_y):
            self._update_axis_combos_from_name(names[0])
            if self.combo_x.findText(x) >= 0:
                self.combo_x.setCurrentText(x)
            self.combo_y.setCurrentText(dialog.output_name)
        self.plot_data()

    def open_static_plot(self) -> None:
        from .static_plot_gui import StaticPlotWindow

        names = []
        for item in self._selected_items():
            name = self._item_name(item)
            if name:
                names.extend(self.project.get_files_recursive(name))
        names = list(dict.fromkeys(names))
        x, y = self.combo_x.currentText(), self.combo_y.currentText()
        if not names or not x or not y:
            QMessageBox.information(self, "Static plot", "Select files and X/Y columns first.")
            return
        datasets = []
        for name in names:
            data = self.project.get_plot_data(name)
            if data is None or x not in data.columns or y not in data.columns:
                QMessageBox.warning(self, "Static plot", f"{name}: missing data or selected columns")
                return
            datasets.append((name, data))
        try:
            window = StaticPlotWindow(datasets, x, y, self.source_paths, parent=self)
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Static plot", str(exc))
            return
        if window.apply_preview():
            window.show()
        else:
            window.close()

    def on_selection_changed(self) -> None:
        items = self._selected_items()
        if not items:
            self.plot_data()
            return
        # prefer first file to populate axes
        for it in items:
            name = self._item_name(it)
            if name and not self.project.nodes[name].is_folder:
                self._update_axis_combos_from_name(name)
                break
        self.plot_data()

    def plot_data(self) -> None:
        items = self._selected_items()
        if not items:
            # Clear plot: empty all existing traces on the current figure
            if getattr(self, "fig", None) is not None:
                try:
                    fig = cast(go.Figure, self.fig)
                    if len(fig.data) > 0:
                        for tr in fig.data:
                            # Only scatter-like traces are managed here
                            if hasattr(tr, "x") and hasattr(tr, "y"):
                                tr.x = []
                                tr.y = []
                except Exception:
                    pass
            return
        x_col = self.combo_x.currentText()
        y_col = self.combo_y.currentText()
        if not x_col or not y_col:
            return

        files: list[str] = []
        for it in items:
            name = self._item_name(it)
            if name:
                files.extend(self.project.get_files_recursive(name))
        files = list(dict.fromkeys(files))  # stable unique

        # Prepare data and update Plotly traces on the figure directly
        valid = []
        for idx, fname in enumerate(files):
            df = self.project.get_plot_data(fname)
            if df is None or x_col not in df.columns or y_col not in df.columns:
                continue
            valid.append((idx, fname, df[x_col], df[y_col]))

        if getattr(self, "fig", None) is not None:
            # update axis labels and ensure enough traces
            fig = cast(go.Figure, self.fig)
            try:
                fig.update_xaxes(title_text=x_col, row=1, col=1)
                fig.update_yaxes(title_text=y_col, row=1, col=1)
                fig.data = fig.data[:len(valid)]
                existing = len(fig.data)
                needed = len(valid)
                for _ in range(max(0, needed - existing)):
                    # Use SVG Scatter for cross-GPU stability inside QWebEngineView
                    # (Scattergl WebGL can crash Qt6WebEngineCore on some Windows GPU drivers).
                    fig.add_trace(
                        go.Scatter(x=[], y=[], mode="lines+markers"), row=1, col=1
                    )
                # set names
                for i, (_, fname, _, _) in enumerate(valid):
                    try:
                        cast(go.Scatter, fig.data[i]).name = fname
                    except Exception:
                        pass
            except Exception:
                pass

            # Push data directly to traces
            for i, (_, _, x_series, y_series) in enumerate(valid):
                try:
                    x_vals = getattr(x_series, "to_numpy", lambda: x_series)()
                    y_vals = getattr(y_series, "to_numpy", lambda: y_series)()
                    tr = cast(go.Scatter, fig.data[i])
                    tr.x = x_vals
                    tr.y = y_vals
                except Exception:
                    pass

        self._log(f"Plotted {len(valid)} file(s): {x_col} vs {y_col}")

    # ------------------------------- Dash utils -------------------------------
    def _schedule_dash_load(self) -> None:
        url = self.dm.get_dash_url()
        if url is None:
            raise RuntimeError("EasyData Dash server has no listening address")
        self.plot_widget.load_dash(url)

    # --------------------------------- Split ---------------------------------
    def split_sweeps(self) -> None:
        items = self._selected_items()
        if not items:
            QMessageBox.information(self, "No selection", "Select at least one file/folder.")
            return

        # Use columns from first selected file
        first_name: str | None = None
        for it in items:
            n = self._item_name(it)
            if n and not self.project.nodes[n].is_folder:
                first_name = n
                break
        if not first_name:
            QMessageBox.information(self, "No files", "Please select at least one file.")
            return
        df0 = self.project.get_current_data(first_name)
        if df0 is None:
            return
        dlg = SplitDialog(columns=[str(c) for c in df0.columns], parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        field_col, param_col, param_abbrev, min_points = dlg.values()

        total_created = 0
        for it in items:
            name = self._item_name(it)
            if not name:
                continue
            for fname in self.project.get_files_recursive(name):
                df = self.project.get_current_data(fname)
                if df is None or field_col not in df.columns:
                    continue
                # Detect and split
                segs = self.splitter.detect_sweep_segments(df, field_col, min_points=min_points)
                parts = self.splitter.split_dataframe_by_segments(df, segs)
                if len(parts) <= 1:
                    continue

                # Determine naming
                base = Path(fname).stem
                ext = Path(fname).suffix.lstrip(".")
                param_val: float | None = None
                if param_col and param_col in df.columns:
                    param_val = self.splitter.estimate_param_value(df[param_col])

                # Insert new files alongside original
                parent_folder = self.project.nodes[fname].parent_folder
                parent_item = self.project.nodes[parent_folder].tree_item if parent_folder else None
                for i, (seg, part_df) in enumerate(zip(segs, parts, strict=False), start=1):
                    out_name = self.splitter.create_sweep_filenames(
                        base,
                        index=i,
                        direction=seg.direction,
                        original_ext=ext if ext else None,
                        param_label=(param_abbrev or param_col) if param_col else None,
                        param_value=param_val,
                    )
                    if out_name in self.project.nodes:
                        QMessageBox.warning(self, "Name conflict", f"An item named {out_name!r} already exists")
                        return
                    node = self.project.add_file(out_name, part_df, parent_folder)
                    item = QTreeWidgetItem([out_name, "File", "Original", f"{len(part_df):,} rows"])
                    node.tree_item = item
                    if parent_item:
                        parent_item.addChild(item)
                        parent_item.setExpanded(True)
                    else:
                        self.tree.addTopLevelItem(item)
                    total_created += 1

        if total_created:
            self._log(f"Created {total_created} sweep file(s)")
            self.plot_data()
        else:
            QMessageBox.information(self, "No sweeps found", "No multi-sweep files detected.")

    # --------------------------------- Export --------------------------------
    def export_selected(self) -> None:
        items = self._selected_items()
        if not items:
            QMessageBox.information(self, "No selection", "Select files or folders to export.")
            return
        files: list[str] = []
        for it in items:
            name = self._item_name(it)
            if name:
                files.extend(self.project.get_files_recursive(name))
        files = list(dict.fromkeys(files))
        if not files:
            return

        menu = QMenu(self)
        act_csv = menu.addAction("Export CSV/Text")
        act_excel = menu.addAction("Export Excel (X/Y only)")
        act_hdf5 = menu.addAction("Export Project (HDF5)")
        pos_global = QtGui.QCursor.pos()
        act = menu.exec(pos_global)
        if act is act_csv:
            self._export_csv(files)
        elif act is act_excel:
            self._export_excel(files)
        elif act is act_hdf5:
            self._export_hdf5(files)

    # --------------------------------- IO impl -------------------------------
    @staticmethod
    def _detect_data_structure(
        file_path: str | Path, max_check_rows: int = 10, *, separator: str | None = None
    ) -> tuple[list[str] | None, int | None, str | None]:
        """Detect the structure of the data file more precisely."""
        if separator not in (None, r"\s+", " {2,}") and (
            len(separator) != 1 or separator in "\r\n\0"
        ):
            raise ValueError(r"Use one delimiter character, \t, or \s+")

        def split_line(line, delimiter):
            if delimiter == r"\s+":
                return line.split()
            if delimiter == " {2,}":
                return re.split(delimiter, line)
            return next(csv.reader([line], delimiter=delimiter))

        try:
            with open(file_path, encoding="utf-8") as f:
                lines = [f.readline().strip() for _ in range(max_check_rows)]

            # Find the line that looks like column headers
            header_line = None
            header_row_idx = None

            for i, line in enumerate(lines):
                if not line:
                    continue

                # Use the same separator for header and data detection.
                candidate = separator or ("," if "," in line else ("\t" if "\t" in line else r"\s+"))
                if separator is None and candidate == r"\s+":
                    # Choose wider field gaps only when a data row distinguishes
                    # them from ordinary whitespace (e.g. the space in "4:15 pm").
                    fields = split_line(line, " {2,}")
                    if len(fields) > 1 and any(
                        len(split_line(row, " {2,}")) == len(fields)
                        and len(row.split()) > len(fields) for row in lines[i + 1:] if row
                    ):
                        candidate = " {2,}"
                parts = split_line(line, candidate)

                # Skip lines that look like timestamps or metadata
                if any(
                    keyword in line.lower()
                    for keyword in ["am", "pm", "frequency", "stop at", "hz", "db/oct"]
                ):
                    continue

                # Look for lines with typical column names
                valid_column_indicators = [
                    "outputv",
                    "time",
                    "temp",
                    "volt",
                    "current",
                    "b",
                    "t1",
                    "t2",
                    "i",
                    "x1",
                    "angle",
                    "hall",
                    "gate",
                    "leak",
                    "source",
                    "sense",
                ]

                # Count how many parts look like column names
                valid_parts = 0
                for part in parts:
                    part_lower = part.lower().strip()
                    if any(indicator in part_lower for indicator in valid_column_indicators):
                        valid_parts += 1
                    elif len(part_lower) <= 10 and (
                        part_lower.isalpha()
                        or (
                            any(c.isalpha() for c in part_lower)
                            and any(c.isdigit() for c in part_lower)
                        )
                    ):
                        valid_parts += 1

                # If most parts look like column names, this is probably the header
                if valid_parts >= len(parts) * 0.7 and len(parts) > 1:
                    header_line = parts
                    header_row_idx = i
                    separator = candidate
                    break

            if header_line is None or header_row_idx is None:
                return None, None, None

            # Clean the column names
            clean_columns = [col.strip() for col in header_line if col.strip()]

            # Find where the actual data starts (skip any repeated headers)
            data_start = header_row_idx + 1
            while data_start < len(lines):
                line = lines[data_start]
                if not line:
                    data_start += 1
                    continue

                parts = split_line(line, separator)

                # Check if this line looks like a header repetition
                if len(parts) == len(clean_columns):
                    # If most parts match our column names, skip this line
                    matches = sum(
                        1
                        for i, part in enumerate(parts)
                        if i < len(clean_columns)
                        and part.strip().lower() == clean_columns[i].lower()
                    )
                    if matches >= len(clean_columns) * 0.8:
                        data_start += 1
                        continue

                # Check if this looks like data (contains numbers)
                numeric_count = 0
                for part in parts:
                    try:
                        float(part)
                        numeric_count += 1
                    except:
                        pass

                if numeric_count >= len(parts) * 0.5:  # At least half are numbers
                    break

                data_start += 1

            if data_start == len(lines):
                raise ValueError("No numeric data found in the first 10 lines")
            return clean_columns, data_start, separator

        except Exception as e:
            raise ValueError(f"Failed to detect data structure: {e}") from e

    def _load_text_file(self, path: str | Path, if_check: bool = True, *,
                        separator: str | None = None) -> pd.DataFrame | None:
        self.source_paths.add(Path(path).resolve())
        try:
            if if_check:
                detected_columns, data_start_row, separator = self._detect_data_structure(path, separator=separator)
                msg = f"Detected columns: {detected_columns}, data start row: {data_start_row}, separator: {separator}"
                logger.info(msg)
                self._log(msg)
                if detected_columns and data_start_row is not None:
                    df = pd.read_csv(
                        path, sep=separator, header=None, skiprows=data_start_row, encoding="utf-8",
                        engine="python" if separator == " {2,}" else None,
                    )
                    if len(detected_columns) != len(df.columns):
                        raise ValueError("Header and data column counts do not match")
                    if len(set(detected_columns)) != len(detected_columns):
                        raise ValueError("Duplicate column names are not supported")
                    df.columns = detected_columns
                else:
                    msg = f"Failed to load {path}: No data structure detected"
                    self._log(msg)
                    return None
            else:
                df = pd.read_csv(path, sep=separator, engine="python", encoding="utf-8")

            df = df.dropna(axis=1, how="all").dropna(how="all")
            df.columns = [str(c).strip() for c in df.columns]
            # best-effort numeric conversion
            for c in df.columns:
                if df[c].dtype == object:
                    try:
                        df[c] = pd.to_numeric(df[c], errors="raise")
                    except (ValueError, TypeError):
                        pass
            return df
        except Exception as e:
            msg = f"Failed to load {path}: {e}"
            self._log(msg, log_type="error")
            return None

    def _reserve_export(self, path: str | Path) -> Path:
        """Exports are new files only; source paths remain protected for this session."""
        target = Path(path).resolve()
        if ":" in target.name:
            raise ValueError("Export filename must not name an alternate data stream")
        if target in self.source_paths:
            raise ValueError("Cannot export to an input file. Choose a new filename.")
        # Exclusive creation also rejects hard links and existing output files.
        with target.open("xb"):
            pass
        return target

    def _export_csv(self, files: list[str]) -> None:
        if len(files) == 1:
            p, _ = QFileDialog.getSaveFileName(
                self, "Save CSV", dialog_path("data_export", Path(files[0]).name + ".csv"),
                "CSV files (*.csv)"
            )
            if not p:
                return
            df = self.project.get_current_data(files[0])
            if df is not None:
                try:
                    target = self._reserve_export(p)
                    df.to_csv(target, index=False)
                except (OSError, ValueError) as exc:
                    QMessageBox.critical(self, "Export Error", str(exc))
                    return
                remember_directory("data_export", target.parent)
                self._log(f"Exported: {Path(p).name}")
            return
        # multiple
        directory = QFileDialog.getExistingDirectory(
            self, "Select export directory", dialog_path("data_export")
        )
        if not directory:
            return
        out_dir = Path(directory)
        for name in files:
            df = self.project.get_current_data(name)
            if df is not None:
                try:
                    filename = f"{name}.csv"
                    if Path(filename).name != filename:
                        raise ValueError("Export name must not contain a directory path")
                    target = self._reserve_export(out_dir / filename)
                    df.to_csv(target, index=False, encoding="utf-8")
                except (OSError, ValueError) as exc:
                    QMessageBox.critical(self, "Export Error", str(exc))
                    return
        remember_directory("data_export", out_dir)
        self._log(f"Exported {len(files)} files to {out_dir}")

    def _export_excel(self, files: list[str]) -> None:
        x_col = self.combo_x.currentText()
        y_col = self.combo_y.currentText()
        if not x_col or not y_col:
            QMessageBox.warning(self, "Select columns", "Please select X and Y columns first.")
            return
        for name in files:
            node = self.project.nodes[name]
            data = self.project.get_current_data(name)
            if node.plot_data is not None and data is not None and (
                x_col not in data.columns or y_col not in data.columns
            ):
                QMessageBox.warning(
                    self, "Plot-only columns",
                    "Calculated columns are for plotting only. Select original X/Y columns to export data.",
                )
                return
        p, _ = QFileDialog.getSaveFileName(
            self, "Save Excel", dialog_path("data_export", "combined.xlsx"), "Excel files (*.xlsx)"
        )
        if not p:
            return
        try:
            col_frames: list[pd.DataFrame] = []
            for name in files:
                df = self.project.get_current_data(name)
                if df is None or x_col not in df.columns or y_col not in df.columns:
                    continue
                col_frames.append(
                    pd.DataFrame({f"{name}_{x_col}": df[x_col], f"{name}_{y_col}": df[y_col]})
                )
            if not col_frames:
                QMessageBox.information(self, "No data", "No valid data to export.")
                return
            combined = pd.concat(col_frames, axis=1)
            p = str(self._reserve_export(p))
            with pd.ExcelWriter(p, engine="openpyxl", mode="w") as writer:
                combined.to_excel(writer, sheet_name="Combined_Data", index=False)
            remember_directory("data_export", Path(p).parent)
            self._log(f"Exported Excel: {Path(p).name}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def _export_hdf5(self, files: list[str]) -> None:
        p, _ = QFileDialog.getSaveFileName(
            self, "Export Project", dialog_path("data_export", "project.h5"), "HDF5 files (*.h5)"
        )
        if not p:
            return
        try:
            import importlib

            importlib.import_module("tables")  # Check before creating output.
            p = str(self._reserve_export(p))
            store = pd.HDFStore(p, mode="w")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to create HDF5: {e}")
            return
        with store:
            # Build metadata with order and hierarchy
            all_items = set(files)
            # include parent folders
            for name in list(files):
                node = self.project.nodes.get(name)
                if node and node.parent_folder:
                    parent = node.parent_folder
                    while parent and parent not in all_items:
                        all_items.add(parent)
                        parent_node = self.project.nodes.get(parent)
                        parent = (
                            parent_node.parent_folder
                            if parent_node and parent_node.parent_folder
                            else None
                        )

            ordered: list[str] = []

            def traverse(parent: QTreeWidgetItem | None) -> None:
                children = (
                    [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
                    if parent is None
                    else [parent.child(i) for i in range(parent.childCount())]
                )
                for it in children:
                    name = self._item_name(it) if it is not None else None
                    if name and name in all_items:
                        ordered.append(name)
                    traverse(it)

            traverse(None)
            order_map = {n: i for i, n in enumerate(ordered)}

            data_keys = {name: f"/data/item_{i}" for i, name in enumerate(files)}
            meta_rows = []
            for name in all_items:
                node = self.project.nodes.get(name)
                if not node:
                    continue
                meta_rows.append(
                    {
                        "data_key": data_keys.get(name, ""),
                        "name": node.name,
                        "is_folder": node.is_folder,
                        "parent_folder": node.parent_folder or "",
                        "path": self.project.get_item_path(name),
                        "order": order_map.get(name, 1_000_000),
                    }
                )
            meta_df = pd.DataFrame(meta_rows).sort_values("order")
            store.put("__metadata__", meta_df, format="table")

            for name in files:
                df = self.project.get_current_data(name)
                if df is None:
                    continue
                key = data_keys[name]
                store.put(key, df, format="table")
        remember_directory("data_export", Path(p).parent)
        self._log(f"Exported HDF5: {Path(p).name}")

    def _import_hdf5(
        self, path: Path, target_folder: str | None, parent_item: QTreeWidgetItem | None,
        *, replace: bool = False,
    ) -> None:
        self.source_paths.add(path.resolve())
        staged = InMemoryProject()
        try:
            # Read and validate everything before touching the current project or tree.
            with pd.HDFStore(str(path), mode="r") as store:
                if "/__metadata__" in store.keys():
                    meta = store.get("/__metadata__")
                    meta = meta.assign(depth=meta["path"].astype(str).str.count("/"))
                    meta = meta.sort_values(["depth", "order"] if "order" in meta else ["depth"])
                    for _, row in meta.iterrows():
                        name = str(row["name"])
                        parent = str(row.get("parent_folder", "") or "") or None
                        if parent and (parent not in staged.nodes or not staged.nodes[parent].is_folder):
                            raise ValueError(f"Invalid parent folder: {parent}")
                        if bool(row["is_folder"]):
                            staged.add_folder(name, parent)
                        else:
                            # Older exports encode paths instead of storing explicit keys.
                            legacy = str(row["path"]).replace("\\", "/").replace("/", "__").replace(".", "_").replace(" ", "_")
                            key = str(row["data_key"]) if "data_key" in meta else f"/data/{legacy}"
                            staged.add_file(name, store.get(key), parent)
                else:
                    staged.add_folder(path.stem)
                    for key in store.keys():
                        if not key.startswith("/_"):
                            staged.add_file(key.strip("/"), store.get(key), path.stem)
            conflicts = set(staged.nodes) & set(self.project.nodes) if not replace else set()
            if conflicts:
                raise ValueError(f"Names already in project: {sorted(conflicts)}")
            # Build detached items before committing the validated project.
            for node in staged.nodes.values():
                node.tree_item = QTreeWidgetItem([
                    node.name, "Folder" if node.is_folder else "File",
                    "-" if node.is_folder else "Original",
                    "-" if node.is_folder else f"{len(node.data):,} rows",
                ])
                if node.parent_folder:
                    staged.nodes[node.parent_folder].tree_item.addChild(node.tree_item)
            blocker = QtCore.QSignalBlocker(self.tree)
            if replace:
                self.tree.clear()
                self.project = InMemoryProject()
            for name in staged.root_items:
                node = staged.nodes[name]
                node.parent_folder = target_folder
                if parent_item is not None:
                    parent_item.addChild(node.tree_item)
                    self.project.nodes[target_folder].children.append(name)
                else:
                    self.tree.addTopLevelItem(node.tree_item)
                    self.project.root_items.append(name)
            self.project.nodes.update(staged.nodes)
            del blocker
            self.plot_data()
            self._log(f"Loaded HDF5 project: {path.name}")
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
            QMessageBox.critical(self, "Import Error", str(exc))


def gui_easy_data() -> None:
    """
    GUI for easy data manipulation
    """
    # High-DPI and modern style before app creation
    try:
        # PyQt6 keeps attributes under Qt.ApplicationAttribute
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_EnableHighDpiScaling)  # type: ignore[attr-defined]
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)  # type: ignore[attr-defined]
    except Exception:
        pass
    app = cast(QApplication, QApplication.instance() or QApplication(sys.argv))  # type: ignore[call-arg]
    # Apply dark Fusion theme once
    try:
        apply_dark_fusion(app)
    except Exception:
        pass
    w = EasyDataWindow()
    w.show()
    # Avoid sys.exit in interactive environments (e.g., Jupyter) to prevent
    # terminating the hosting kernel/process. Just run the event loop.
    app.exec()


if __name__ == "__main__":  # pragma: no cover
    gui_easy_data()
