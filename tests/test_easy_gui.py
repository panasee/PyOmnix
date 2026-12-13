"""Regression checks for in-memory editing and read-only input handling."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PyQt6.QtWidgets import QApplication, QWidget

from pyomnix.data_process import easy_gui as gui
from pyomnix.data_process import dialog_directories as directories


@pytest.fixture(autouse=True)
def isolated_directory_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(directories, "_settings", lambda: gui.QtCore.QSettings(
        str(tmp_path / "settings.ini"), gui.QtCore.QSettings.Format.IniFormat
    ))


@pytest.fixture
def window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "PlotlyDashWidget", QWidget)
    monkeypatch.setattr(gui.DataManipulator, "create_dash", lambda *a, **k: None)
    monkeypatch.setattr(gui.EasyDataWindow, "_schedule_dash_load", lambda *a: None)
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: None)
    w = gui.EasyDataWindow()
    yield w
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.mark.parametrize(("choice", "sep"), [(";", ";"), ("|", "|"), (":", ":"), (r"\t", "\t"), (r"\s+", "   ")])
def test_add_files_uses_selected_separator(window, tmp_path, monkeypatch, choice, sep):
    path = tmp_path / "sample.csv"
    content = f"time{sep}label\n1{sep}up,down\n".encode()
    path.write_bytes(content)
    assert window.import_separator.currentText() == "Auto"
    window.import_separator.setCurrentText(choice)
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileNames", lambda *a: ([str(path)], ""))
    window.add_files()
    assert window.project.get_current_data(path.name).to_dict("list") == {"time": [1], "label": ["up,down"]}
    assert path.read_bytes() == content


@pytest.mark.parametrize("choice", ["Auto", "2+ spaces"])
def test_wide_spaces_preserve_time_with_meridiem(window, tmp_path, monkeypatch, choice):
    path = tmp_path / "instrument"
    path.write_text("Time     Temp(K)     R1(Ohm)\n4:15 pm     295.4     518.177\n"
                    "12:20 AM     2.6     201.196\n", encoding="utf-8")
    window.import_separator.setCurrentText(choice)
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileNames", lambda *a: ([str(path)], ""))
    window.add_files()
    assert window.project.get_current_data(path.name).to_dict("list") == {
        "Time": ["4:15 pm", "12:20 AM"], "Temp(K)": [295.4, 2.6], "R1(Ohm)": [518.177, 201.196],
    }


@pytest.mark.parametrize("sep", [",", " ", "\t"])
def test_read_and_process_preserve_source(window, tmp_path, sep):
    source = tmp_path / "input.txt"
    source.write_text(sep.join(["time", "label"]) + "\n" +
                      sep.join(["1", "good"]) + "\n" +
                      sep.join(["2", "bad"]) + "\n", encoding="utf-8")
    before = (source.read_bytes(), source.stat().st_mtime_ns)
    frame = window._load_text_file(source)
    assert frame.to_dict("list") == {"time": [1, 2], "label": ["good", "bad"]}
    window.project.add_file("input", frame)
    window.project.rename_item("input", "renamed")
    window.project.update_data("renamed", frame.iloc[:1].copy())
    window.project.delete_item("renamed")
    with pytest.raises(ValueError, match="input file"):
        window._reserve_export(source)
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


def test_rename_updates_hierarchy_and_delete():
    p = gui.InMemoryProject()
    p.add_folder("folder")
    p.add_file("old", pd.DataFrame({"x": [1]}), "folder")
    p.rename_item("old", "new")
    p.rename_item("folder", "renamed")
    assert p.root_items == ["renamed"]
    assert p.get_files_recursive("renamed") == ["new"]
    assert p.get_item_path("new") == "renamed/new"
    p.delete_item("renamed")
    assert p.nodes == {} and p.root_items == []


def test_duplicate_names_are_rejected_without_replacing_data():
    p = gui.InMemoryProject()
    p.add_folder("A")
    p.add_folder("B")
    original = pd.DataFrame({"x": [1]})
    p.add_file("same.csv", original, "A")
    with pytest.raises(ValueError):
        p.add_file("same.csv", pd.DataFrame({"x": [2]}), "B")
    with pytest.raises(ValueError):
        p.add_folder("same.csv")
    assert p.get_current_data("same.csv") is original
    assert p.nodes["B"].children == []


def test_plot_removes_unselected_and_incompatible_traces(window, monkeypatch):
    for name in ["a", "b"]:
        window.project.add_file(name, pd.DataFrame({"x": [1, 2], "y": [3, 4]}))
    window.combo_x.addItem("x")
    window.combo_y.addItem("y")
    selected = ["a", "b"]
    monkeypatch.setattr(window, "_selected_items", lambda: selected)
    monkeypatch.setattr(window, "_item_name", lambda item: item)
    window.plot_data()
    assert len(window.fig.data) == 2
    selected[:] = ["a"]
    window.plot_data()
    assert [tr.name for tr in window.fig.data] == ["a"]
    window.project.update_data("a", pd.DataFrame({"other": [1]}))
    window.plot_data()
    assert len(window.fig.data) == 0


def test_export_refuses_existing_files_and_hardlinks(window, tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(b"original")
    alias = tmp_path / "alias.csv"
    os.link(source, alias)
    for target in [source, alias]:
        with pytest.raises(FileExistsError):
            window._reserve_export(target)
    assert source.read_bytes() == b"original"
    target = tmp_path / "new.csv"
    assert window._reserve_export(target) == target.resolve()


@pytest.mark.parametrize("exporter", ["_export_csv", "_export_excel"])
def test_export_to_source_is_blocked(window, tmp_path, monkeypatch, exporter):
    source = tmp_path / "input.csv"
    source.write_text("x,y\n1,2\n", encoding="utf-8")
    before = (source.read_bytes(), source.stat().st_mtime_ns)
    window.project.add_file("input", window._load_text_file(source))
    window.combo_x.addItem("x")
    window.combo_y.addItem("y")
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(source), ""))
    getattr(window, exporter)(["input"])
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


def test_failed_import_preserves_project(window, tmp_path):
    original = window.project
    original.add_file("keep", pd.DataFrame({"x": [1]}))
    window._import_hdf5(tmp_path / "missing.h5", None, None, replace=True)
    assert window.project is original
    assert "keep" in window.project.nodes


def test_open_dialog_remembers_selection_but_not_cancel(window, tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    source = folder / "sample.csv"
    source.write_text("x,y\n1,2\n", encoding="utf-8")
    before = source.read_bytes(), source.stat().st_mtime_ns
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileNames", lambda *a: ([str(source)], ""))
    window.add_files()
    assert directories.dialog_path("data_import") == str(folder)
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before
    seen = []

    def cancel(*args):
        seen.append(args[2])
        return [], ""

    monkeypatch.setattr(gui.QFileDialog, "getOpenFileNames", cancel)
    window.add_files()
    assert seen == [str(folder)]
    assert directories.dialog_path("data_import") == str(folder)
    assert not directories._settings().contains("directories/project_import")


def test_data_export_updates_only_after_success(window, tmp_path, monkeypatch):
    folder = tmp_path / "exports"
    folder.mkdir()
    window.project.add_file("data", pd.DataFrame({"x": [1]}))
    output = folder / "output.csv"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    window._export_csv(["data"])
    assert directories.dialog_path("data_export") == str(folder)
    other = tmp_path / "existing.csv"
    other.write_bytes(b"original")
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(other), ""))
    window._export_csv(["data"])
    assert directories.dialog_path("data_export") == str(folder)
    assert other.read_bytes() == b"original"


def test_project_dialog_uses_separate_directory(window, tmp_path, monkeypatch):
    folder = tmp_path / "projects"
    folder.mkdir()
    selected = folder / "project.h5"
    imported = []
    monkeypatch.setattr(window, "_import_hdf5", lambda *a, **k: imported.append(a[0]))
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *a: (str(selected), ""))
    window.import_project()
    assert imported == [selected]
    assert directories.dialog_path("project_import") == str(folder)
    seen = []

    def cancel(*args):
        seen.append(args[2])
        return "", ""

    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", cancel)
    window.import_project()
    assert seen == [str(folder)]
    assert not directories._settings().contains("directories/data_import")


def test_hdf_read_failure_after_first_dataset_is_transactional(window, tmp_path, monkeypatch):
    original = window.project
    original.add_file("keep", pd.DataFrame({"x": [1]}))

    class Store:
        def __init__(self, path, mode):
            assert mode == "r"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return ["/first", "/broken"]

        def get(self, key):
            if key == "/broken":
                raise ValueError("Broken dataset")
            return pd.DataFrame({"x": [2]})

    monkeypatch.setattr(gui.pd, "HDFStore", Store)
    window._import_hdf5(tmp_path / "input.h5", None, None, replace=True)
    assert window.project is original
    assert list(original.nodes) == ["keep"]


def test_sweep_split_and_export_leave_source_unchanged(window, tmp_path, monkeypatch):
    source = tmp_path / "sweep.csv"
    field = list(range(20)) + list(range(20, -1, -1))
    pd.DataFrame({"B": field, "y": range(len(field))}).to_csv(source, index=False)
    before = (source.read_bytes(), source.stat().st_mtime_ns)
    frame = window._load_text_file(source)
    snapshot = frame.copy(deep=True)
    segments = window.splitter.detect_sweep_segments(frame, "B", min_points=2)
    parts = window.splitter.split_dataframe_by_segments(frame, segments)
    assert len(parts) > 1
    pd.testing.assert_frame_equal(frame, snapshot)
    window.project.add_file("part", parts[0])
    target = tmp_path / "part.csv"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    window._export_csv(["part"])
    pd.testing.assert_frame_equal(pd.read_csv(target), parts[0])
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


def test_hdf_roundtrip_collision_and_readonly(window, tmp_path, monkeypatch):
    pytest.importorskip("tables")
    window.project.add_file("a.b", pd.DataFrame({"x": [1]}))
    window.project.add_file("a_b", pd.DataFrame({"x": [2]}))
    target = tmp_path / "project.h5"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    window._export_hdf5(["a.b", "a_b"])
    before = (target.read_bytes(), target.stat().st_mtime_ns)
    window._import_hdf5(target, None, None, replace=True)
    assert window.project.get_current_data("a.b")["x"].tolist() == [1]
    assert window.project.get_current_data("a_b")["x"].tolist() == [2]
    window._export_hdf5(["a.b"])
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before


def test_plot_calculation_is_separate_from_all_export_data(window, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from pyomnix.data_process import column_calculator as calculator
    from pyomnix.data_process.static_plot_gui import StaticPlotWindow

    source = tmp_path / "input.csv"
    source.write_text("V,I\n2,1\n8,2\n", encoding="utf-8")
    before = source.read_bytes(), source.stat().st_mtime_ns
    original = window._load_text_file(source)
    node = window.project.add_file("sample", original)
    item = gui.QTreeWidgetItem(["sample", "File", "Original", "2 rows"])
    node.tree_item = item
    window.tree.addTopLevelItem(item)
    item.setSelected(True)

    def accept(dialog):
        dialog.name_edit.setText("R")
        dialog.expression_edit.setText("V/I")
        assert dialog.preview_result()
        return gui.QDialog.DialogCode.Accepted

    monkeypatch.setattr(calculator.ColumnCalculatorDialog, "exec", accept)
    files_before_calculation = set(tmp_path.iterdir())
    window.btn_calculate.click()
    assert set(tmp_path.iterdir()) == files_before_calculation
    assert window.project.get_plot_data("sample")["R"].tolist() == [2, 4]
    assert list(window.project.get_current_data("sample").columns) == ["V", "I"]
    assert not node.is_modified and node.modified_data is None
    assert window.combo_y.currentText() == "R"
    assert list(window.fig.data[0].y) == [2, 4]
    window.open_static_plot()
    static = window.findChildren(StaticPlotWindow)[0]
    assert list(static.figure.axes[0].lines[0].get_ydata()) == [2, 4]
    static.close()

    output = tmp_path / "export.csv"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    window._export_csv(["sample"])
    pd.testing.assert_frame_equal(pd.read_csv(output), original)
    # Excel X/Y export must reject the derived column before opening a save dialog.
    warnings = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: warnings.append(a[-1]))
    window._export_excel(["sample"])
    assert warnings and "plotting only" in warnings[0]

    # Capture exactly what the HDF writer receives, without requiring optional tables.
    written = {}

    class Store:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def put(self, key, frame, **kwargs):
            written[key] = frame.copy(deep=True)

    monkeypatch.setitem(sys.modules, "tables", SimpleNamespace())
    monkeypatch.setattr(gui.pd, "HDFStore", Store)
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "export.h5"), ""))
    window._export_hdf5(["sample"])
    pd.testing.assert_frame_equal(written["/data/item_0"], original)
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["export.csv", "export.h5", "input.csv", "settings.ini"]


def test_calculation_dialog_error_and_cancel_do_not_change_plot_data(window, monkeypatch):
    from pyomnix.data_process import column_calculator as calculator
    frame = pd.DataFrame({"A": [1., 2.]})
    node = window.project.add_file("file", frame)
    item = gui.QTreeWidgetItem(["file"])
    node.tree_item = item
    window.tree.addTopLevelItem(item)
    item.setSelected(True)

    def cancel(dialog):
        dialog.name_edit.setText("bad")
        dialog.expression_edit.setText("A/0")
        assert not dialog.preview_result()
        assert not dialog.results
        dialog.expression_edit.setText("A*2")
        assert dialog.preview_result()
        return gui.QDialog.DialogCode.Rejected

    monkeypatch.setattr(calculator.ColumnCalculatorDialog, "exec", cancel)
    window.calculate_plot_column()
    assert node.plot_data is None
    pd.testing.assert_frame_equal(window.project.get_current_data("file"), frame)
