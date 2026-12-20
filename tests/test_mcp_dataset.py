"""Regression checks for local batch tools and their boundary with manual use."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pyomnix import DataManipulator
from pyomnix.mcp import analyze_sweep_symmetrization, compare_series, inspect_dataset
from pyomnix.mcp.cli import main
from pyomnix.utils import symmetrize


@pytest.fixture
def tables(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "a.csv").write_text(
        "B,R,_plot_segment\n0,1,0\n1,2,0\n2,,0\n3,4,0\n4,5,1\n4,5,1\n"
    )
    (folder / "b.tsv").write_text("B\tR\n2\t8\n1\t7\n0\t6\n")
    return ["data/a.csv", "data/b.tsv"]


def test_dataset_read_only_and_missing_columns(tmp_path, tables):
    folder = tmp_path / "data"
    (folder / "other.csv").write_text("B,I\n1,2\n")
    (folder / "note.md").write_text("notes")
    (folder / "nested").mkdir()
    (folder / "nested" / "skip.csv").write_text("B,R\n0,1\n")
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    data = inspect_dataset(["data"], x_col="B", y_col="R", root_dir=tmp_path)
    assert data["file_count"] == 3 and data["common_columns"] == ["B"]
    a, b, other = data["files"]
    assert a["duplicate_rows"] == a["repeated_x"] == a["excluded_rows"] == 1
    assert a["null_counts"] == {"R": 1}
    assert b["x_trend"] == "monotonic_down"
    assert b["numeric"]["R"]["range"] == [6, 8]
    assert other["missing_columns"] == ["R"]
    assert "valid_rows" not in other
    assert before == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_compare_and_independent_replay(tmp_path, tables, capsys):
    import matplotlib as mpl
    from PIL import Image

    from pyomnix.pltconfig import static_style
    from pyomnix.utils.plot import DEFAULT_PLOT_DICT

    args = ["--root", str(tmp_path), "compare", *tables, "--x-col", "B", "--y-col", "R",
            "--labels", "2 K", "4 K", "--output-dir", "results"]
    with mpl.rc_context({"font.size": 18, "axes.facecolor": "#ececec", "lines.marker": "s"}):
        before = dict(mpl.rcParams)
        assert main(args) == 0
        assert dict(mpl.rcParams) == before
    result = json.loads(capsys.readouterr().out)
    out = Path(result["output_dir"])
    assert {p.name for p in out.iterdir()} == {
        "analysis.py", "figure.pdf", "figure.png", "metadata.json", "processed_data.csv"
    }
    info = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    style = info["style"]
    assert style["rc"]["font.family"] == static_style.FONT
    assert style["rc"]["font.size"] == static_style.FONT_SIZE
    assert style["rc"]["axes.linewidth"] == static_style.SPINE_WIDTH
    assert style["legend"] == static_style.LEGEND_FONT
    assert style["dpi"] == static_style.PLOT_DPI
    for key in ("linewidth", "marker", "markersize", "alpha"):
        assert style["line"][key] == DEFAULT_PLOT_DICT[key]
    assert info["series"] == result["series"]
    assert [s["label"] for s in info["series"]] == ["2 K", "4 K"]
    df = pd.read_csv(out / "processed_data.csv")
    assert df["row"].tolist() == [0, 1, 3, 4, 5, 0, 1, 2]
    assert df["segment"].tolist() == [0, 0, 1, 2, 2, 0, 0, 0]
    assert df["x"].tolist()[-3:] == [2, 1, 0]
    assert main(args) == 1
    assert "FileExistsError" in capsys.readouterr().err

    # The exported script reads the processed points, even if source data changes.
    (tmp_path / tables[0]).write_text("source has since changed")
    cmd = [sys.executable, "-I", str(out / "analysis.py")]
    subprocess.run([*cmd, "replay"], cwd=tmp_path, timeout=40, check=True)
    assert (tmp_path / "replay/figure.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(out / "figure.png") as original, Image.open(tmp_path / "replay/figure.png") as replay:
        np.testing.assert_array_equal(np.asarray(original), np.asarray(replay))
    (out / "processed_data.csv").write_text("modified")
    failed = subprocess.run([*cmd, "bad"], cwd=tmp_path, timeout=40, capture_output=True)
    assert failed.returncode and b"has changed" in failed.stderr
    assert not (tmp_path / "bad").exists()


def test_validation_before_writing(tmp_path, tables, monkeypatch):
    from pyomnix.mcp import comparison_plot

    args = dict(x_col="B", y_col="R", output_dir="results", root_dir=tmp_path)
    with pytest.raises(ValueError, match="outside allowed root"):
        inspect_dataset(["../"], root_dir=tmp_path)
    with pytest.raises(ValueError, match="outside allowed root"):
        compare_series(tables, **dict(args, output_dir="../other"))
    with pytest.raises(ValueError, match="label"):
        compare_series(tables, labels=["same", "same"], **args)
    (tmp_path / "bad.csv").write_text("B,R\n0,invalid\n1,inf\n")
    with pytest.raises(ValueError, match="finite"):
        compare_series([*tables, "bad.csv"], **args)

    def interrupted_render(*args):
        raise OSError("render failed")

    monkeypatch.setattr(comparison_plot, "draw_comparison", interrupted_render)
    with pytest.raises(OSError, match="render failed"):
        compare_series(tables, **args)
    assert not (tmp_path / "results").exists()


def test_manual_symmetrize_keeps_legacy_grid(tmp_path):
    df = pd.DataFrame({"B": [-1, 0, 1, 2], "R": [3, 0, 5, 9]})
    df.to_csv(tmp_path / "raw.csv", index=False)
    before = df.copy()
    agent = analyze_sweep_symmetrization("raw.csv", "B", "R", root_dir=tmp_path)
    assert agent["field_range"] == [0, 1]
    assert agent["statistics"]["R_sym"]["zero_field_value"] == 0
    even, odd = symmetrize(df, "B", "R")
    np.testing.assert_array_equal(even.to_numpy(), [[1, 4], [2, 6]])
    np.testing.assert_array_equal(odd.to_numpy(), [[1, 1], [2, 3]])
    pd.testing.assert_frame_equal(df, before)


def test_tools_leave_manual_plot_and_environment_alone(tmp_path, tables, monkeypatch):
    import matplotlib.pyplot as plt

    for name in ("PYOMNIX_LOG_STREAM", "PYOMNIX_DISABLE_FILE_LOG",
                 "PYDANTIC_AI_NO_BANNER", "PYDANTIC_AI_NO_VERSION_CHECK"):
        monkeypatch.delenv(name, raising=False)
    fig, ax, _ = DataManipulator.init_canvas(1, 1, 12, 8)
    try:
        line, = ax.plot([0, 1], [1, 2])
        state = dict(plt.rcParams)
        backend = plt.get_backend()
        assert main(["--root", str(tmp_path), "dataset", "data"]) == 0
        compare_series(tables, x_col="B", y_col="R", output_dir="plot", root_dir=tmp_path)
        assert plt.gcf() is fig and plt.gca() is ax
        assert list(ax.lines) == [line]
        assert plt.get_backend() == backend and dict(plt.rcParams) == state
        assert not any(k in os.environ for k in (
            "PYOMNIX_LOG_STREAM", "PYOMNIX_DISABLE_FILE_LOG",
            "PYDANTIC_AI_NO_BANNER", "PYDANTIC_AI_NO_VERSION_CHECK"
        ))
        ax.plot([1, 2], [2, 3])
        fig.canvas.draw()
        assert len(ax.lines) == 2
    finally:
        plt.close(fig)
