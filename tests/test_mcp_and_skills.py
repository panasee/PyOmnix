"""Unit tests for ``pyomnix.mcp``, ``pyomnix.skills``, and stderr logging safety."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyomnix.mcp import (
    analyze_sweep_symmetrization,
    compute_branch_difference,
    create_mcp_server,
    detect_sweeps,
    inspect_grid_file,
    inspect_tabular_file,
    list_palettes,
    render_scientific_plot,
    select_acquired_scan,
    summarize_plateau_events,
)
from pyomnix.mcp.cli import main as data_cli_main
from pyomnix.omnix_logger import close_logger, setup_logger
from pyomnix.skills import SKILL_FILES, install_skill, resolve_target_dir
from pyomnix.skills.installer import main as skill_cli_main
from pyomnix.utils.data import GridData

HAS_MCP = importlib.util.find_spec("mcp") is not None


def _make_sweep_csv(path: Path) -> Path:
    b_up = np.linspace(-2.0, 2.0, 41)
    b_down = np.linspace(2.0, -2.0, 41)[1:]
    b = np.concatenate([b_up, b_down])
    rxx = 10.0 + 0.5 * b**2
    rxy = 2.0 * b + 0.05 * b**2
    temp = np.full_like(b, 4.2)
    pd.DataFrame({"B": b, "Rxx": rxx, "Rxy": rxy, "T": temp}).to_csv(path, index=False)
    return path


class TestScientificMCPTools:
    """Verify the single-file tools and branch comparisons."""

    def test_inspect_tabular_and_sandbox_root(self, tmp_path: Path):
        _make_sweep_csv(tmp_path / "sweep.csv")
        info = inspect_tabular_file("sweep.csv", root_dir=tmp_path)
        assert info["rows"] == 81
        assert info["cols"] == 4
        assert info["columns"] == ["B", "Rxx", "Rxy", "T"]
        assert info["column_stats"][0]["numeric"]["min"] == pytest.approx(-2.0)

        # Path escape outside root must fail
        with pytest.raises(ValueError, match="outside allowed root"):
            inspect_tabular_file(str(tmp_path.parent), root_dir=tmp_path)

        # Ensure strict JSON serialization
        json.dumps(info, allow_nan=False)

    def test_detect_sweeps_and_export(self, tmp_path: Path):
        csv_path = _make_sweep_csv(tmp_path / "sweep.csv")
        out_dir = tmp_path / "splits"
        res = detect_sweeps(
            str(csv_path),
            field_col="B",
            min_points=10,
            split_output_dir=str(out_dir),
            param_col="T",
            param_label="T",
        )
        assert res["segment_count"] == 2
        directions = [seg["direction"] for seg in res["segments"]]
        assert directions == ["up", "down"]
        for seg in res["segments"]:
            assert Path(seg["saved_path"]).is_file()

    def test_split_filename_stays_in_output_directory(self, tmp_path: Path):
        root = tmp_path / "data"
        root.mkdir()
        _make_sweep_csv(root / "sweep.csv")
        with pytest.raises(ValueError, match="outside allowed root"):
            detect_sweeps(
                "sweep.csv",
                field_col="B",
                root_dir=root,
                split_output_dir="splits",
                param_col="T",
                param_label="../../T",
            )
        assert not list(tmp_path.glob("*.csv"))

    def test_select_acquired_scan(self, tmp_path: Path):
        df = pd.DataFrame(
            {
                "scan_id": [1, 1, 1, 2, 2, 2],
                "T": [2.0, 2.01, 1.99, 10.0, 10.02, 9.98],
                "B": [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
                "direction": ["up", "up", "up", "up", "up", "up"],
            }
        )
        src = tmp_path / "scans.csv"
        out = tmp_path / "selected.csv"
        df.to_csv(src, index=False)

        res = select_acquired_scan(str(src), parameter="T", target=2.0, output_path=str(out))
        assert res["selected_rows"] == 3
        assert res["metadata"]["scan_id"] == 1
        assert out.is_file()

    def test_symmetrization(self, tmp_path: Path):
        b = np.linspace(-2.0, 2.0, 41)
        df = pd.DataFrame({"B": b, "Rxx": 10.0 + b**2 + 0.5 * b, "Rxy": 3.0 * b + 0.2 * b**2})
        src = tmp_path / "single.csv"
        out = tmp_path / "sym.csv"
        df.to_csv(src, index=False)

        res = analyze_sweep_symmetrization(
            str(src),
            field_col="B",
            value_cols=["Rxx", "Rxy"],
            mode="both",
            output_path=str(out),
        )
        assert "Rxx_sym" in res["columns"]
        assert "Rxy_antisym" in res["columns"]
        # Rxy = 3B + 0.2B^2 -> antisymmetric part at B=2 is 6.0
        assert res["statistics"]["Rxy_antisym"]["max_field_value"] == pytest.approx(6.0, abs=1e-6)
        assert out.is_file()

    def test_center_and_common_field_domain(self, tmp_path: Path):
        src = tmp_path / "shifted.csv"
        out = tmp_path / "even_odd.csv"
        for center in (0, 10):
            d = np.array([3, 2, 1, 0, -1, -2])
            pd.DataFrame({"B": d + center, "R": d**2 + 2*d}).to_csv(src, index=False)
            result = analyze_sweep_symmetrization(
                str(src), "B", "R", neutral_point=center, output_path=str(out), overwrite=True
            )
            frame = pd.read_csv(out)
            np.testing.assert_allclose(frame.B, np.arange(3) + center)
            np.testing.assert_allclose(frame.R_sym, [0, 1, 4])
            np.testing.assert_allclose(frame.R_antisym, [0, 2, 4])
            stats = result["statistics"]["R_sym"]
            assert stats["neutral_point_value"] == 0
            assert stats["zero_field_value"] == (0 if center == 0 else None)

        src.write_text("B,R\n-3,1\n-1,3\n2,6\n4,8\n")
        stats = analyze_sweep_symmetrization(str(src), "B", "R", output_path=str(out), overwrite=True)
        assert stats["statistics"]["R_sym"]["zero_field_value"] is None
        frame = pd.read_csv(out)
        np.testing.assert_allclose(frame.B, [2, 3])
        np.testing.assert_allclose(frame.R_sym, [4, 4])
        np.testing.assert_allclose(frame.R_antisym, [2, 3])

    @pytest.mark.parametrize("center", [0.0, 10.0])
    def test_mirrored_roundoff_does_not_reweight_measurements(self, tmp_path: Path, center):
        src = tmp_path / "sweep.csv"
        delta = np.linspace(-3, 3, 121)
        pd.DataFrame({"B": center + delta, "R": 2 * delta}).to_csv(src, index=False)
        result = analyze_sweep_symmetrization(str(src), "B", "R", neutral_point=center)
        assert result["points"] == 61
        assert result["statistics"]["R_antisym"]["mean"] == pytest.approx(3)

        # A real extra point on one side must still be used for interpolation.
        b = np.array([-2, -1.0000000001, -1, 0, 1, 2]) + center
        pd.DataFrame({"B": b, "R": b}).to_csv(src, index=False)
        result = analyze_sweep_symmetrization(str(src), "B", "R", neutral_point=center)
        assert result["points"] == 4

    @pytest.mark.parametrize("fields", [[1, 2], [-1, 1, -1], [-1, 2, 3]])
    def test_ambiguous_or_unpaired_sweep(self, tmp_path: Path, fields):
        src = tmp_path / "invalid.csv"
        pd.DataFrame({"B": fields, "R": fields}).to_csv(src, index=False)
        with pytest.raises(ValueError):
            analyze_sweep_symmetrization(str(src), "B", "R")

    @pytest.mark.parametrize(
        ("fields", "segments", "error"),
        [
            ([-2, -0.5, 1, 2, 0.5, -1], None, "direction changes"),
            ([-2, -0.5, 1, 2, 0.5, -1], [0, 0, 0, 0, 1, 1], "_plot_segment"),
            ([-2, -1, 1, 2], [0, 0, 1, 1], "_plot_segment"),
            ([-2, -1, 1, 2], [0, 0, None, 0], "_plot_segment"),
        ],
    )
    def test_symmetrization_rejects_mixed_sweeps_before_export(
        self, tmp_path, fields, segments, error
    ):
        frame = pd.DataFrame({"B": fields, "R": [0] * (len(fields) - 2) + [100, 100]})
        if segments is not None:
            frame["_plot_segment"] = segments
        frame.to_csv(tmp_path / "mixed.csv", index=False)
        out = tmp_path / "result.csv"
        out.write_text("previous")
        with pytest.raises(ValueError, match=error):
            analyze_sweep_symmetrization(
                "mixed.csv", "B", "R", root_dir=tmp_path, output_path="result.csv", overwrite=True
            )
        assert out.read_text() == "previous"

    def test_output_protection(self, tmp_path: Path):
        src = tmp_path / "raw.csv"
        original = b"scan_id,T,B,R\n1,2,0,1\n2,3,1,2\n"
        src.write_bytes(original)
        out = tmp_path / "result.csv"
        out.write_text("previous")
        for overwrite in (True, False):
            with pytest.raises(ValueError, match="input file"):
                select_acquired_scan(str(src), "T", target=2, output_path=str(src), overwrite=overwrite)
        with pytest.raises(TypeError, match="boolean"):
            select_acquired_scan(str(src), "T", target=2, output_path=str(out), overwrite="false")
        with pytest.raises(FileExistsError):
            select_acquired_scan(str(src), "T", target=2, output_path=str(out))
        assert out.read_text() == "previous"
        select_acquired_scan(str(src), "T", target=2, output_path=str(out), overwrite=True)
        assert len(pd.read_csv(out)) == 1
        with pytest.raises(ValueError, match="input file"):
            compute_branch_difference(str(src), str(src), x_col="B", y_col="R",
                                      output_path=str(src), overwrite=True)
        assert src.read_bytes() == original

    def test_input_alias_protected_even_with_overwrite(self, tmp_path: Path):
        src = tmp_path / "raw.csv"
        src.write_text("B,R\n-1,1\n1,2\n")
        alias = tmp_path / "alias.csv"
        alias.hardlink_to(src)
        with pytest.raises(ValueError, match="input file"):
            analyze_sweep_symmetrization(str(src), "B", "R", output_path=str(alias), overwrite=True)
        assert src.samefile(alias)

    def test_split_preflights_all_outputs(self, tmp_path: Path):
        src = _make_sweep_csv(tmp_path / "sweep.csv")
        existing = tmp_path / "sweep_sweep2_down.csv"
        existing.write_text("previous")
        with pytest.raises(FileExistsError):
            detect_sweeps(str(src), "B", split_output_dir=str(tmp_path))
        assert existing.read_text() == "previous"
        assert not (tmp_path / "sweep_sweep1_up.csv").exists()

    def test_plateau_events_and_branch_difference(self, tmp_path: Path):
        events_df = pd.DataFrame(
            {
                "cycle_id": [0, 0, 0, 0, 0, 0],
                "V_pulse": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0],
                "I_read": [10.0, 10.2, 9.8, 20.0, 20.4, 19.6],
            }
        )
        ev_path = tmp_path / "events.csv"
        events_df.to_csv(ev_path, index=False)

        ev_res = summarize_plateau_events(
            str(ev_path),
            value_col="I_read",
            plateau_col="V_pulse",
            group_cols=("cycle_id", "pulse_id"),
            metadata_cols=("V_pulse",),
        )
        assert ev_res["event_count"] == 2
        assert ev_res["events_preview"][0]["I_read_mean"] == pytest.approx(10.0)
        assert ev_res["events_preview"][1]["I_read_mean"] == pytest.approx(20.0)

        left = pd.DataFrame({"B": [-1.0, 0.0, 1.0], "R": [1.5, 2.0, 2.5]})
        right = pd.DataFrame({"B": [-1.0, 0.0, 1.0], "R": [1.0, 2.0, 3.0]})
        lpath, rpath = tmp_path / "left.csv", tmp_path / "right.csv"
        left.to_csv(lpath, index=False)
        right.to_csv(rpath, index=False)
        diff_res = compute_branch_difference(str(lpath), str(rpath), x_col="B", y_col="R")
        assert diff_res["difference_stats"]["max_abs"] == pytest.approx(0.5)

    def test_grid_inspection_and_headless_plots(self, tmp_path: Path):
        grid = GridData(np.linspace(0, 2, 3), np.linspace(0, 1, 2))
        grid.update(0.0, 0.0, 1.0)
        grid.update(1.0, 0.0, 2.0)
        grid.update(2.0, 1.0, 5.0)
        npz_path = tmp_path / "scan_grid.npz"
        grid.save(npz_path)

        g_info = inspect_grid_file(str(npz_path))
        assert g_info["shape"] == [2, 3]
        assert g_info["measured_cells"] == 3
        assert g_info["coverage"] == pytest.approx(0.5)

        heatmap_png = tmp_path / "heatmap.png"
        hm_res = render_scientific_plot(
            str(npz_path),
            output_path=str(heatmap_png),
            kind="grid_heatmap",
            title="2D Grid",
        )
        assert heatmap_png.is_file()
        assert hm_res["size_bytes"] > 1000

        csv_path = _make_sweep_csv(tmp_path / "sweep.csv")
        for kind, y_cols in (("line", ["Rxx", "Rxy"]), ("scatter", ["Rxx"]), ("candle", ["Rxx"])):
            out_png = tmp_path / f"plot_{kind}.png"
            res = render_scientific_plot(
                str(csv_path),
                output_path=str(out_png),
                kind=kind,
                x_col="B",
                y_cols=y_cols,
                palette="Nature",
            )
            assert out_png.is_file()
            assert res["size_bytes"] > 1000

    def test_plot_style_and_concurrent_canvas_isolation(self, tmp_path, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor

        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from pyomnix.pltconfig import static_style
        from pyomnix.utils.plot import PlotParam

        _make_sweep_csv(tmp_path / "sweep.csv")
        manual, manual_ax = plt.subplots()
        figures = {}
        save = Figure.savefig

        def record(fig, handle, **kwargs):
            assert isinstance(fig.canvas, FigureCanvasAgg) and fig.canvas.manager is None
            assert dict(plt.rcParams) == before
            figures[Path(handle.name).stem] = fig
            return save(fig, handle, **kwargs)

        def render(kind, **kwargs):
            return render_scientific_plot(
                "sweep.csv", root_dir=tmp_path, output_path=f"{kind}.png",
                kind=kind, x_col="B", y_cols="Rxx", **kwargs,
            )

        monkeypatch.setattr(Figure, "savefig", record)
        try:
            with plt.rc_context({"font.size": 17, "figure.dpi": 81}):
                before = dict(plt.rcParams)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    line = pool.submit(render, "line")
                    scatter = pool.submit(render, "scatter", dpi=120, grid=False)
                    assert line.result()["dpi"] == static_style.PLOT_DPI
                    assert scatter.result()["dpi"] == 120
                assert dict(plt.rcParams) == before
                assert plt.gcf() is manual and plt.gca() is manual_ax
                assert not manual_ax.lines
        finally:
            plt.close(manual)

        style = PlotParam(1)[0]
        ax = figures["line"].axes[0]
        assert ax.lines[0].get_linewidth() == style["linewidth"]
        assert ax.lines[0].get_marker() == style["marker"]
        assert ax.lines[0].get_alpha() == style["alpha"]
        assert ax.xaxis.label.get_size() == static_style.FONT_SIZE
        assert ax.spines["left"].get_linewidth() == static_style.SPINE_WIDTH
        assert ax.get_xgridlines()[0].get_visible()
        points = figures["scatter"].axes[0]
        assert points.collections[0].get_sizes()[0] == style["markersize"] ** 2
        assert points.collections[0].get_alpha() == style["alpha"]
        assert not any(line.get_visible() for line in points.get_xgridlines())

    def test_plot_without_extension_returns_saved_png(self, tmp_path: Path):
        _make_sweep_csv(tmp_path / "sweep.csv")
        result = render_scientific_plot(
            "sweep.csv", root_dir=tmp_path, output_path="plot", x_col="B", y_cols=["Rxx"]
        )
        saved = tmp_path / "plot.png"
        assert Path(result["output_path"]) == saved
        assert result["size_bytes"] == saved.stat().st_size > 0

    def test_scan_to_plot_preserves_segments(self, tmp_path: Path, monkeypatch):
        from matplotlib.axes import Axes

        src = tmp_path / "scan.csv"
        src.write_text("scan_id,T,t,B,R\n1,2,0,0,1\n1,2,1,1,2\n1,2,100,7,4\n1,2,101,8,5\n")
        result = select_acquired_scan(
            str(src), "T", target=2, time_col="t", max_gap=5, time_unit="s",
            output_path="selected.csv", root_dir=tmp_path,
        )
        assert result["metadata"]["segments"] == 2
        plot = Axes.plot
        drawn = []

        def record(ax, x, y, **kwargs):
            drawn.append(list(x))
            return plot(ax, x, y, **kwargs)

        monkeypatch.setattr(Axes, "plot", record)
        args = dict(output_path="plot.png", root_dir=tmp_path, x_col="B", y_cols="R")
        res = render_scientific_plot("selected.csv", **args)
        assert drawn == [[0, 1], [7, 8]]
        assert res["points"]["R"]["segments"] == 2
        with pytest.raises(FileExistsError):
            render_scientific_plot("selected.csv", **args)
        render_scientific_plot("selected.csv", **args, overwrite=True)

    @pytest.mark.parametrize("kind", ["line", "scatter", "candle"])
    def test_plot_checks_finite_pairs(self, tmp_path: Path, kind):
        src = tmp_path / "data.csv"
        src.write_text("B,R\n0,missing\n1,inf\n,2\n")
        args = dict(output_path="plot.png", root_dir=tmp_path, kind=kind, x_col="B", y_cols="R")
        with pytest.raises(ValueError, match="finite"):
            render_scientific_plot("data.csv", **args)
        assert not (tmp_path / "plot.png").exists()
        src.write_text("B,R\n0,1\n1,missing\n2,4\n3,5\n")
        points = render_scientific_plot("data.csv", **args)["points"]["R"]
        assert (points["valid"], points["excluded"]) == (3, 1)
        assert points["y_range"] == [1, 5]

    def test_list_palettes(self):
        pals = list_palettes(category="期刊", count=4)
        assert pals["discrete_count"] > 0
        assert all(len(p["colors"]) == 4 for p in pals["discrete"])

        all_pals = list_palettes(count=3)
        assert all_pals["gradient_count"] > 0
        assert all(len(g["colors"]) == 3 for g in all_pals["gradients"])
        assert all("cmap_name" in g for g in all_pals["gradients"])


class TestCLIsAndSkills:
    """Verify ``pyomnix-data`` JSON CLI, ``pyomnix-skill`` installer, and stderr logger."""

    def test_data_cli_emits_pure_json(self, tmp_path: Path, capsys, monkeypatch):
        monkeypatch.setenv("PYOMNIX_LOG_STREAM", "stderr")
        monkeypatch.setenv("PYOMNIX_DISABLE_FILE_LOG", "1")
        csv_path = _make_sweep_csv(tmp_path / "sweep.csv")
        rc = data_cli_main(["inspect", str(csv_path)])
        assert rc == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["rows"] == 81

        rc2 = data_cli_main(["palettes", "--count", "3"])
        assert rc2 == 0
        payload2 = json.loads(capsys.readouterr().out)
        assert payload2["discrete_count"] > 0

    def test_module_cli_json_in_windows_pipe(self, tmp_path: Path):
        def run(*args):
            return subprocess.run(
                [sys.executable, "-m", "pyomnix.mcp.cli", *args],
                capture_output=True, timeout=30, cwd=tmp_path,
                env=dict(os.environ, PYTHONIOENCODING="gbk", PYOMNIX_LOG_STREAM="stdout",
                         PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
            )

        result = run("palettes", "--query", "nature", "--limit", "1", "--count", "4")
        assert result.returncode == 0
        payload = json.loads(result.stdout.decode("utf-8"))
        assert payload["discrete_count"] == 1
        assert payload["discrete"][0]["name"] == "Nature · 经典"
        assert len(payload["discrete"][0]["colors"]) == 4
        assert not payload["gradients"] and not payload["classic_presets"]
        (tmp_path / "pulses.csv").write_text("cycle_id,pulse_id,I_read\n1,1,3\n")
        for cmd, rc in [
            (("inspect", "missing.csv"), 1),
            (("inspect",), 2),
            (("events", "pulses.csv", "--time-window", "1", "0"), 1),
        ]:
            error = run(*cmd)
            assert not error.stdout and error.returncode == rc
            assert json.loads(error.stderr.decode("utf-8"))["ok"] is False

    def test_event_window_cli(self, tmp_path: Path, capsys):
        (tmp_path / "pulse.csv").write_text("pulse_id,t,I_read\n1,0,10\n1,1,1\n1,2,3\n")
        args = ["--root", str(tmp_path), "events", "pulse.csv", "--group-cols", "pulse_id",
                "--time-col", "t", "--time-window", "1", "2", "--output", "summary.csv"]
        assert data_cli_main(args) == 0
        assert json.loads(capsys.readouterr().out)["events_preview"][0]["I_read_mean"] == 2
        assert data_cli_main(args) == 1
        assert data_cli_main([*args, "--overwrite"]) == 0

    def test_skill_installer_and_cli(self, tmp_path: Path, capsys):
        dest = resolve_target_dir("antigravity", base_dir=tmp_path)
        assert dest == (tmp_path / ".agents" / "skills" / "pyomnix").resolve()
        copied = install_skill(dest)
        assert {p.name for p in copied} == set(SKILL_FILES)

        rc = skill_cli_main(["install", "--target", "claude", "--base-dir", str(tmp_path)])
        assert rc == 0
        assert (tmp_path / ".claude" / "skills" / "pyomnix" / "SKILL.md").is_file()
        assert "Installed" in capsys.readouterr().out

    def test_codex_skill_conflict_does_not_leave_partial_install(self, tmp_path: Path):
        dest = resolve_target_dir("codex", base_dir=tmp_path)
        dest.mkdir(parents=True)
        (dest / "examples.md").write_text("user example")
        with pytest.raises(FileExistsError):
            install_skill(dest, overwrite=False)
        assert not (dest / "SKILL.md").exists()
        assert (dest / "examples.md").read_text() == "user example"

    def test_logger_stderr_and_no_file_env(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("PYOMNIX_LOG_STREAM", "stderr")
        monkeypatch.setenv("PYOMNIX_DISABLE_FILE_LOG", "1")
        log_path = tmp_path / "should_not_exist.log"
        lgr = setup_logger(name="TestStderrMCP", log_file=log_path)
        try:
            assert len(lgr.handlers) == 1
            handler = lgr.handlers[0]
            assert isinstance(handler, logging.StreamHandler)
            assert handler.stream is sys.stderr
            assert not log_path.exists()
        finally:
            close_logger("TestStderrMCP")


@pytest.mark.skipif(HAS_MCP, reason="Only relevant when mcp SDK is not installed")
def test_mcp_server_helpful_import_error_without_mcp():
    with pytest.raises(ImportError, match=r"pyomnix\[mcp\]"):
        create_mcp_server()


@pytest.mark.skipif(not HAS_MCP, reason="Requires optional pyomnix[mcp] dependency")
def test_mcp_server_registers_scientific_tools_and_resource(tmp_path: Path):
    server = create_mcp_server(root_dir=tmp_path)
    # Works across MCP SDK v2 (MCPServer) and v1 (FastMCP)
    assert server is not None
    if hasattr(server, "_tool_manager"):
        tool_names = set(server._tool_manager._tools.keys())
        expected = {
            "inspect_dataset",
            "compare_series",
            "inspect_tabular_file",
            "detect_sweeps",
            "select_acquired_scan",
            "analyze_sweep_symmetrization",
            "summarize_plateau_events",
            "compute_branch_difference",
            "inspect_grid_file",
            "render_scientific_plot",
            "list_palettes",
        }
        assert expected <= tool_names


@pytest.mark.skipif(
    not (HAS_MCP and importlib.util.find_spec("pydantic_ai") is not None),
    reason="Requires both pyomnix[ai] and pyomnix[mcp] for live stdio roundtrip",
)
def test_live_mcp_stdio_roundtrip_with_pydantic_ai(tmp_path: Path):
    import asyncio

    from pydantic_ai.models.test import TestModel

    from pyomnix.ai import create_agent, pyomnix_mcp_toolset

    _make_sweep_csv(tmp_path / "sweep.csv")
    toolset = pyomnix_mcp_toolset(root_dir=tmp_path, python_executable=sys.executable)
    agent = create_agent(
        TestModel(call_tools=["list_palettes"]),
        instructions="Call list_palettes via MCP and report the result.",
        toolsets=[toolset],
    )

    async def _run():
        async with agent:
            return await agent.run("List available palettes.")

    res = asyncio.run(_run())
    assert res.output
    tool_return_parts = [
        part
        for msg in res.all_messages()
        for part in getattr(msg, "parts", [])
        if getattr(part, "part_kind", "") == "tool-return"
    ]
    assert any(p.tool_name == "list_palettes" for p in tool_return_parts)


@pytest.mark.skipif(not HAS_MCP, reason="Requires the MCP SDK")
def test_local_agent_stdio_without_model(tmp_path: Path):
    import asyncio

    from mcp import ClientSession, StdioServerParameters, stdio_client

    (tmp_path / "实验.csv").write_text("B,R\n0,1\n1,2\n")
    (tmp_path / "run2.csv").write_text("B,R\n0,5\n1,4\n")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pyomnix.mcp", "--root", str(tmp_path)],
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )

    async def check():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("inspect_tabular_file", {"file_path": "实验.csv"})
            assert json.loads(result.content[0].text)["rows"] == 2
            inspection = await session.call_tool("inspect_dataset", {"file_paths": ["."]})
            assert json.loads(inspection.content[0].text)["file_count"] == 2
            comparison = await session.call_tool("compare_series", {
                "file_paths": ["实验.csv", "run2.csv"], "x_col": "B", "y_col": "R",
                "labels": ["one", "two"], "output_dir": "overlay",
            })
            assert len(json.loads(comparison.content[0].text)["series"]) == 2
            assert (tmp_path / "overlay/analysis.py").is_file()
            skill = await session.read_resource("pyomnix://skill")
            assert "pyomnix-data" in skill.contents[0].text
            examples = await session.read_resource("pyomnix://skill/examples.md")
            assert "analyze_sweep_symmetrization" in examples.contents[0].text

    asyncio.run(asyncio.wait_for(check(), timeout=30))
