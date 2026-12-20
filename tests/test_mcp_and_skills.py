"""Unit tests for ``pyomnix.mcp``, ``pyomnix.skills``, and stderr logging safety."""

from __future__ import annotations

import importlib.util
import json
import logging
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
    """Verify all 9 pure-Python scientific tool functions."""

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

    def test_skill_installer_and_cli(self, tmp_path: Path, capsys):
        dest = resolve_target_dir("antigravity", base_dir=tmp_path)
        assert dest == (tmp_path / ".agents" / "skills" / "pyomnix").resolve()
        copied = install_skill(dest)
        assert {p.name for p in copied} == set(SKILL_FILES)

        rc = skill_cli_main(["install", "--target", "claude", "--base-dir", str(tmp_path)])
        assert rc == 0
        assert (tmp_path / ".claude" / "skills" / "pyomnix" / "SKILL.md").is_file()
        assert "Installed" in capsys.readouterr().out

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
