"""PyOmnix scientific MCP server and reusable tool registration helper.

Run standalone via::

    pyomnix-mcp
    python -m pyomnix.mcp --root /path/to/lab/data

Or compose PyOmnix's scientific tools into a downstream MCP server (e.g. ``pyflexlab``)::

    from pyomnix.mcp import create_base_mcp_server, register_pyomnix_tools

    server = create_base_mcp_server("pyflexlab", instructions="Lab hardware & analysis")
    register_pyomnix_tools(server, root_dir="./lab_data")
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pyomnix.mcp.base import configure_stdio_logging, create_base_mcp_server

_SERVER_INSTRUCTIONS = (
    "PyOmnix scientific data & visualization MCP server. "
    "Inspect tables and datasets, overlay files, split sweeps, select acquired scans, "
    "symmetrize magnetotransport curves, summarize plateau events, compute branch differences, "
    "inspect saved GridData archives, list curated palettes, and render headless plots. "
    "Read pyomnix://skill for workflows. Use new output paths by default. "
    "Use overwrite only for intentional replacements of prior results."
)


def _read_packaged_skill(filename: str = "SKILL.md") -> str:
    from pyomnix.skills import SKILL_FILES, get_skill_source_dir

    if filename not in SKILL_FILES:
        raise ValueError(f"Unknown PyOmnix skill resource: {filename}")
    return (get_skill_source_dir() / filename).read_text(encoding="utf-8")


def register_pyomnix_tools(
    server: Any,
    *,
    root_dir: Path | str | None = None,
    register_skill_resource: bool = True,
) -> Any:
    """Register PyOmnix scientific tools (and optional skill resource) on ``server``."""
    from pyomnix.mcp import dataset, tools as sci_tools

    bound_root = Path(root_dir).expanduser().resolve() if root_dir is not None else None

    @server.tool()
    def inspect_tabular_file(
        file_path: str,
        delimiter: str | None = None,
        sample_rows: int = 5,
    ) -> dict[str, Any]:
        """Inspect a CSV/TSV/TXT/DAT/Excel/Parquet file and return compact schema + stats."""
        return sci_tools.inspect_tabular_file(
            file_path,
            delimiter=delimiter,
            sample_rows=sample_rows,
            root_dir=bound_root,
        )

    @server.tool()
    def inspect_dataset(
        file_paths: list[str],
        x_col: str | None = None,
        y_col: str | None = None,
        delimiter: str | None = None,
    ) -> dict[str, Any]:
        """Check tables or one nonrecursive folder for missing columns, duplicates and bad rows."""
        return dataset.inspect_dataset(
            file_paths, x_col=x_col, y_col=y_col, delimiter=delimiter, root_dir=bound_root
        )

    @server.tool()
    def compare_series(
        file_paths: list[str],
        x_col: str,
        y_col: str,
        output_dir: str,
        labels: list[str] | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        palette: str | None = None,
        delimiter: str | None = None,
    ) -> dict[str, Any]:
        """Overlay explicit files in order. Write PNG, PDF, CSV, metadata and replay to a new folder."""
        return dataset.compare_series(
            file_paths, x_col=x_col, y_col=y_col, output_dir=output_dir,
            labels=labels, xlabel=xlabel, ylabel=ylabel, palette=palette,
            delimiter=delimiter, root_dir=bound_root,
        )

    @server.tool()
    def detect_sweeps(
        file_path: str,
        field_col: str,
        min_points: int = 10,
        smoothing_window: int | None = None,
        delimiter: str | None = None,
        split_output_dir: str | None = None,
        param_col: str | None = None,
        param_label: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Detect field-sweep segments with DataSplitter and optionally export split CSVs."""
        return sci_tools.detect_sweeps(
            file_path,
            field_col=field_col,
            min_points=min_points,
            smoothing_window=smoothing_window,
            delimiter=delimiter,
            split_output_dir=split_output_dir,
            param_col=param_col,
            param_label=param_label,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    @server.tool()
    def select_acquired_scan(
        file_path: str,
        parameter: str,
        target: float | None = None,
        scan_id: str | int | None = None,
        scan_col: str = "scan_id",
        direction_col: str | None = "direction",
        time_col: str | None = None,
        max_gap: float | None = None,
        time_unit: Literal["D", "h", "m", "s", "ms", "us", "ns"] | None = None,
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Select a measured scan by scan_id or nearest parameter target via DataSplitter."""
        return sci_tools.select_acquired_scan(
            file_path,
            parameter=parameter,
            target=target,
            scan_id=scan_id,
            scan_col=scan_col,
            direction_col=direction_col,
            time_col=time_col,
            max_gap=max_gap,
            time_unit=time_unit,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    @server.tool()
    def analyze_sweep_symmetrization(
        file_path: str,
        field_col: str,
        value_cols: list[str],
        neutral_point: float = 0.0,
        mode: Literal["sym", "antisym", "both"] = "both",
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Split one sweep into even/odd parts on the shared field range about neutral_point."""
        return sci_tools.analyze_sweep_symmetrization(
            file_path,
            field_col=field_col,
            value_cols=value_cols,
            neutral_point=neutral_point,
            mode=mode,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    @server.tool()
    def summarize_plateau_events(
        file_path: str,
        value_col: str = "I_read",
        plateau_col: str | None = None,
        atol: float = 0.0,
        event_col: str = "pulse_id",
        group_cols: list[str] | None = None,
        metadata_cols: list[str] | None = None,
        tail: int | None = None,
        time_window: list[float] | None = None,
        time_col: str = "time_since_pulse_s",
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Label optional consecutive plateaus and summarize event mean/std/count."""
        window_tuple: tuple[float, float] | None = None
        if time_window is not None:
            if len(time_window) != 2:
                raise ValueError("time_window must contain exactly two numbers [start, end].")
            window_tuple = (float(time_window[0]), float(time_window[1]))
        return sci_tools.summarize_plateau_events(
            file_path,
            value_col=value_col,
            plateau_col=plateau_col,
            atol=atol,
            event_col=event_col,
            group_cols=tuple(group_cols) if group_cols is not None else ("cycle_id", "pulse_id"),
            metadata_cols=tuple(metadata_cols) if metadata_cols is not None else (),
            tail=tail,
            time_window=window_tuple,
            time_col=time_col,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    @server.tool()
    def compute_branch_difference(
        left_path: str,
        right_path: str,
        x_col: str,
        y_col: str,
        method: Literal["exact", "nearest", "linear"] = "linear",
        tolerance: float = 0.0,
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Compute explicit branch difference between two strictly monotonic sweeps."""
        return sci_tools.compute_branch_difference(
            left_path,
            right_path,
            x_col=x_col,
            y_col=y_col,
            method=method,
            tolerance=tolerance,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    @server.tool()
    def inspect_grid_file(file_path: str) -> dict[str, Any]:
        """Inspect a saved PyOmnix/pyflexlab GridData .npz archive."""
        return sci_tools.inspect_grid_file(file_path, root_dir=bound_root)

    @server.tool()
    def render_scientific_plot(
        file_path: str,
        output_path: str,
        kind: Literal["line", "scatter", "candle", "grid_heatmap"] = "line",
        x_col: str | None = None,
        y_cols: list[str] | None = None,
        palette: str | None = None,
        cmap: str = "viridis",
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        figsize_cm: list[float] | None = None,
        dpi: int = sci_tools.PLOT_DPI,
        grid: bool = sci_tools.DEFAULT_GRID,
        delimiter: str | None = None,
        candle_bins: int = 20,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Render a publication-ready headless plot (PNG/PDF) for visual inspection."""
        return sci_tools.render_scientific_plot(
            file_path,
            output_path=output_path,
            kind=kind,
            x_col=x_col,
            y_cols=y_cols,
            palette=palette,
            cmap=cmap,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            figsize_cm=tuple(figsize_cm) if figsize_cm is not None else sci_tools.DEFAULT_FIGSIZE_CM,
            dpi=dpi,
            grid=grid,
            delimiter=delimiter,
            candle_bins=candle_bins,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    @server.tool()
    def list_palettes(
        category: str | None = None,
        count: int | None = None,
        query: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Filter palettes by name. Count selects colors, limit caps total results."""
        return sci_tools.list_palettes(category=category, count=count, query=query, limit=limit)

    if register_skill_resource:

        @server.resource("pyomnix://skill")
        def pyomnix_skill_guide() -> str:
            """Return the packaged PyOmnix agent skill guide (SKILL.md)."""
            return _read_packaged_skill()

        @server.resource("pyomnix://skill/{filename}")
        def pyomnix_skill_reference(filename: str) -> str:
            """Read a bundled guide such as examples.md, reference.md or ai-api.md."""
            return _read_packaged_skill(filename)

    return server


def create_mcp_server(
    *,
    name: str = "pyomnix",
    root_dir: Path | str | None = None,
) -> Any:
    """Create and configure the standalone PyOmnix scientific MCP server instance."""
    server = create_base_mcp_server(name, instructions=_SERVER_INSTRUCTIONS)
    return register_pyomnix_tools(server, root_dir=root_dir, register_skill_resource=True)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``pyomnix-mcp``."""
    configure_stdio_logging()

    parser = argparse.ArgumentParser(
        prog="pyomnix-mcp",
        description="Run the PyOmnix scientific MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Optional root directory restricting file read/write access.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    server = create_mcp_server(root_dir=args.root)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
