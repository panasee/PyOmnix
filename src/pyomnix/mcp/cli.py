"""Agent-friendly JSON CLI (``pyomnix-data``) over PyOmnix scientific tools.

All logs are routed to ``stderr`` so ``stdout`` always emits clean JSON suitable
for shell-capable coding agents and automated scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from pyomnix.mcp.tools import DEFAULT_FIGSIZE_CM, DEFAULT_GRID, PLOT_DPI


class _JsonParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, json.dumps({"ok": False, "error": f"ArgumentError: {message}"}) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = _JsonParser(
        prog="pyomnix-data",
        description="JSON CLI for PyOmnix scientific data inspection, analysis, and plotting.",
    )
    parser.add_argument("--root", default=None, help="Optional root directory sandbox.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a tabular data file.")
    p_inspect.add_argument("file_path")
    p_inspect.add_argument("--delimiter", default=None)
    p_inspect.add_argument("--sample-rows", type=int, default=5)

    dataset = sub.add_parser("dataset", help="Check tables or a single nonrecursive directory.")
    comparison = sub.add_parser("compare", help="Overlay tables and save a reproducible figure.")
    for command in (dataset, comparison):
        command.add_argument("file_paths", nargs="+")
        command.add_argument("--x-col", required=command is comparison)
        command.add_argument("--y-col", required=command is comparison)
        command.add_argument("--delimiter")
    comparison.add_argument("--output-dir", required=True, help="New directory for this result.")
    comparison.add_argument("--labels", nargs="+", help="One legend label per file, in order.")
    comparison.add_argument("--xlabel")
    comparison.add_argument("--ylabel")
    comparison.add_argument("--palette")

    p_sweeps = sub.add_parser("sweeps", help="Detect and optionally split field sweeps.")
    p_sweeps.add_argument("file_path")
    p_sweeps.add_argument("--field-col", required=True)
    p_sweeps.add_argument("--min-points", type=int, default=10)
    p_sweeps.add_argument("--smoothing-window", type=int, default=None)
    p_sweeps.add_argument("--delimiter", default=None)
    p_sweeps.add_argument("--split-output-dir", default=None)
    p_sweeps.add_argument("--param-col", default=None)
    p_sweeps.add_argument("--param-label", default=None)

    p_scan = sub.add_parser("select-scan", help="Select a measured scan by ID or nearest target.")
    p_scan.add_argument("file_path")
    p_scan.add_argument("--parameter", required=True)
    p_scan.add_argument("--target", type=float, default=None)
    p_scan.add_argument("--scan-id", default=None)
    p_scan.add_argument("--scan-col", default="scan_id")
    p_scan.add_argument("--direction-col", default="direction")
    p_scan.add_argument("--time-col", default=None)
    p_scan.add_argument("--max-gap", type=float, default=None)
    p_scan.add_argument("--time-unit", default=None)
    p_scan.add_argument("--delimiter", default=None)
    p_scan.add_argument("--output", default=None)

    p_sym = sub.add_parser("symmetrize", help="Symmetrize/antisymmetrize magnetotransport data.")
    p_sym.add_argument("file_path")
    p_sym.add_argument("--field-col", required=True)
    p_sym.add_argument("--value-cols", nargs="+", required=True)
    p_sym.add_argument("--neutral-point", type=float, default=0.0)
    p_sym.add_argument("--mode", choices=("sym", "antisym", "both"), default="both")
    p_sym.add_argument("--delimiter", default=None)
    p_sym.add_argument("--output", default=None)

    p_events = sub.add_parser("events", help="Label plateaus and summarize pulse/cycle events.")
    p_events.add_argument("file_path")
    p_events.add_argument("--value-col", default="I_read")
    p_events.add_argument("--plateau-col", default=None)
    p_events.add_argument("--atol", type=float, default=0.0)
    p_events.add_argument("--event-col", default="pulse_id")
    p_events.add_argument("--group-cols", nargs="+", default=["cycle_id", "pulse_id"])
    p_events.add_argument("--metadata-cols", nargs="*", default=[])
    p_events.add_argument("--tail", type=int, default=None)
    p_events.add_argument("--time-window", type=float, nargs=2, metavar=("START", "END"))
    p_events.add_argument("--time-col", default="time_since_pulse_s")
    p_events.add_argument("--delimiter", default=None)
    p_events.add_argument("--output", default=None)

    p_diff = sub.add_parser("branch-diff", help="Compute branch difference between two sweeps.")
    p_diff.add_argument("left_path")
    p_diff.add_argument("right_path")
    p_diff.add_argument("--x-col", required=True)
    p_diff.add_argument("--y-col", required=True)
    p_diff.add_argument("--method", choices=("exact", "nearest", "linear"), default="linear")
    p_diff.add_argument("--tolerance", type=float, default=0.0)
    p_diff.add_argument("--delimiter", default=None)
    p_diff.add_argument("--output", default=None)

    p_grid = sub.add_parser("grid", help="Inspect a saved GridData .npz file.")
    p_grid.add_argument("file_path")

    p_plot = sub.add_parser("plot", help="Render a headless scientific plot.")
    p_plot.add_argument("file_path")
    p_plot.add_argument("--output", required=True)
    p_plot.add_argument(
        "--kind",
        choices=("line", "scatter", "candle", "grid_heatmap"),
        default="line",
    )
    p_plot.add_argument("--x-col", default=None)
    p_plot.add_argument("--y-cols", nargs="+", default=None)
    p_plot.add_argument("--palette", default=None)
    p_plot.add_argument("--cmap", default="viridis")
    p_plot.add_argument("--title", default=None)
    p_plot.add_argument("--xlabel", default=None)
    p_plot.add_argument("--ylabel", default=None)
    p_plot.add_argument(
        "--figsize-cm", nargs=2, type=float, default=DEFAULT_FIGSIZE_CM, metavar=("W", "H")
    )
    p_plot.add_argument("--grid", action=argparse.BooleanOptionalAction, default=DEFAULT_GRID)
    p_plot.add_argument("--candle-bins", type=int, default=20)
    p_plot.add_argument("--dpi", type=int, default=PLOT_DPI)
    p_plot.add_argument("--delimiter", default=None)

    p_pal = sub.add_parser("palettes", help="List curated PyOmnix colour palettes.")
    p_pal.add_argument("--category", default=None)
    p_pal.add_argument("--count", type=int, default=None)
    p_pal.add_argument("--query", help="Match a palette name substring.")
    p_pal.add_argument("--limit", type=int, help="Maximum total matching palettes.")

    for cmd in (p_sweeps, p_scan, p_sym, p_events, p_diff, p_plot):
        cmd.add_argument(
            "--overwrite", action="store_true", help="Replace an existing output, never an input."
        )
    return parser


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    from pyomnix.mcp import tools as sci_tools

    root = args.root
    cmd = args.command
    if cmd == "inspect":
        return sci_tools.inspect_tabular_file(
            args.file_path,
            delimiter=args.delimiter,
            sample_rows=args.sample_rows,
            root_dir=root,
        )
    if cmd == "dataset":
        from pyomnix.mcp.dataset import inspect_dataset

        return inspect_dataset(
            args.file_paths, x_col=args.x_col, y_col=args.y_col,
            delimiter=args.delimiter, root_dir=root,
        )
    if cmd == "compare":
        from pyomnix.mcp.dataset import compare_series

        return compare_series(
            args.file_paths, x_col=args.x_col, y_col=args.y_col, output_dir=args.output_dir,
            labels=args.labels, xlabel=args.xlabel, ylabel=args.ylabel, palette=args.palette,
            delimiter=args.delimiter, root_dir=root,
        )
    if cmd == "sweeps":
        return sci_tools.detect_sweeps(
            args.file_path,
            field_col=args.field_col,
            min_points=args.min_points,
            smoothing_window=args.smoothing_window,
            delimiter=args.delimiter,
            split_output_dir=args.split_output_dir,
            overwrite=args.overwrite,
            param_col=args.param_col,
            param_label=args.param_label,
            root_dir=root,
        )
    if cmd == "select-scan":
        return sci_tools.select_acquired_scan(
            args.file_path,
            parameter=args.parameter,
            target=args.target,
            scan_id=args.scan_id,
            scan_col=args.scan_col,
            direction_col=args.direction_col,
            time_col=args.time_col,
            max_gap=args.max_gap,
            time_unit=args.time_unit,
            delimiter=args.delimiter,
            output_path=args.output,
            overwrite=args.overwrite,
            root_dir=root,
        )
    if cmd == "symmetrize":
        return sci_tools.analyze_sweep_symmetrization(
            args.file_path,
            field_col=args.field_col,
            value_cols=args.value_cols,
            neutral_point=args.neutral_point,
            mode=args.mode,
            delimiter=args.delimiter,
            output_path=args.output,
            overwrite=args.overwrite,
            root_dir=root,
        )
    if cmd == "events":
        return sci_tools.summarize_plateau_events(
            args.file_path,
            value_col=args.value_col,
            plateau_col=args.plateau_col,
            atol=args.atol,
            event_col=args.event_col,
            group_cols=args.group_cols,
            metadata_cols=args.metadata_cols,
            tail=args.tail,
            time_window=tuple(args.time_window) if args.time_window is not None else None,
            time_col=args.time_col,
            delimiter=args.delimiter,
            output_path=args.output,
            overwrite=args.overwrite,
            root_dir=root,
        )
    if cmd == "branch-diff":
        return sci_tools.compute_branch_difference(
            args.left_path,
            args.right_path,
            x_col=args.x_col,
            y_col=args.y_col,
            method=args.method,
            tolerance=args.tolerance,
            delimiter=args.delimiter,
            output_path=args.output,
            overwrite=args.overwrite,
            root_dir=root,
        )
    if cmd == "grid":
        return sci_tools.inspect_grid_file(args.file_path, root_dir=root)
    if cmd == "plot":
        return sci_tools.render_scientific_plot(
            args.file_path,
            output_path=args.output,
            overwrite=args.overwrite,
            kind=args.kind,
            x_col=args.x_col,
            y_cols=args.y_cols,
            palette=args.palette,
            cmap=args.cmap,
            title=args.title,
            xlabel=args.xlabel,
            ylabel=args.ylabel,
            dpi=args.dpi,
            grid=args.grid,
            figsize_cm=args.figsize_cm,
            candle_bins=args.candle_bins,
            delimiter=args.delimiter,
            root_dir=root,
        )
    if cmd == "palettes":
        return sci_tools.list_palettes(
            category=args.category, count=args.count, query=args.query, limit=args.limit
        )
    raise ValueError(f"Unknown command: {cmd}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``pyomnix-data``."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = _dispatch(args)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    # ASCII escapes keep JSON valid UTF-8 even on Windows pipes using legacy code pages.
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
