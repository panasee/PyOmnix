"""Pure-Python scientific tool functions exposed via MCP and JSON CLI.

Every function here delegates directly to PyOmnix's verified scientific modules
(``DataSplitter``, ``GridData``, ``symmetrize``, ``events``, ``palette_presets``,
``pltconfig``) and returns compact, strictly JSON-serializable dictionaries so
external or embedded agents never need to dump raw multi-megabyte tables into
their context windows.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import numpy as np
import pandas as pd

from pyomnix.data_process.data_manipulator import DataManipulator
from pyomnix.data_process.data_splitter import DataSplitter
from pyomnix.data_process.palette_presets import GRADIENT_PRESETS, PRESETS
from pyomnix.mcp.base import json_safe as _json_safe
from pyomnix.mcp.base import resolve_safe_path as _resolve_path
from pyomnix.pltconfig import color_preset
from pyomnix.pltconfig.static_style import LEGEND_FONT, PLOT_DPI, style_figure_text
from pyomnix.utils.data import GridData, scatter_to_candle, symmetrize
from pyomnix.utils.events import branch_difference, label_plateaus, summarize_events

_MAX_PREVIEW_ROWS = 25
DEFAULT_FIGSIZE_CM = (12.0, 9.0)
DEFAULT_GRID = True
_SAVEFIG_LOCK = Lock()


def _load_dataframe(path: Path, *, delimiter: str | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if delimiter is not None:
        return pd.read_csv(path, sep=delimiter)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".txt", ".dat"}:
        # Try comma first only if commas dominate header; otherwise whitespace/tab.
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            first_line = handle.readline()
        if "\t" in first_line:
            return pd.read_csv(path, sep="\t")
        if "," in first_line:
            return pd.read_csv(path)
        return pd.read_csv(path, sep=r"\s+")
    return pd.read_csv(path)


def _direction_hint(values: np.ndarray) -> str:
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return "constant"
    diffs = np.diff(finite)
    if np.all(diffs == 0):
        return "constant"
    if np.all(diffs >= 0):
        return "monotonic_up"
    if np.all(diffs <= 0):
        return "monotonic_down"
    return "non_monotonic"


def inspect_tabular_file(
    file_path: str,
    *,
    delimiter: str | None = None,
    sample_rows: int = 5,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect a scientific tabular file and return compact schema + statistics."""
    path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    df = _load_dataframe(path, delimiter=delimiter)
    n_preview = min(max(0, int(sample_rows)), _MAX_PREVIEW_ROWS)

    column_stats: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        entry: dict[str, Any] = {
            "name": str(col),
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "n_unique": int(series.nunique(dropna=True)),
        }
        numeric = pd.to_numeric(series, errors="coerce")
        valid_num = numeric.dropna().to_numpy(dtype=float)
        if len(valid_num) > 0 and len(valid_num) >= 0.5 * max(1, int(series.notna().sum())):
            finite = valid_num[np.isfinite(valid_num)]
            entry["numeric"] = {
                "finite_count": len(finite),
                "min": float(np.min(finite)) if len(finite) else None,
                "max": float(np.max(finite)) if len(finite) else None,
                "mean": float(np.mean(finite)) if len(finite) else None,
                "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
                "start": float(finite[0]) if len(finite) else None,
                "end": float(finite[-1]) if len(finite) else None,
                "trend": _direction_hint(finite),
            }
        column_stats.append(entry)

    head_rows = df.head(n_preview).to_dict(orient="records") if n_preview else []
    tail_rows = (
        df.tail(n_preview).to_dict(orient="records")
        if n_preview and len(df) > n_preview
        else []
    )

    return _json_safe(
        {
            "file_path": str(path),
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "columns": [str(c) for c in df.columns],
            "column_stats": column_stats,
            "head": head_rows,
            "tail": tail_rows,
        }
    )


def detect_sweeps(
    file_path: str,
    field_col: str,
    *,
    min_points: int = 10,
    smoothing_window: int | None = None,
    delimiter: str | None = None,
    split_output_dir: str | None = None,
    param_col: str | None = None,
    param_label: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Detect field-sweep segments with ``DataSplitter`` and optionally export split CSVs."""
    path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    df = _load_dataframe(path, delimiter=delimiter)
    if field_col not in df.columns:
        raise ValueError(f"Column {field_col!r} not found. Available columns: {list(df.columns)}")

    splitter = DataSplitter()
    segments = splitter.detect_sweep_segments(
        df,
        field_col=field_col,
        min_points=min_points,
        smoothing_window=smoothing_window,
    )
    split_dfs = splitter.split_dataframe_by_segments(df, segments)

    output_dir: Path | None = None
    if split_output_dir is not None:
        output_dir = _resolve_path(split_output_dir, root_dir=root_dir, must_exist=False)
        output_dir.mkdir(parents=True, exist_ok=True)

    segment_summaries: list[dict[str, Any]] = []
    for idx, (seg, seg_df) in enumerate(zip(segments, split_dfs, strict=True), start=1):
        field_series = pd.to_numeric(seg_df[field_col], errors="coerce").dropna()
        field_vals = field_series.to_numpy(dtype=float)
        param_value = (
            splitter.estimate_param_value(seg_df[param_col])
            if param_col and param_col in seg_df.columns
            else None
        )
        saved_path: str | None = None
        if output_dir is not None:
            fname = splitter.create_sweep_filenames(
                path.stem,
                index=idx,
                direction=seg.direction,
                original_ext="csv",
                param_label=param_label or param_col,
                param_value=param_value,
            )
            out_file = _resolve_path(output_dir / fname, root_dir=output_dir, must_exist=False)
            seg_df.to_csv(out_file, index=False)
            saved_path = str(out_file)

        segment_summaries.append(
            {
                "index": idx,
                "start_index": seg.start_index,
                "end_index": seg.end_index,
                "n_points": len(seg_df),
                "direction": seg.direction,
                "field_start": float(field_vals[0]) if len(field_vals) else None,
                "field_end": float(field_vals[-1]) if len(field_vals) else None,
                "field_min": float(np.min(field_vals)) if len(field_vals) else None,
                "field_max": float(np.max(field_vals)) if len(field_vals) else None,
                "param_value": param_value,
                "saved_path": saved_path,
            }
        )

    return _json_safe(
        {
            "file_path": str(path),
            "field_col": field_col,
            "total_rows": len(df),
            "segment_count": len(segment_summaries),
            "segments": segment_summaries,
        }
    )


def select_acquired_scan(
    file_path: str,
    parameter: str,
    *,
    target: float | None = None,
    scan_id: str | int | None = None,
    scan_col: str = "scan_id",
    direction_col: str | None = "direction",
    time_col: str | None = None,
    max_gap: float | None = None,
    time_unit: Literal["D", "h", "m", "s", "ms", "us", "ns"] | None = None,
    delimiter: str | None = None,
    output_path: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Select an acquired scan via ``DataSplitter.select_scan`` without interpolation."""
    path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    df = _load_dataframe(path, delimiter=delimiter)

    resolved_scan_id: Any = scan_id
    if scan_id is not None and scan_col in df.columns:
        # Match numeric scan_id cleanly if CSV parsed scan_col as int/float
        if pd.api.types.is_integer_dtype(df[scan_col]) and isinstance(scan_id, str):
            try:
                resolved_scan_id = int(scan_id)
            except ValueError:
                resolved_scan_id = scan_id

    selected_df, metadata = DataSplitter.select_scan(
        df,
        parameter=parameter,
        target=target,
        scan_col=scan_col,
        scan_id=resolved_scan_id,
        direction_col=direction_col if (direction_col and direction_col in df.columns) else None,
        time_col=time_col,
        max_gap=max_gap,
        time_unit=time_unit,
    )

    saved_path: str | None = None
    if output_path is not None:
        out = _resolve_path(output_path, root_dir=root_dir, must_exist=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        selected_df.to_csv(out, index=False)
        saved_path = str(out)

    return _json_safe(
        {
            "file_path": str(path),
            "selected_rows": len(selected_df),
            "metadata": dict(metadata),
            "saved_path": saved_path,
        }
    )


def analyze_sweep_symmetrization(
    file_path: str,
    field_col: str,
    value_cols: str | Sequence[str],
    *,
    neutral_point: float = 0.0,
    mode: Literal["sym", "antisym", "both"] = "both",
    delimiter: str | None = None,
    output_path: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Symmetrize/antisymmetrize magnetotransport data using ``pyomnix.utils.data.symmetrize``."""
    path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    df = _load_dataframe(path, delimiter=delimiter)
    cols = [value_cols] if isinstance(value_cols, str) else list(value_cols)
    missing = [c for c in [field_col, *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s) {missing}. Available: {list(df.columns)}")

    sym_df, antisym_df = symmetrize(df, field_col, cols, neutral_point=neutral_point)

    if mode == "sym":
        combined = sym_df
    elif mode == "antisym":
        combined = antisym_df
    else:
        combined = pd.concat([sym_df, antisym_df.drop(columns=[field_col])], axis=1)

    saved_path: str | None = None
    if output_path is not None:
        out = _resolve_path(output_path, root_dir=root_dir, must_exist=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out, index=False)
        saved_path = str(out)

    summary_cols: dict[str, dict[str, Any]] = {}
    for col in combined.columns:
        if col == field_col:
            continue
        vals = combined[col].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        summary_cols[str(col)] = {
            "min": float(np.min(finite)) if len(finite) else None,
            "max": float(np.max(finite)) if len(finite) else None,
            "mean": float(np.mean(finite)) if len(finite) else None,
            "zero_field_value": float(finite[0]) if len(finite) else None,
            "max_field_value": float(finite[-1]) if len(finite) else None,
        }

    return _json_safe(
        {
            "file_path": str(path),
            "field_col": field_col,
            "neutral_point": neutral_point,
            "mode": mode,
            "points": len(combined),
            "field_range": [
                float(combined[field_col].min()) if len(combined) else None,
                float(combined[field_col].max()) if len(combined) else None,
            ],
            "columns": list(combined.columns),
            "statistics": summary_cols,
            "saved_path": saved_path,
        }
    )


def summarize_plateau_events(
    file_path: str,
    *,
    value_col: str = "I_read",
    plateau_col: str | None = None,
    atol: float = 0.0,
    event_col: str = "pulse_id",
    group_cols: Sequence[str] = ("cycle_id", "pulse_id"),
    metadata_cols: Sequence[str] = (),
    tail: int | None = None,
    time_window: tuple[float, float] | None = None,
    time_col: str = "time_since_pulse_s",
    delimiter: str | None = None,
    output_path: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Optionally label consecutive plateaus and summarize events via ``pyomnix.utils.events``."""
    path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    df = _load_dataframe(path, delimiter=delimiter)

    if plateau_col is not None:
        df = label_plateaus(df, plateau_col, atol=atol, event_col=event_col)

    summary_df = summarize_events(
        df,
        value_col=value_col,
        group_cols=tuple(group_cols),
        metadata_cols=tuple(metadata_cols),
        tail=tail,
        time_window=time_window,
        time_col=time_col,
    )

    saved_path: str | None = None
    if output_path is not None:
        out = _resolve_path(output_path, root_dir=root_dir, must_exist=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out, index=False)
        saved_path = str(out)

    return _json_safe(
        {
            "file_path": str(path),
            "event_count": len(summary_df),
            "columns": list(summary_df.columns),
            "events_preview": summary_df.head(_MAX_PREVIEW_ROWS).to_dict(orient="records"),
            "saved_path": saved_path,
        }
    )


def compute_branch_difference(
    left_path: str,
    right_path: str,
    *,
    x_col: str,
    y_col: str,
    method: Literal["exact", "nearest", "linear"] = "linear",
    tolerance: float = 0.0,
    delimiter: str | None = None,
    output_path: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Subtract two strictly monotonic branches via ``pyomnix.utils.events.branch_difference``."""
    lpath = _resolve_path(left_path, root_dir=root_dir, must_exist=True)
    rpath = _resolve_path(right_path, root_dir=root_dir, must_exist=True)
    left_df = _load_dataframe(lpath, delimiter=delimiter)
    right_df = _load_dataframe(rpath, delimiter=delimiter)

    diff_df = branch_difference(
        left_df,
        right_df,
        x=x_col,
        y=y_col,
        method=method,
        tolerance=tolerance,
    )

    diff_col = f"{y_col}_difference"
    diff_vals = diff_df[diff_col].to_numpy(dtype=float)

    saved_path: str | None = None
    if output_path is not None:
        out = _resolve_path(output_path, root_dir=root_dir, must_exist=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        diff_df.to_csv(out, index=False)
        saved_path = str(out)

    return _json_safe(
        {
            "left_path": str(lpath),
            "right_path": str(rpath),
            "method": method,
            "rows": len(diff_df),
            "diff_col": diff_col,
            "difference_stats": {
                "min": float(np.min(diff_vals)) if len(diff_vals) else None,
                "max": float(np.max(diff_vals)) if len(diff_vals) else None,
                "mean": float(np.mean(diff_vals)) if len(diff_vals) else None,
                "std": float(np.std(diff_vals, ddof=1)) if len(diff_vals) > 1 else None,
                "max_abs": float(np.max(np.abs(diff_vals))) if len(diff_vals) else None,
            },
            "saved_path": saved_path,
        }
    )


def inspect_grid_file(
    file_path: str,
    *,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect a saved PyOmnix/pyflexlab ``GridData`` ``.npz`` archive."""
    path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    grid = GridData.load(path)
    z = grid.z
    finite_z = z[np.isfinite(z)]

    return _json_safe(
        {
            "file_path": str(path),
            "shape": list(grid.shape),
            "x_axis": {
                "length": len(grid.x),
                "min": float(np.min(grid.x)),
                "max": float(np.max(grid.x)),
            },
            "y_axis": {
                "length": len(grid.y),
                "min": float(np.min(grid.y)),
                "max": float(np.max(grid.y)),
            },
            "valid_cells": int(grid.valid.sum()),
            "measured_cells": int((grid.counts > 0).sum()),
            "total_visits": len(grid.path),
            "coverage": float(grid.coverage),
            "complete": bool(grid.complete),
            "has_calibrated_coordinates": grid.coordinates is not None,
            "z_stats": {
                "finite_count": len(finite_z),
                "min": float(np.min(finite_z)) if len(finite_z) else None,
                "max": float(np.max(finite_z)) if len(finite_z) else None,
                "mean": float(np.mean(finite_z)) if len(finite_z) else None,
                "std": float(np.std(finite_z, ddof=1)) if len(finite_z) > 1 else None,
                "p05": float(np.percentile(finite_z, 5)) if len(finite_z) else None,
                "p50": float(np.percentile(finite_z, 50)) if len(finite_z) else None,
                "p95": float(np.percentile(finite_z, 95)) if len(finite_z) else None,
            },
        }
    )


def _resolve_palette_colors(palette: str | None, count: int) -> list[Any]:
    if palette is None:
        return list(PRESETS[0].colors)
    query = palette.strip().lower()
    for preset in PRESETS:
        if preset.name.lower() == query or query in preset.name.lower():
            if count in (2, 3, 4, 5):
                return list(preset.colors_for(count))
            return list(preset.colors)
    for key, val in color_preset.Presets.items():
        if key.lower() == query:
            return list(val)
    raise ValueError(
        f"Unknown palette {palette!r}. Call list_palettes() to view available preset names."
    )


def list_palettes(
    *,
    category: str | None = None,
    count: int | None = None,
) -> dict[str, Any]:
    """List curated PyOmnix publication and theme colour palettes."""
    if count is not None and count not in (2, 3, 4, 5):
        raise ValueError("count must be one of 2, 3, 4, 5 when specified.")

    cat_filter = category.strip().lower() if category else None
    discrete: list[dict[str, Any]] = []
    for preset in PRESETS:
        if cat_filter and cat_filter not in preset.category.lower():
            continue
        colors = list(preset.colors_for(count)) if count is not None else list(preset.colors)
        discrete.append(
            {
                "name": preset.name,
                "category": preset.category,
                "colors": colors,
                "note": preset.note,
            }
        )

    gradient_sample_count = count if count is not None else 5
    gradients = [
        {
            "name": g.name,
            "category": g.category,
            "cmap_name": g.cmap_name,
            "colors": list(g.colors_for(gradient_sample_count)),
            "note": g.note,
        }
        for g in GRADIENT_PRESETS
        if not cat_filter or cat_filter in g.category.lower()
    ]

    legacy_presets = {
        k: [f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}" for r, g, b in v]
        for k, v in color_preset.Presets.items()
    }

    return _json_safe(
        {
            "discrete_count": len(discrete),
            "discrete": discrete,
            "gradient_count": len(gradients),
            "gradients": gradients,
            "classic_presets": legacy_presets,
        }
    )


def render_scientific_plot(
    file_path: str,
    *,
    output_path: str,
    kind: Literal["line", "scatter", "candle", "grid_heatmap"] = "line",
    x_col: str | None = None,
    y_cols: str | Sequence[str] | None = None,
    palette: str | None = None,
    cmap: str = "viridis",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    figsize_cm: Sequence[float] = DEFAULT_FIGSIZE_CM,
    dpi: int = PLOT_DPI,
    grid: bool = DEFAULT_GRID,
    delimiter: str | None = None,
    candle_bins: int = 20,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Render a headless, thread-safe publication-grade plot via Matplotlib OO API.

    Uses the non-TeX canvas style without applying global pyplot settings.
    Supports tabular files (``line``, ``scatter``, ``candle``) and saved
    ``GridData`` ``.npz`` archives (``grid_heatmap``).
    """
    src_path = _resolve_path(file_path, root_dir=root_dir, must_exist=True)
    if not Path(output_path).suffix:
        output_path = f"{output_path}.png"
    out_path = _resolve_path(output_path, root_dir=root_dir, must_exist=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if len(figsize_cm) != 2:
        raise ValueError("figsize_cm must be a 2-element sequence (width_cm, height_cm).")
    y_list = []
    if kind != "grid_heatmap" and y_cols is not None:
        y_list = [y_cols] if isinstance(y_cols, str) else list(y_cols)
    fig, ax, params = DataManipulator.init_canvas(
        1, 1, float(figsize_cm[0]), float(figsize_cm[1]),
        headless=True, dpi=dpi, lines_per_fig=max(1, len(y_list)),
    )

    plotted_series: list[str] = []

    if kind == "grid_heatmap":
        gdata = GridData.load(src_path)
        xx, yy = gdata.mesh()
        mesh = ax.pcolormesh(xx, yy, gdata.z, cmap=cmap, shading="auto")
        fig.colorbar(mesh, ax=ax)
        ax.set_xlabel(xlabel or "x")
        ax.set_ylabel(ylabel or "y")
        plotted_series = ["z"]
    else:
        df = _load_dataframe(src_path, delimiter=delimiter)
        if not x_col:
            raise ValueError(f"x_col is required for kind={kind!r}.")
        if y_cols is None:
            raise ValueError(f"y_cols is required for kind={kind!r}.")
        missing = [c for c in [x_col, *y_list] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing column(s) {missing}. Available: {list(df.columns)}")

        colors = _resolve_palette_colors(palette, max(2, min(5, len(y_list))))
        x_vals = pd.to_numeric(df[x_col], errors="coerce")

        if kind == "candle":
            if len(y_list) != 1:
                raise ValueError("kind='candle' expects a single y column.")
            y_col = y_list[0]
            candle_df = scatter_to_candle(df, x_col=x_col, y_col=y_col, num_bins=candle_bins)
            if not candle_df.empty:
                xs = candle_df["x"].to_numpy(dtype=float)
                lows = candle_df["low"].to_numpy(dtype=float)
                highs = candle_df["high"].to_numpy(dtype=float)
                starts = candle_df["start"].to_numpy(dtype=float)
                ends = candle_df["end"].to_numpy(dtype=float)
                widths = candle_df["width"].to_numpy(dtype=float)
                style = params[0, 0, 0]
                ax.vlines(
                    xs, lows, highs, color=colors[0],
                    linewidth=style["linewidth"], alpha=style["alpha"],
                )
                bottoms = np.minimum(starts, ends)
                heights = np.maximum(np.abs(ends - starts), 1e-12)
                bar_colors = [
                    colors[0] if e >= s else colors[1 % len(colors)]
                    for s, e in zip(starts, ends, strict=True)
                ]
                ax.bar(
                    xs,
                    heights,
                    bottom=bottoms,
                    width=widths,
                    color=bar_colors,
                    edgecolor=colors[0],
                    linewidth=style["markeredgewidth"],
                    alpha=style["alpha"],
                    label=f"{y_col} (candle)",
                )
            plotted_series = [y_col]
        else:
            for idx, y_col in enumerate(y_list):
                y_vals = pd.to_numeric(df[y_col], errors="coerce")
                style = params[0, 0, idx]
                style["label"] = y_col
                if palette is not None or len(y_list) > 1:
                    style["color"] = colors[idx % len(colors)]
                if kind == "line":
                    ax.plot(x_vals, y_vals, **style)
                else:
                    # Scatter sizes are areas in pt². Use the series color for hollow outlines.
                    ax.scatter(
                        x_vals, y_vals, marker=style["marker"],
                        s=style["markersize"] ** 2, facecolors=style["markerfacecolor"],
                        edgecolors=style["color"], linewidths=style["markeredgewidth"],
                        alpha=style["alpha"], label=y_col,
                    )
                plotted_series.append(y_col)

        ax.set_xlabel(xlabel or x_col)
        ax.set_ylabel(ylabel or (", ".join(y_list) if len(y_list) <= 2 else "Value"))
        if len(plotted_series) > 1 or kind == "candle":
            ax.legend(edgecolor="black", prop=LEGEND_FONT)

    if title:
        ax.set_title(title)
    DataManipulator.polish_axes(ax, grid=grid and kind != "grid_heatmap")
    style_figure_text(fig)
    with _SAVEFIG_LOCK:
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

    return _json_safe(
        {
            "source_path": str(src_path),
            "output_path": str(out_path),
            "kind": kind,
            "series": plotted_series,
            "dpi": dpi,
            "size_bytes": out_path.stat().st_size,
        }
    )
