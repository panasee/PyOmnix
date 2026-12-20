"""Local, model-free inspection and comparison of experimental tables."""

from __future__ import annotations

import json
import platform
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from . import comparison_plot
from .base import json_safe, resolve_safe_path
from pyomnix.pltconfig import static_style
from pyomnix.utils.math import CM_TO_INCH
from pyomnix.utils.plot import DEFAULT_PLOT_DICT

from .tools import (
    DEFAULT_FIGSIZE_CM,
    DEFAULT_GRID,
    _direction_hint,
    _line_runs,
    _load_dataframe,
    _point_stats,
    _resolve_palette_colors,
)

_TABLE_EXTENSIONS = {".csv", ".tsv", ".txt", ".dat", ".xlsx", ".xls", ".parquet"}


def _sources(
    file_paths: Sequence[str], root_dir: Path | str | None, *, allow_directory: bool
) -> list[Path]:
    if isinstance(file_paths, (str, Path)) or not file_paths:
        raise ValueError("Provide a nonempty list of file paths.")
    paths = [resolve_safe_path(name, root_dir=root_dir) for name in file_paths]
    if allow_directory and len(paths) == 1 and paths[0].is_dir():
        directory = paths[0]
        paths = [
            resolve_safe_path(p, root_dir=directory)
            for p in sorted(directory.iterdir())
            if p.suffix.lower() in _TABLE_EXTENSIONS and p.is_file()
        ]
        if not paths:
            raise ValueError(f"No supported tables in {directory}")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Expected a table file: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate input paths.")
    return paths


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


def inspect_dataset(
    file_paths: Sequence[str],
    *,
    x_col: str | None = None,
    y_col: str | None = None,
    delimiter: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect explicit files or one nonrecursive directory. No files are written."""
    paths = _sources(file_paths, root_dir, allow_directory=True)
    requested = [name for name in (x_col, y_col) if name is not None]
    reports = []
    for path in paths:
        df = _load_dataframe(path, delimiter=delimiter)
        missing = [name for name in requested if name not in df]
        report: dict[str, Any] = {
            "file_path": str(path),
            "rows": len(df),
            "columns": list(df.columns),
            "missing_columns": missing,
            "null_counts": {str(k): n for k, n in df.isna().sum().items() if n},
            "duplicate_rows": int(df.duplicated().sum()),
        }
        if not missing and requested:
            valid = np.ones(len(df), dtype=bool)
            report["numeric"] = {}
            for name in requested:
                values = _numeric(df, name)
                finite = values[np.isfinite(values)]
                valid &= np.isfinite(values)
                report["numeric"][name] = {
                    "invalid": len(df) - len(finite),
                    "range": [finite.min(), finite.max()] if len(finite) else None,
                }
                if name == x_col:
                    report["x_trend"] = _direction_hint(finite) if len(finite) >= 2 else None
                    report["repeated_x"] = len(finite) - len(np.unique(finite))
            report["valid_rows"] = int(valid.sum())
            report["excluded_rows"] = len(df) - int(valid.sum())
        reports.append(report)
    common = set(reports[0]["columns"])
    for report in reports[1:]:
        common.intersection_update(report["columns"])
    return json_safe({
        "file_count": len(paths),
        "common_columns": [col for col in reports[0]["columns"] if col in common],
        "files": reports,
    })


def _comparison_style() -> dict[str, Any]:
    """Snapshot the shared scientific style for replay without importing PyOmnix."""
    return {
        "figsize_inches": [cm * CM_TO_INCH for cm in DEFAULT_FIGSIZE_CM],
        "dpi": static_style.PLOT_DPI,
        "legend": static_style.LEGEND_FONT,
        "line": {k: v for k, v in DEFAULT_PLOT_DICT.items() if k not in ("label", "color")},
        "rc": {
            "font.family": static_style.FONT,
            "font.size": static_style.FONT_SIZE,
            "mathtext.fontset": static_style.MATH_FONT,
            "text.usetex": False,
            "axes.linewidth": static_style.SPINE_WIDTH,
            "axes.grid": DEFAULT_GRID,
            "grid.color": "0.88",
            "grid.linewidth": 0.4,
            "xtick.top": True,
            "ytick.right": True,
            **{
                f"{axis}tick.{key}": value
                for axis in ("x", "y")
                for key, value in {
                    "direction": "in",
                    "major.size": static_style.MAJOR_LENGTH,
                    "major.width": static_style.MAJOR_WIDTH,
                    "minor.size": static_style.MINOR_LENGTH,
                    "minor.width": static_style.MINOR_WIDTH,
                }.items()
            },
        },
    }


def compare_series(
    file_paths: Sequence[str],
    *,
    x_col: str,
    y_col: str,
    output_dir: str,
    labels: Sequence[str] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    palette: str | None = None,
    delimiter: str | None = None,
    root_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Overlay explicitly chosen tables without resampling and export a replayable bundle."""
    import matplotlib
    from matplotlib.colors import to_hex

    paths = _sources(file_paths, root_dir, allow_directory=False)
    dest = resolve_safe_path(output_dir, root_dir=root_dir, must_exist=False)
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    names = [p.stem for p in paths] if labels is None else labels
    if (
        isinstance(names, str)
        or len(names) != len(paths)
        or len(set(names)) != len(paths)
        or any(not name.strip() for name in names)
    ):
        raise ValueError("Provide one unique, nonempty legend label per input.")
    colors = _resolve_palette_colors(palette, len(paths))
    if len(colors) < len(paths):
        raise ValueError(f"Choose a palette with at least {len(paths)} colors.")

    series = []
    tables = []
    for index, path in enumerate(paths):
        checksum = comparison_plot.digest(path)
        df = _load_dataframe(path, delimiter=delimiter)
        if comparison_plot.digest(path) != checksum:
            raise ValueError(f"Input changed while reading: {path}")
        missing = [c for c in (x_col, y_col) if c not in df]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}. Available: {list(df.columns)}")
        x, y = _numeric(df, x_col), _numeric(df, y_col)
        valid = np.isfinite(x) & np.isfinite(y)
        stats = _point_stats(x, y, valid, f"{path.name} ({x_col}, {y_col})")
        runs = _line_runs(valid, df.get("_plot_segment"))
        rows = np.flatnonzero(valid)
        tables.append(pd.DataFrame({
            "source": index, "row": rows,
            "segment": np.repeat(np.arange(len(runs)), [len(run) for run in runs]),
            "x": x[rows], "y": y[rows],
        }))
        series.append({
            "file_path": str(path), "sha256": checksum, "label": names[index],
            "color": to_hex(colors[index]), "segments": len(runs), **stats,
        })

    try:
        package_version = version("pyomnix")
    except PackageNotFoundError:
        # Source-only checkouts have no installed distribution metadata.
        package_version = None
    metadata = json_safe({
        "style": _comparison_style(),
        "x_col": x_col, "y_col": y_col, "delimiter": delimiter, "palette": palette,
        "xlabel": xlabel or x_col, "ylabel": ylabel or y_col, "series": series,
        "versions": {"pyomnix": package_version, "python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
    })
    points = pd.concat(tables, ignore_index=True)
    # Publish only after every file has rendered successfully, on the same filesystem.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        processed = folder / "processed_data.csv"
        points.to_csv(processed, index=False)
        metadata["processed_sha256"] = comparison_plot.digest(processed)
        (folder / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        (folder / "analysis.py").write_bytes(Path(comparison_plot.__file__).read_bytes())
        bundle = folder / "result"
        comparison_plot.draw_comparison(folder, bundle)
        for name in ("processed_data.csv", "metadata.json", "analysis.py"):
            (folder / name).rename(bundle / name)
        bundle.rename(dest)
    return {"output_dir": str(dest), "series": metadata["series"]}
