# Local scientific API reference

## Calling the tools

The CLI and MCP functions below are importable from `pyomnix.mcp` with the core package. Pass `root_dir=...` to constrain files. Use `pyomnix-data COMMAND --help` for CLI options. The standalone server needs `pyomnix[mcp]`. Start it with `pyomnix-mcp --root DIR` over stdio and read `pyomnix://skill` for the task guide.

| CLI | Python and MCP | Arguments and results |
|---|---|---|
| `inspect` | `inspect_tabular_file` | `file_path`, optional `delimiter` and `sample_rows` (0–25). Returns `columns`, `column_stats`, `head` and `tail`. Excel and Parquet need the corresponding pandas engine. |
| `dataset` | `inspect_dataset` | `file_paths` is a list of files or one directory. Supply `x_col` and `y_col` to count finite pairs, repeated X values and excluded rows. |
| `compare` | `compare_series` | Ordered `file_paths`, shared `x_col`, `y_col`, new `output_dir`. Optional `labels`, `xlabel`, `ylabel`, `palette`, `delimiter`. The result includes `series` summaries and `output_dir`. |
| `sweeps` | `detect_sweeps` | `field_col`, `min_points`, optional `smoothing_window`. Segment positions are zero-based with exclusive end. `split_output_dir` exports all branches. Use returned `saved_path` values. |
| `select-scan` | `select_acquired_scan` | `parameter` plus exactly one of `target` or `scan_id`. Targets match the closest scan mean. Ties and out-of-range targets raise. Use `time_unit="s"` for elapsed seconds with `max_gap`. |
| `symmetrize` | `analyze_sweep_symmetrization` | `field_col`, `value_cols`, `neutral_point`, `mode` of `sym`, `antisym` or `both`. Output suffixes are `_sym` and `_antisym`. |
| `events` | `summarize_plateau_events` | `value_col`, `group_cols`, optional `plateau_col` with `atol`, `metadata_cols`. Choose `tail` or inclusive `time_window` with `time_col`. Preview is limited to 25 events. |
| `branch-diff` | `compute_branch_difference` | `left_path`, `right_path`, `x_col`, `y_col` and `method` of `exact`, `nearest` or `linear`. Pass one strictly monotonic branch per file. |
| `grid` | `inspect_grid_file` | GridData NPZ. Compare `valid_cells`, `measured_cells` and `z_stats.finite_count`. Missing, excluded and measured NaN are different states. |
| `plot` | `render_scientific_plot` | `output_path`, `x_col`, `y_cols` for line, scatter or candle. For `kind="grid_heatmap"` use a GridData NPZ. Options include `figsize_cm`, `dpi`, `grid`, `candle_bins`. Check `points` per series. |
| `palettes` | `list_palettes` | `query` matches a name substring, `category` filters groups, `count` requests 2–5 colors in curated palettes, `limit` caps the total number of matches. |

Directory inspection reads supported tables directly in that directory, in sorted order. Explicit lists preserve order. Missing requested columns are reported per file. Parse failures stop the operation. Use an explicit list when only part of a folder is relevant. No model analyzes the files.

`dataset` and `compare` are available via Python, the CLI and MCP. They do not expand the embedded model's default in-process toolset.

CSV transforms return a summary unless an `output_path` is supplied (`--output` on CLI). Sweep splitting uses `--split-output-dir`. Explicit overwrite is optional for existing results. CLI options use hyphens, e.g. `--time-window 0.2 0.5 --time-col elapsed_s` and `--figsize-cm 12 8 --no-grid`.

## In-memory processing

```python
from pyomnix import DataManipulator
from pyomnix.data_process import DataSplitter, ScanMetadata, SweepSegment
from pyomnix.utils import GridData, branch_difference, label_plateaus, scatter_to_candle
from pyomnix.utils import summarize_events
from pyomnix.utils.data import (
    aggregate_by_distance, extract_longest_monotonic_segment,
    identify_direction, smooth_irregular_series,
)
from pyomnix.utils.math import convert_unit, get_unit_factor_and_texname
```

- `DataSplitter().detect_sweep_segments(df, field_col="B")` finds candidate reversals. Check the endpoints before using `split_dataframe_by_segments`. Noise or a dwell can shift the detected boundary.
- For shared-domain analysis call `pyomnix.mcp.analyze_sweep_symmetrization(path, "B", ["Rxx", "Rxy"], neutral_point=c)`. Supply a strictly increasing or decreasing field in acquisition order. If `_plot_segment` is present, select one segment with no missing labels. Split reversals before analysis. Sorting a round trip would mix physical branches.
- At output field `c+d` the tool pairs `c+d` and `c-d` using linear interpolation in their shared domain. Even is half the sum and odd is half the right-minus-left difference. A measured center contributes at d=0. No extrapolation. The summary distinguishes field zero from the chosen center. Missing entries are null. Existing manual scripts using `pyomnix.utils.symmetrize` keep the legacy two-frame result. That function omits the center, reflects about zero and extends endpoint values outside the overlap. Do not use it for shifted centers.
- `aggregate_by_distance(df.copy(), "B", threshold, method="avg")` groups adjacent rows by successive jumps. Pass a copy because the function adds a grouping column. Check that grouping across reversals is physically justified.
- `smooth_irregular_series(df, x_col="B", y_col="R", method="lowess", frac=0.08)` fits local trends. Alternatively use `method="bin_median"` and `num_bins`. Keep raw data for comparison and report the smoothing parameters.
- `DataManipulator(1).plot_parameter_series(frames, temperatures, x="B", y="R", ax=ax, colorbar_label="T (K)")` uses one normalization for lines and colorbar. Match one numeric value to each frame.
- `DataManipulator.init_canvas(rows, cols, width_cm, height_cm)` returns `fig, axes, params`. A single panel gives one axis. For irregular layouts, use `init_mosaic_canvas([["a","b"],["c","c"]], 16, 12)` and address the axes by key. `polish_axes` and `label_subplots` handle styling and lettering.
- Use `GridData.load(path)` to resume a saved grid. For a new grid `mapping_grid` expects one branch, rows along y and columns along x. Supply planned axes to preserve entirely missing rows or columns.
