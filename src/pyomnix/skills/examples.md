# Local analysis recipes

Each example starts in a directory containing the named input. Adapt the column names and units to the actual experiment. Run with the project interpreter and use `MPLBACKEND=Agg` for headless Matplotlib.

## Compare measured curves from several files

For two files with the same field and resistance units, check the batch first. Use a list of files instead of the folder when it contains unrelated data.

```bash
pyomnix-data dataset scans --x-col B --y-col Rxx
pyomnix-data compare scans/cold.csv scans/warm.csv --x-col B --y-col Rxx --labels "2 K" "10 K" --xlabel "B (T)" --ylabel "Rxx (Ohm)" --output-dir results/overlay
```

Review `missing_columns`, `null_counts`, `excluded_rows`, `duplicate_rows` and `x_trend`. Repeated fields may be real revisits. No deduplication or resampling is performed. Each curve follows acquisition order with interruptions at invalid pairs and changes of `_plot_segment`. Split or select branches first if the experiment requires it.

`results/overlay` must be new. It contains a PNG and PDF, `processed_data.csv` with zero-based source, row and segment indices, `metadata.json` with absolute source paths, checksums, options, the scientific plot style and software versions, and `analysis.py`. Check the recorded paths before sharing.

The initial export runs the same script in a separate process to isolate notebook settings. The script checks the processed CSV checksum and redraws the saved points with Python 3.12+, pandas and Matplotlib. It does not rerun raw-data processing or require PyOmnix, original files or model credentials. Match the recorded software versions and installed fonts for pixel-level comparisons.

```bash
python results/overlay/analysis.py results/replot
```

## Field sweep to two-panel figure

Use for a full up/down cycle in `sweep.csv` with field `B` in tesla and resistances `Rxx` and `Rxy` in ohms. Keep the two branches separate. Inspect the detected endpoints for noise, dwell and reversals before interpreting results. This example exports both branches and plots the single increasing branch.

```python
from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt
from pyomnix import DataManipulator as DM
from pyomnix.mcp import analyze_sweep_symmetrization, detect_sweeps, inspect_tabular_file

src = "sweep.csv"
info = inspect_tabular_file(src, sample_rows=2)
print(info["columns"], info["rows"])
result = detect_sweeps(src, "B", min_points=10, split_output_dir="results/branches")
print(result["segments"])
up, = [s for s in result["segments"] if s["direction"] == "up"]
summary = analyze_sweep_symmetrization(
    up["saved_path"], "B", ["Rxx", "Rxy"], output_path="results/even_odd.csv"
)
print(summary["field_range"], summary["statistics"])
data = pd.read_csv(summary["saved_path"])
fig, axes, _ = DM.init_canvas(1, 2, 17, 7, sub_adj=(0.13, 0.19, 0.97, 0.86, 0.55, 0.2))
panels = [
    ("Rxx_sym", r"$R_{xx}^{\mathrm{even}}$ (Ω)", "#345C94"),
    ("Rxy_antisym", r"$R_{xy}^{\mathrm{odd}}$ (Ω)", "#AD4829"),
]
for ax, (col, label, color) in zip(axes, panels, strict=True):
    ax.plot(data["B"], data[col], color=color)
    ax.set(xlabel="$B$ (T)", ylabel=label)
    DM.polish_axes(ax)
DM.label_subplots(axes, ["a", "b"])
for ext in ("png", "pdf"):
    with Path(f"results/transport.{ext}").open("xb") as output:
        fig.savefig(output, format=ext, dpi=300)
plt.close(fig)
```

For multiple up sweeps, choose the intended segment by its acquisition index. At a measured center the odd component should be zero for finite data. Check the overlap before comparing curves or reporting extrema.

## Select an acquired temperature scan and check gaps

Assume `scans.csv` has `scan_id`, `T` in kelvin, `direction`, `elapsed_s`, `B` and `Rxx`. Here a 5-second gap is significant for the example sampling cadence. Choose the threshold from the real experiment.

```bash
pyomnix-data select-scan scans.csv --parameter T --target 4.2 --time-col elapsed_s --time-unit s --max-gap 5 --output results/scan.csv
pyomnix-data plot results/scan.csv --x-col B --y-cols Rxx --figsize-cm 12 8 --no-grid --output results/scan.png
```

Read `metadata.actual`, `minimum`, `maximum` and `segments`. Lines break at `_plot_segment` changes and nonfinite pairs. In custom Matplotlib code use one line per segment and preserve gaps within each segment.

## Summarize pulse responses

Choose the time interval after instrument settling. This example assumes existing cycle and pulse IDs and seconds relative to each pulse.

```bash
pyomnix-data events pulses.csv --value-col I_read --group-cols cycle_id pulse_id --time-col time_since_pulse_s --time-window 0.2 0.5 --output results/events.csv
```

If the file only has a voltage staircase, use `--plateau-col V_pulse --group-cols pulse_id` to label consecutive plateaus. Check `n_samples`. A single sample cannot estimate sample standard deviation.

## Reconstruct a 2D scan

Use one branch of `map.csv` with columns `B`, `Vg` and `Rxx`. Pass planned axes via `x_values` and `y_values` if complete rows or columns are missing. Verify units before labeling.

```python
import pandas as pd
from matplotlib import pyplot as plt
from pyomnix import DataManipulator

dm = DataManipulator(1)
grid = dm.mapping_grid("B", "Vg", "Rxx", data_df=pd.read_csv("map.csv"))
print(grid.shape, grid.coverage)
fig, ax, _ = dm.init_canvas(1, 1, 12, 9)
dm.plot_mapping(grid=grid, fig=fig, ax=ax)
ax.set(xlabel="B (T)", ylabel="Gate voltage (V)")
fig.axes[-1].set_ylabel("Rxx (Ω)")
with open("map.png", "xb") as output:
    fig.savefig(output, format="png", dpi=200, bbox_inches="tight")
plt.close(fig)
```
