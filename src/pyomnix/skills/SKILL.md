---
name: pyomnix
description: Use PyOmnix to check batches of experimental data, compare curves across files, split field sweeps, analyze magnetotransport or pulse measurements, reconstruct scan grids, and make scientific plots. Also use for PyOmnix CLI, MCP and embedded model API integration.
---

# PyOmnix for local scientific work

Use the project's Python environment. The scientific functions and `pyomnix-data` run locally without model credentials or an MCP server. Use an already configured MCP connection when convenient. For custom analysis or multi-panel figures, call Python directly.

## Choose a workflow

| Task | CLI command or Python entry point | Check before proceeding |
|---|---|---|
| Understand a file | `inspect` | Column names, units, missing values, acquisition order |
| Check a batch of tables | `dataset` | Common columns, invalid values, repeats and sweep directions |
| Overlay runs and save a reproducible plot | `compare` | Choose explicit inputs, verify equal units and provide one label per file |
| Separate field sweeps | `sweeps` | Direction, endpoints and row counts of each branch |
| Select a real scan | `select-scan` | Actual parameter, drift and number of segments |
| Separate even and odd signals | `symmetrize` | One strictly monotonic segment and overlap on both sides of the center |
| Compare branches | `branch-diff` | Sign is left minus right, record the matching method |
| Summarize pulses | `events` | Group IDs and sample counts in the selected window |
| Check a saved 2D scan | `grid` | Coverage, visits, missing cells and calibrated coordinates |
| Preview a plot | `plot` and `palettes` | Check valid and excluded point counts for every series |
| Prepare a static figure | `DataManipulator.init_canvas` or `init_mosaic_canvas` | Dimensions in cm, units, labels, panel alignment |
| Interactive Plotly or live Dash request | `DataManipulator.live_plot_init` | Use when the user asks for interactivity |

```bash
pyomnix-data inspect sweep.csv --sample-rows 3
pyomnix-data sweeps sweep.csv --field-col B
pyomnix-data palettes --query Nature --count 4 --limit 2
pyomnix-data plot sweep.csv --x-col B --y-cols Rxx --output results/preview.png
```

If the launcher is unavailable in the selected environment, use `python -m pyomnix.mcp.cli` with the same arguments. Use `--root DIR` before the command to resolve all file arguments under DIR. Check the exit code. Success returns JSON on stdout. On failure read the final error on stderr.

## Keep results traceable

- Inspect before transforming. Preserve acquisition order and distinguish measured points from interpolation. Confirm units from the file or experiment context.
- Write derived files to new paths. Use `--overwrite` or `overwrite=True` only for an intended replacement of a previous result. Inputs to the current tool are protected even then.
- Check reported ranges and missing points. For a plot, inspect the saved image. Report output paths and any processing choices that affect the interpretation.

## Read only the relevant guide

Over MCP, use `pyomnix://skill/<filename>` for these files, e.g. `pyomnix://skill/examples.md`.

- [examples.md](examples.md) for batch checks, overlays, standalone replotting and recipes from raw sweeps to a two-panel figure, scan selection, pulse statistics and grid reconstruction.
- [reference.md](reference.md) for imports, CLI and MCP names, parameters, smoothing, units and plotting conventions.
- [ai-api.md](ai-api.md) for applications that explicitly call model providers, build downstream servers or embed AI sessions.
