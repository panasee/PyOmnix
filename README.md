# PyOmnix

[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

PyOmnix helps scientists and local agents inspect experimental data, separate sweeps, analyze measurements and produce publication figures. The Python tools and JSON CLI work without an LLM, API keys or a running MCP server.

## Overview

PyOmnix provides:

- **Scientific Data Processing**: Field-sweep detection & splitting (`DataSplitter`), acquired scan selection, 2D scan grids (`GridData`), magnetotransport symmetrization, plateau/event statistics (`utils.events`), and `pyflexlab` measurement integration.
- **Publication & Live Plotting**: Matplotlib (TeX/PGF/mosaic/curated palettes) and Plotly/Dash live plots (`DataManipulator`).
- **Desktop GUIs** (`pyomnix[gui]`): PyQt6 EasyData explorer (`gui_easy_data`) and Color Palette Workbench (`gui_pan_color`).
- **Agent-Native MCP Base & CLI** (`pyomnix.mcp`): Composable MCP server foundation (`create_base_mcp_server`, `register_pyomnix_tools`) for PyOmnix and downstream libraries like `pyflexlab`, standalone scientific MCP server (`pyomnix-mcp`), JSON CLI (`pyomnix-data`), and packaged Agent Skills (`pyomnix-skill`).
- **Reusable AI Foundation** (`pyomnix[ai]`): Domain-agnostic PydanticAI v2 base layer (6 model providers + role profiles + `FallbackModel`, persistent multi-turn `AISession` with JSON/SQLite stores & streaming, hardware safety `@guarded_tool` / `ToolPolicy` / approval loops, JSONL `AuditLogger`, subagent delegation `agent_as_tool`, in-process `pyomnix_function_toolset`) plus ready-to-use scientific workflows.

## Installation

### Core (lightweight scientific data & plotting)

```bash
pip install pyomnix
```

### Optional extras

```bash
# Embedded AI workflows (PydanticAI v2 + multi-provider SDKs)
pip install "pyomnix[ai]"

# Scientific MCP server (stdio / HTTP)
pip install "pyomnix[mcp]"

# GUI support (PyQt6 + WebEngine)
pip install "pyomnix[gui]"

# Optional Google Drive fsspec backend
pip install "pyomnix[gdrive]"

# Notebook / Jupyter support
pip install "pyomnix[notebook]"

# All optional features
pip install "pyomnix[all]"

# Development toolchain
pip install -e ".[dev]"
```

## Quick Start

### Local agents

Run one installer command from the project where the agent will analyze data.

```bash
pyomnix-skill install --target codex
pyomnix-skill install --target antigravity
```

Start with the [task guide](src/pyomnix/skills/SKILL.md) and the [worked examples](src/pyomnix/skills/examples.md). Use Python for custom multi-panel figures and the CLI for compact summaries. For MCP clients, install `pyomnix[mcp]` and launch `pyomnix-mcp --root DIR` over stdio.

The file tools in `pyomnix.mcp` require a new output path by default. The comparison bundle always needs a new directory. Use `--overwrite` or `overwrite=True` to replace a previous result. Inputs to the current tool are protected, including their filesystem aliases. Check the exit code and parse stdout as JSON on success. On failure read the last error on stderr.

The existing `pyomnix.utils.symmetrize` keeps its original grid and endpoint behavior for manual scripts. For analysis restricted to the shared field range, including shifted centers, use `pyomnix.mcp.analyze_sweep_symmetrization`. See the [field conventions](src/pyomnix/skills/reference.md).

### Scientific Data & Logging

```python
from pyomnix import DataManipulator, get_logger, setup_logger

setup_logger()
logger = get_logger(__name__)

dm = DataManipulator(1)
# dm.load_dfs(loc=0, data_in="data.csv")
# dfs = dm.get_datas(loc=0)
```

### Agent-Native Scientific CLI & MCP

```bash
# JSON inspection / sweep splitting / plotting for agents or shell pipelines
pyomnix-data inspect sweep.csv
pyomnix-data sweeps sweep.csv --field-col B --split-output-dir ./splits
pyomnix-data plot sweep.csv --x-col B --y-cols Rxx --output figure.png

# Check a batch, then overlay selected files in a new result directory
pyomnix-data dataset scans --x-col B --y-col Rxx
pyomnix-data compare scans/cold.csv scans/warm.csv --x-col B --y-col Rxx --output-dir overlay
python overlay/analysis.py replot

# Launch MCP stdio server for Antigravity / Claude Code / Codex / any MCP client
pyomnix-mcp --root /path/to/lab/data

# Find a small set of matching palettes
pyomnix-data palettes --query Nature --count 4 --limit 2
```

### Embedded AI Workflows (`pyomnix[ai]`)

Configure via environment variables / `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `OPENAI_COMPATIBLE_BASE_URL`, etc.) or optional `{OMNIX_PATH}/api_config.json`:

```python
from pyomnix.ai import evaluate_measurement_sync, review_plot_sync
from pyomnix.mcp import inspect_tabular_file

# Inspect a Matplotlib/Plotly figure or PNG image with structured output
review = review_plot_sync("gemini:gemini-2.5-flash", "hall_sweep.png")

# Evaluate a measurement snapshot for closed-loop pyflexlab control
summary = inspect_tabular_file("hall_sweep.csv")
decision = evaluate_measurement_sync("deepseek:deepseek-chat", summary)
```

## CLI Entry Points

- `gui_pan_color`: Launch the color palette workbench.
- `gui_easy_data`: Launch the PyQt6 EasyData GUI.
- `pyomnix-mcp`: Launch the PyOmnix scientific MCP server (stdio / HTTP).
- `pyomnix-data`: JSON CLI for scientific file inspection, sweep splitting, symmetrization, grids, and headless plotting.
- `pyomnix-skill`: Install packaged PyOmnix Agent Skill files into Antigravity, Claude Code, Codex, Gemini, or custom directories.

## Project Structure

- `src/pyomnix/data_process/`: Data loading, sweep splitting, plotting, palette presets, and PyQt6 GUI tools.
- `src/pyomnix/utils/`: Reusable data (`GridData`, `symmetrize`, `scatter_to_candle`), events, math, plot, env, file, and optional gdrive utilities.
- `src/pyomnix/ai/`: Shared PydanticAI v2 AI foundation (`config`, `models`, `media`, `session`, `safety`, `audit`, `core`) and scientific presets (`scientific`).
- `src/pyomnix/mcp/`: Composable MCP server base (`base`), pure-Python scientific tools (`tools`), standalone server (`server`), and JSON CLI (`cli`).
- `src/pyomnix/skills/`: Packaged Agent Skill documentation (`SKILL.md`, `reference.md`, `examples.md`, `ai-api.md`) and sync CLI (`pyomnix-skill`).
- `src/pyomnix/omnix_logger.py`: Logging framework used across the project.
- `src/pyomnix/pltconfig/`: Plotting and color configuration assets.

## Development

```bash
# Lint
ruff check .

# Run tests
pytest
```

## Requirements

- Python `>=3.12`

See [pyproject.toml](pyproject.toml) for the complete dependency list.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
