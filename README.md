# PyOmnix

[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

PyOmnix is a modular Python toolkit for scientific data workflows, publication-grade visualization, and agent-native AI integration.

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

# Launch MCP stdio server for Antigravity / Claude Code / Codex / any MCP client
pyomnix-mcp --root /path/to/lab/data

# Sync packaged SKILL.md into your agent workspace
pyomnix-skill install --target antigravity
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
- `src/pyomnix/skills/`: Packaged Agent Skill documentation (`SKILL.md`, `reference.md`, `examples.md`) and sync CLI (`pyomnix-skill`).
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
