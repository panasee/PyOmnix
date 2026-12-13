---
name: pyomnix
description: Use PyOmnix as a scientific data/plotting toolkit and as the shared AI & MCP foundation for PyOmnix, pyflexlab, and downstream libraries. Covers DataManipulator, DataSplitter, GridData, utils.events, pyomnix.ai (PydanticAI v2 sessions, hardware safety approvals, fallback models, JSONL audit, subagent delegation), and pyomnix.mcp (composable MCP server base, 9 scientific tools, JSON CLI).
---

# PyOmnix Skill

PyOmnix serves two roles:
1. **Scientific Data & Visualization Toolkit**: experimental sweep splitting, 2D scan grids, magnetotransport processing, publication Matplotlib/Plotly plotting, and PyQt6 GUIs.
2. **Shared AI & MCP Foundation**: reusable PydanticAI v2 + MCP SDK v2 base layer designed for `pyomnix`, `pyflexlab`, and other downstream libraries.

## Installation Profiles

```bash
pip install pyomnix                # Core scientific data + Matplotlib/Plotly plotting
pip install "pyomnix[ai]"          # Embedded AI foundation (PydanticAI v2 + 6 providers)
pip install "pyomnix[mcp]"         # Composable MCP server base + pyomnix-mcp
pip install "pyomnix[gui]"         # PyQt6 EasyData & Palette Workbench GUIs
pip install "pyomnix[gdrive]"      # Optional Google Drive fsspec helper
pip install "pyomnix[all]"         # Everything
```

Environment paths: set `OMNIX_PATH` or `PYLAB_DB_LOCAL` (shared with `pyflexlab`).

---

## 1. Agent-Native CLI & Composable MCP Base (`pyomnix.mcp`)

### JSON CLI (`pyomnix-data`)

Logs go to `stderr`; `stdout` is strictly valid JSON:

```bash
pyomnix-data inspect sweep.csv
pyomnix-data sweeps sweep.csv --field-col B --min-points 10 --split-output-dir ./splits
pyomnix-data select-scan scans.csv --parameter T --target 4.2 --output scan_4p2K.csv
pyomnix-data symmetrize sweep.csv --field-col B --value-cols Rxx Rxy --mode both --output sym.csv
pyomnix-data events pulses.csv --value-col I_read --plateau-col V_pulse --group-cols pulse_id
pyomnix-data branch-diff up.csv down.csv --x-col B --y-col Rxx --method linear --output diff.csv
pyomnix-data grid scan_grid.npz
pyomnix-data plot sweep.csv --x-col B --y-cols Rxx Rxy --palette "Nature · 经典" --output fig.png
pyomnix-data palettes --category "期刊风格" --count 4
```

### Standalone & Composable MCP Server (`pyomnix-mcp` / `pyomnix.mcp.base`)

Expose PyOmnix's 9 scientific tools + `pyomnix://skill` resource to Antigravity, Claude Code, Codex, or any MCP client:

```json
{
  "mcpServers": {
    "pyomnix": {
      "command": "pyomnix-mcp",
      "args": ["--root", "/path/to/lab/data"]
    }
  }
}
```

Downstream libraries (such as `pyflexlab`) can build their own MCP server in a few lines and mount PyOmnix's scientific tools directly:

```python
from pyomnix.mcp import configure_stdio_logging, create_base_mcp_server, register_pyomnix_tools

configure_stdio_logging()
server = create_base_mcp_server("pyflexlab", instructions="Lab hardware & analysis MCP")
register_pyomnix_tools(server, root_dir="./lab_data")
```

### Sync Packaged Skill (`pyomnix-skill`)

```bash
pyomnix-skill install --target antigravity  # or claude | codex | gemini
```

---

## 2. Shared AI Foundation (`pyomnix.ai`)

### Providers, Logical Profiles & Resilience

Precedence: **explicit arguments > environment variables / `.env` > optional `{OMNIX_PATH}/api_config.json`**.

| Spec Prefix | Backend | Primary Env Vars |
|---|---|---|
| `openai:<model>` | OpenAI API | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `anthropic:<model>` | Anthropic API | `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` |
| `deepseek:<model>` | DeepSeek API | `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL` |
| `gemini:<model>` | Google Gemini API | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| `google_cloud:<model>` | Vertex AI | `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS` (or `GOOGLE_CLOUD_API_KEY`) |
| `openai_compatible:<model>` | Custom OpenAI-compatible | `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_API_KEY` (or custom key in `api_config.json`) |

- **Profiles**: Set `PYOMNIX_AI_MODEL`, `PYOMNIX_AI_MODEL_FAST`, `PYOMNIX_AI_MODEL_REASONING`, `PYOMNIX_AI_MODEL_VISION`, `PYOMNIX_AI_PROFILE_<ROLE>` (or `"profiles"` in `api_config.json`) and call `create_model("vision")`.
- **Fallback**: `create_fallback_model(["vision", "deepseek:deepseek-chat"])` automatically fails over on transient API errors.

### Multi-Library Foundation Pillars

- **Persistent Sessions (`pyomnix.ai.session`)**: `AISession` + `MemorySessionStore` / `JsonSessionStore` / `SqliteSessionStore`, `session.stream(...)`, `compact_message_history(...)` (never splits tool-call/return pairs).
- **Hardware & State Safety (`pyomnix.ai.safety`)**: `@guarded_tool(risk="hardware", bounds={...}, dry_run=...)`, `ToolPolicy(allow=..., deny=..., require_approval_for=...)`, `run_with_approval`, `cli_approver`, `default_usage_limits(...)`.
- **Audit & Observability (`pyomnix.ai.audit`)**: `AuditLogger` (JSONL trail + token/tool summary) and `RunAuditRecord`.
- **Composition & Delegation (`pyomnix.ai.core`)**: `create_agent(..., allow_approval=True)`, `agent_as_tool(...)` (with parent usage forwarding), `pyomnix_function_toolset(...)` (in-process, zero subprocess overhead), `pyomnix_mcp_toolset(...)`, `load_mcp_config_toolsets(...)`, `run_structured`, `run_batch`.
- **Scientific Presets (`pyomnix.ai.scientific`)**: `review_plot` (`PlotReview`), `evaluate_measurement` (`MeasurementDecision`), `extract_literature_note` (`LiteratureNote`).

---

## 3. Scientific Data Processing & Plotting

- **`DataManipulator`**: `ObjectArray` storage, static Matplotlib (`init_canvas`, `init_subcanvases`, `init_mosaic_canvas`, `polish_axes`, `label_subplots`, `plot_parameter_series`, `mapping_grid`, `plot_mapping`), live Plotly/Dash (`live_plot_init`, `live_plot_update`, `start_saving`, `create_dash`), `gui_pan_color`, `gui_easy_data`.
- **`DataSplitter`**: `detect_sweep_segments`, `split_dataframe_by_segments`, `select_scan`.
- **`utils`**: `GridData` (`save`/`load` `.npz`), `events` (`label_plateaus`, `summarize_events`, `branch_difference`), `data` (`symmetrize`, `scatter_to_candle`, `ObjectArray`, `CacheArray`), `math` (physical constants & SI conversion), `plot`, `files` (`ShPath`).
- **Logging (`omnix_logger`)**: `setup_logger`, `get_logger`, `close_logger`, `TempLogLevel`. Supports `PYOMNIX_LOG_STREAM=stderr` and `PYOMNIX_DISABLE_FILE_LOG=1`.

---

## Additional Resources

- Detailed API signatures: [reference.md](reference.md)
- Concrete code recipes (including `pyflexlab` integration): [examples.md](examples.md)
