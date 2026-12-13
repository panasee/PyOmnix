# PyOmnix API Reference

Detailed signatures and module reference for PyOmnix's scientific core, AI foundation, and MCP base.

---

## 1. AI Foundation (`pyomnix.ai`, requires `pyomnix[ai]`)

### `pyomnix.ai.config`
- `ProviderEndpoint(api_key=None, base_url=None, project=None, location=None, credentials_path=None, extra_kwargs={})`
- `AISettings.load(*, config_path=None, dotenv_path=None, use_dotenv=True, use_json_config=True) -> AISettings`
- `AISettings.resolve_model_spec(spec_or_profile: str) -> str`
- `AISettings.configured_providers() -> list[str]`

### `pyomnix.ai.models`
- `parse_model_spec(model_spec: str) -> tuple[str, str]`
- `create_model(model_spec, *, settings=None, api_key=None, base_url=None, project=None, location=None, credentials=None, credentials_path=None, provider_name=None, model_settings=None) -> Model`
- `create_fallback_model(model_specs, *, settings=None, model_settings=None, fallback_on=None) -> Model`
- `list_configured_providers(settings=None) -> list[str]`

### `pyomnix.ai.session`
- `SessionStore` protocol + `MemorySessionStore`, `JsonSessionStore(directory)`, `SqliteSessionStore(db_path)`
- `compact_message_history(messages, *, max_messages=40) -> list[ModelMessage]` (tool-pair safe)
- `AISession(agent, *, session_id=None, store=None, audit=None, usage_limits=None, max_history_messages=None, approver=None, default_metadata=None)`
  - `await session.run(prompt, *, files=None, images=None, figures=None, deps=None, approver=None, metadata=None)`
  - `session.run_sync(...)`
  - `async with session.stream(prompt, ...) as stream:`
  - `session.history`, `session.total_usage`, `session.clear()`, `session.export_json(path)`

### `pyomnix.ai.safety`
- `ToolRisk = Literal["read_only", "state_change", "hardware"]`
- `ApprovalRequest`, `ApprovalDecision`, `validate_numeric_bounds(bound_args, bounds)`
- `@guarded_tool(*, risk="state_change", requires_approval=None, bounds=None, dry_run=False, name=None, description=None, sequential=None, timeout=None)`
- `ToolPolicy(*, allow=None, deny=None, require_approval_for=None).wrap(toolset)`
- `default_usage_limits(*, request_limit=25, tool_calls_limit=20, total_tokens_limit=None, cost_limit=None)`
- `run_with_approval(...)` / `run_with_approval_sync(...)` / `cli_approver(requests)`

### `pyomnix.ai.audit`
- `RunAuditRecord`, `extract_usage_dict(obj)`, `extract_tool_calls(messages)`
- `AuditLogger(*, app_name="pyomnix", path=None, persist=True)` — `record(...)`, `summary()`, `read_records(path)`

### `pyomnix.ai.core` & `pyomnix.ai.media`
- `create_agent(model, *, instructions=None, output_type=str, allow_approval=False, deps_type=object, tools=(), toolsets=None, settings=None, model_settings=None, retries=2, name=None)`
- `agent_as_tool(subagent, *, name, description, forward_usage=True, forward_deps=False)`
- `pyomnix_function_toolset(*, root_dir=None, include_tools=None, policy=None)` (in-process)
- `pyomnix_mcp_toolset(*, root_dir=None, python_executable=None)` (stdio MCP)
- `mcp_stdio_toolset(...)`, `mcp_http_toolset(...)`, `load_mcp_config_toolsets(config_path)`
- `run_structured(...)` / `run_structured_sync(...)`, `run_batch(items, worker, *, max_concurrency=4, continue_on_error=True)`
- `load_binary_content(...)`, `figure_to_binary_content(fig, *, fmt="png", dpi=150)`, `build_user_prompt(...)`

### `pyomnix.ai.scientific`
- `PlotReview` + `review_plot(...)` / `review_plot_sync(...)`
- `MeasurementDecision` + `evaluate_measurement(...)` / `evaluate_measurement_sync(...)`
- `LiteratureNote` + `extract_literature_note(...)` / `extract_literature_note_sync(...)`

---

## 2. Composable MCP Base & Scientific Tools (`pyomnix.mcp`)

### `pyomnix.mcp.base`
- `configure_stdio_logging()` — routes logs to stderr and disables stdout banners
- `create_base_mcp_server(name, *, instructions=None)` (requires `pyomnix[mcp]`)
- `resolve_root_dir(root_dir=None, *, env_var="PYOMNIX_MCP_ROOT")`
- `resolve_safe_path(path_str, *, root_dir=None, env_var="PYOMNIX_MCP_ROOT", must_exist=True)`
- `json_safe(value)`

### `pyomnix.mcp.server` & `pyomnix.mcp.tools`
- `register_pyomnix_tools(server, *, root_dir=None, register_skill_resource=True)`
- `create_mcp_server(*, name="pyomnix", root_dir=None)`
- Pure-Python tools: `inspect_tabular_file`, `detect_sweeps`, `select_acquired_scan`, `analyze_sweep_symmetrization`, `summarize_plateau_events`, `compute_branch_difference`, `inspect_grid_file`, `render_scientific_plot`, `list_palettes`
- CLIs: `pyomnix-mcp`, `pyomnix-data`, `pyomnix-skill`

---

## 3. Data Processing & Utilities

- `pyomnix.data_process`: `DataManipulator`, `DataSplitter`, `SweepSegment`, `ScanMetadata`, `palette_presets` (`PRESETS`, `GRADIENT_PRESETS`), `column_calculator`, `easy_gui`, `palette_gui`, `static_plot_gui`.
- `pyomnix.utils`: `GridData`, `ObjectArray`, `CacheArray`, `symmetrize`, `scatter_to_candle`, `events` (`label_plateaus`, `summarize_events`, `branch_difference`), `math`, `plot`, `env`, `files` (`ShPath`), `gdrive`.
- `pyomnix.omnix_logger`: `setup_logger`, `get_logger`, `TempLogLevel`, `close_logger`, `OmnixLogger`.
- `pyomnix.consts`: `OMNIX_PATH`, `LOG_FILE_PATH`, `set_paths`, `enable_rich_traceback`.
