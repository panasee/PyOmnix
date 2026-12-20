# Optional model APIs and integration examples

Use these examples when embedding a model in an application. The local scientific tools work without model credentials. Install `pyomnix[ai]` for model workflows and `pyomnix[mcp]` for the server.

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

## AI Foundation (`pyomnix.ai`, requires `pyomnix[ai]`)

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

## Example 1: Building a `pyflexlab` Hardware-Guarded Agent on PyOmnix

```python
from pyomnix.ai import (
    AISession,
    AuditLogger,
    SqliteSessionStore,
    cli_approver,
    create_agent,
    create_fallback_model,
    default_usage_limits,
    guarded_tool,
    pyomnix_function_toolset,
)

@guarded_tool(risk="hardware", bounds={"target_t": (-9.0, 9.0)})
def set_magnetic_field(target_t: float) -> str:
    """Ramp superconducting magnet to target_t (Tesla)."""
    # call real pyflexlab magnet driver here
    return f"Field set to {target_t} T"

model = create_fallback_model(["vision", "deepseek:deepseek-chat"])
agent = create_agent(
    model,
    instructions="Supervise cryogenic transport scans safely.",
    tools=[set_magnetic_field],
    toolsets=[pyomnix_function_toolset(root_dir="./lab_data")],
    allow_approval=True,
)

session = AISession(
    agent,
    session_id="cooldown_2026_12_13",
    store=SqliteSessionStore("./lab_ai_sessions.db"),
    audit=AuditLogger(app_name="pyflexlab"),
    usage_limits=default_usage_limits(request_limit=20, tool_calls_limit=15),
    approver=cli_approver,
)

res = session.run_sync("Inspect 'hall_4K.csv' and ramp B to 2.0 T if the sweep looks clean.")
print(res.output)
print("Session tokens:", session.total_usage)
```

---

## Example 2: Composing a Downstream MCP Server (`pyflexlab` + PyOmnix Tools)

```python
import os
os.environ["PYOMNIX_LOG_STREAM"] = "stderr"  # before the first PyOmnix import
from pyomnix.mcp import (
    configure_stdio_logging,
    create_base_mcp_server,
    json_safe,
    register_pyomnix_tools,
)

configure_stdio_logging()
server = create_base_mcp_server("pyflexlab", instructions="Lab hardware & analysis MCP")
register_pyomnix_tools(server, root_dir="./lab_data")

@server.tool()
def get_cryostat_status() -> dict:
    """Read current sample stage temperature and magnet field."""
    return json_safe({"temperature_k": 4.2, "field_t": 0.0})

if __name__ == "__main__":
    server.run(transport="stdio")
```

---

## Example 3: Subagent Delegation (`agent_as_tool`)

```python
from pyomnix.ai import agent_as_tool, create_agent

plot_specialist = create_agent(
    "vision",
    instructions="You review scientific plots and return concise diagnostic feedback.",
)
delegate_plot_review = agent_as_tool(
    plot_specialist,
    name="consult_plot_specialist",
    description="Ask the specialist subagent to evaluate a plot or experimental issue.",
)

coordinator = create_agent(
    "reasoning",
    instructions="Coordinate experiment diagnostics and delegate visual checks when needed.",
    tools=[delegate_plot_review],
)
```

---

## Example 4: In-Memory Matplotlib Figure Review (`review_plot`)

```python
from pyomnix.ai import review_plot_sync

from pyomnix import DataManipulator

B, Rxy = [-1, 0, 1], [-2, 0, 2]
fig, ax, _ = DataManipulator.init_canvas(1, 1, 10, 7)
ax.plot(B, Rxy, label="4.2 K")
ax.set_xlabel("B (T)")
ax.set_ylabel("R_xy (Ohm)")
ax.legend()

review = review_plot_sync("vision", fig, context="Hall sweep at 4.2 K")
print(review.quality_score, review.is_publication_ready, review.physical_observations)
```

---

## Example 5: Batch Literature Extraction with Bounded Concurrency

```python
import asyncio
from pathlib import Path
from pyomnix.ai import extract_literature_note, run_batch

async def main():
    pdfs = sorted(Path("./papers").glob("*.pdf"))
    results = await run_batch(
        pdfs,
        lambda p: extract_literature_note("anthropic:claude-sonnet-4-5", file_path=p),
        max_concurrency=3,
    )
    for res in results:
        if res.ok and res.output is not None:
            print(res.item.name, "->", res.output.title, res.output.tags)
        else:
            print(res.item.name, "FAILED:", res.error)

asyncio.run(main())
```
