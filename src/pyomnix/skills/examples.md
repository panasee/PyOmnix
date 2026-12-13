# PyOmnix Usage Examples

Practical recipes for scientific workflows, downstream `pyflexlab` AI integration, and MCP composition.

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
import matplotlib.pyplot as plt
from pyomnix.ai import review_plot_sync

fig, ax = plt.subplots()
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
