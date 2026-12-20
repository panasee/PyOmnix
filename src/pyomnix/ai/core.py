"""Domain-agnostic AI foundation primitives for PyOmnix and downstream libraries.

Provides:
- ``create_agent`` (with optional ``allow_approval=True`` for guarded/hardware tools)
- ``run_structured`` / ``run_structured_sync``
- ``run_batch`` (bounded async concurrency with per-item error isolation)
- ``agent_as_tool`` (typed subagent delegation with parent usage forwarding)
- ``pyomnix_function_toolset`` (in-process zero-subprocess PyOmnix scientific toolset)
- ``pyomnix_mcp_toolset`` / ``mcp_stdio_toolset`` / ``mcp_http_toolset`` /
  ``load_mcp_config_toolsets``
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from pyomnix.ai._compat import require_pydantic_ai
from pyomnix.ai.config import AISettings
from pyomnix.ai.media import build_user_prompt
from pyomnix.ai.models import create_model
from pyomnix.ai.safety import ToolPolicy

if TYPE_CHECKING:
    from pydantic_ai import Agent, BinaryContent, Tool, UsageLimits
    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai.models import Model
    from pydantic_ai.settings import ModelSettings
    from pydantic_ai.toolsets import AbstractToolset


@dataclass(frozen=True)
class BatchItemResult[T, R]:
    """Outcome for one item processed by ``run_batch``."""

    index: int
    item: T
    output: R | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def create_agent(
    model: str | Model,
    *,
    instructions: str | None = None,
    output_type: Any = str,
    allow_approval: bool = False,
    deps_type: type[Any] = object,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
    retries: int = 2,
    name: str | None = None,
) -> Agent[Any, Any]:
    """Create a configured PydanticAI ``Agent`` from a model spec, profile, or ``Model``.

    Set ``allow_approval=True`` when attaching ``@guarded_tool`` or
    ``ToolPolicy(require_approval_for=...)`` tools so the agent cleanly returns
    ``DeferredToolRequests`` for approval handling via ``run_with_approval`` or ``AISession``.
    """
    require_pydantic_ai()
    from pydantic_ai import Agent, DeferredToolRequests

    resolved_model = create_model(
        model,
        settings=settings,
        model_settings=model_settings,
    )

    resolved_output_type = output_type
    if allow_approval:
        if isinstance(output_type, list):
            if DeferredToolRequests not in output_type:
                resolved_output_type = [*output_type, DeferredToolRequests]
        elif output_type is not DeferredToolRequests:
            resolved_output_type = [output_type, DeferredToolRequests]

    return Agent(
        resolved_model,
        output_type=resolved_output_type,
        instructions=instructions,
        deps_type=deps_type,
        tools=tools,
        toolsets=toolsets,
        retries=retries,
        name=name,
    )


def agent_as_tool(
    subagent: Agent[Any, Any],
    *,
    name: str,
    description: str,
    forward_usage: bool = True,
    forward_deps: bool = False,
) -> Tool[Any]:
    """Wrap a specialized PydanticAI ``Agent`` as a tool for multi-agent delegation.

    When ``forward_usage=True`` (default), subagent token and request usage is
    credited to the parent run's ``RunContext.usage`` so parent ``UsageLimits``
    and ``AuditLogger`` cover the full delegation tree.
    """
    require_pydantic_ai()
    from pydantic_ai import RunContext, Tool

    async def _delegate(ctx, task):
        result = await subagent.run(
            task,
            deps=ctx.deps if forward_deps else None,
            usage=ctx.usage if forward_usage else None,
            usage_limits=ctx.usage_limits if forward_usage else None,
        )
        output = result.output
        if isinstance(output, BaseModel):
            return output.model_dump()
        return output

    _delegate.__name__ = name
    _delegate.__doc__ = description
    _delegate.__annotations__ = {
        "ctx": RunContext[Any],
        "task": str,
        "return": Any,
    }
    return Tool(_delegate, takes_ctx=True, name=name, description=description)


def mcp_stdio_toolset(
    command: str,
    args: Sequence[str] = (),
    *,
    env: dict[str, str] | None = None,
    cwd: Path | str | None = None,
) -> MCPToolset:
    """Create a PydanticAI ``MCPToolset`` connected to a local stdio MCP server."""
    require_pydantic_ai()
    from pydantic_ai.mcp import MCPToolset, StdioTransport

    transport = StdioTransport(
        command=command,
        args=list(args),
        env=env,
        cwd=str(cwd) if cwd is not None else None,
    )
    return MCPToolset(transport)


def mcp_http_toolset(
    url: str,
    *,
    headers: dict[str, str] | None = None,
) -> MCPToolset:
    """Create a PydanticAI ``MCPToolset`` connected to a Streamable HTTP MCP server."""
    require_pydantic_ai()
    from pydantic_ai.mcp import MCPToolset, StreamableHttpTransport

    transport = StreamableHttpTransport(url=url, headers=headers)
    return MCPToolset(transport)


def load_mcp_config_toolsets(config_path: Path | str) -> list[AbstractToolset[Any]]:
    """Load one or more MCP toolsets from a standard MCP JSON configuration file."""
    require_pydantic_ai()
    from pydantic_ai.mcp import load_mcp_toolsets

    return list(load_mcp_toolsets(config_path))


def pyomnix_mcp_toolset(
    *,
    root_dir: Path | str | None = None,
    python_executable: str | None = None,
) -> MCPToolset:
    """Create a stdio ``MCPToolset`` pointing at PyOmnix's scientific MCP server."""
    env = dict(os.environ)
    env["PYOMNIX_LOG_STREAM"] = "stderr"
    env["PYOMNIX_DISABLE_FILE_LOG"] = "1"
    env["PYDANTIC_AI_NO_BANNER"] = "1"
    env["PYDANTIC_AI_NO_VERSION_CHECK"] = "1"
    if root_dir is not None:
        env["PYOMNIX_MCP_ROOT"] = str(Path(root_dir).expanduser().resolve())
    return mcp_stdio_toolset(
        python_executable or sys.executable,
        args=["-m", "pyomnix.mcp"],
        env=env,
    )


def pyomnix_function_toolset(
    *,
    root_dir: Path | str | None = None,
    include_tools: Sequence[str] | None = None,
    policy: ToolPolicy | None = None,
) -> AbstractToolset[Any]:
    """Create an in-process PydanticAI ``FunctionToolset`` for PyOmnix's 9 scientific tools.

    Unlike ``pyomnix_mcp_toolset()``, this runs directly inside the host Python process
    with zero subprocess startup overhead, making it ideal for ``pyflexlab`` scripts
    and notebooks where tools can be combined via PydanticAI ``toolsets=[...]``.
    """
    require_pydantic_ai()
    from pydantic_ai import FunctionToolset

    from pyomnix.mcp import tools as sci_tools

    bound_root = Path(root_dir).expanduser().resolve() if root_dir is not None else None

    def inspect_tabular_file(
        file_path: str,
        delimiter: str | None = None,
        sample_rows: int = 5,
    ) -> dict[str, Any]:
        """Inspect a CSV/TSV/TXT/DAT/Excel/Parquet file and return compact schema + stats."""
        return sci_tools.inspect_tabular_file(
            file_path,
            delimiter=delimiter,
            sample_rows=sample_rows,
            root_dir=bound_root,
        )

    def detect_sweeps(
        file_path: str,
        field_col: str,
        min_points: int = 10,
        smoothing_window: int | None = None,
        delimiter: str | None = None,
        split_output_dir: str | None = None,
        param_col: str | None = None,
        param_label: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Detect field-sweep segments with DataSplitter and optionally export split CSVs."""
        return sci_tools.detect_sweeps(
            file_path,
            field_col=field_col,
            min_points=min_points,
            smoothing_window=smoothing_window,
            delimiter=delimiter,
            split_output_dir=split_output_dir,
            param_col=param_col,
            param_label=param_label,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    def select_acquired_scan(
        file_path: str,
        parameter: str,
        target: float | None = None,
        scan_id: str | int | None = None,
        scan_col: str = "scan_id",
        direction_col: str | None = "direction",
        time_col: str | None = None,
        max_gap: float | None = None,
        time_unit: Literal["D", "h", "m", "s", "ms", "us", "ns"] | None = None,
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Select a measured scan by scan_id or nearest parameter target via DataSplitter."""
        return sci_tools.select_acquired_scan(
            file_path,
            parameter=parameter,
            target=target,
            scan_id=scan_id,
            scan_col=scan_col,
            direction_col=direction_col,
            time_col=time_col,
            max_gap=max_gap,
            time_unit=time_unit,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    def analyze_sweep_symmetrization(
        file_path: str,
        field_col: str,
        value_cols: list[str],
        neutral_point: float = 0.0,
        mode: Literal["sym", "antisym", "both"] = "both",
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Split one sweep into even/odd parts on the shared field range about neutral_point."""
        return sci_tools.analyze_sweep_symmetrization(
            file_path,
            field_col=field_col,
            value_cols=value_cols,
            neutral_point=neutral_point,
            mode=mode,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    def summarize_plateau_events(
        file_path: str,
        value_col: str = "I_read",
        plateau_col: str | None = None,
        atol: float = 0.0,
        event_col: str = "pulse_id",
        group_cols: list[str] | None = None,
        metadata_cols: list[str] | None = None,
        tail: int | None = None,
        time_window: list[float] | None = None,
        time_col: str = "time_since_pulse_s",
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Label optional consecutive plateaus and summarize event mean/std/count."""
        window_tuple = None
        if time_window is not None:
            if len(time_window) != 2:
                raise ValueError("time_window must contain exactly two numbers [start, end].")
            window_tuple = (float(time_window[0]), float(time_window[1]))
        return sci_tools.summarize_plateau_events(
            file_path,
            value_col=value_col,
            plateau_col=plateau_col,
            atol=atol,
            event_col=event_col,
            group_cols=tuple(group_cols) if group_cols is not None else ("cycle_id", "pulse_id"),
            metadata_cols=tuple(metadata_cols) if metadata_cols is not None else (),
            tail=tail,
            time_window=window_tuple,
            time_col=time_col,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    def compute_branch_difference(
        left_path: str,
        right_path: str,
        x_col: str,
        y_col: str,
        method: Literal["exact", "nearest", "linear"] = "linear",
        tolerance: float = 0.0,
        delimiter: str | None = None,
        output_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Compute explicit branch difference between two strictly monotonic sweeps."""
        return sci_tools.compute_branch_difference(
            left_path,
            right_path,
            x_col=x_col,
            y_col=y_col,
            method=method,
            tolerance=tolerance,
            delimiter=delimiter,
            output_path=output_path,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    def inspect_grid_file(file_path: str) -> dict[str, Any]:
        """Inspect a saved PyOmnix/pyflexlab GridData .npz archive."""
        return sci_tools.inspect_grid_file(file_path, root_dir=bound_root)

    def render_scientific_plot(
        file_path: str,
        output_path: str,
        kind: Literal["line", "scatter", "candle", "grid_heatmap"] = "line",
        x_col: str | None = None,
        y_cols: list[str] | None = None,
        palette: str | None = None,
        cmap: str = "viridis",
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        figsize_cm: list[float] | None = None,
        dpi: int = sci_tools.PLOT_DPI,
        grid: bool = sci_tools.DEFAULT_GRID,
        delimiter: str | None = None,
        candle_bins: int = 20,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Render a publication-ready headless plot (PNG/PDF) for visual inspection."""
        return sci_tools.render_scientific_plot(
            file_path,
            output_path=output_path,
            kind=kind,
            x_col=x_col,
            y_cols=y_cols,
            palette=palette,
            cmap=cmap,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            figsize_cm=tuple(figsize_cm) if figsize_cm is not None else sci_tools.DEFAULT_FIGSIZE_CM,
            dpi=dpi,
            grid=grid,
            delimiter=delimiter,
            candle_bins=candle_bins,
            overwrite=overwrite,
            root_dir=bound_root,
        )

    def list_palettes(
        category: str | None = None,
        count: int | None = None,
        query: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Filter palettes by name. Count selects colors, limit caps total results."""
        return sci_tools.list_palettes(category=category, count=count, query=query, limit=limit)

    all_funcs: dict[str, Callable[..., Any]] = {
        "inspect_tabular_file": inspect_tabular_file,
        "detect_sweeps": detect_sweeps,
        "select_acquired_scan": select_acquired_scan,
        "analyze_sweep_symmetrization": analyze_sweep_symmetrization,
        "summarize_plateau_events": summarize_plateau_events,
        "compute_branch_difference": compute_branch_difference,
        "inspect_grid_file": inspect_grid_file,
        "render_scientific_plot": render_scientific_plot,
        "list_palettes": list_palettes,
    }

    selected_names = list(all_funcs) if include_tools is None else list(include_tools)
    unknown = [name for name in selected_names if name not in all_funcs]
    if unknown:
        raise ValueError(f"Unknown PyOmnix tool(s): {unknown}. Valid: {sorted(all_funcs)}")

    toolset: AbstractToolset[Any] = FunctionToolset(
        [all_funcs[name] for name in selected_names],
        id="pyomnix_scientific",
    )
    if policy is not None:
        return policy.wrap(toolset)
    return toolset


async def run_structured[OutputT](
    model: str | Model,
    prompt: str,
    output_type: type[OutputT],
    *,
    instructions: str | None = None,
    files: Sequence[Path | str | BinaryContent] | None = None,
    images: Sequence[Path | str | bytes | BinaryContent] | None = None,
    figures: Sequence[Any] | None = None,
    deps: Any = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
    usage_limits: UsageLimits | None = None,
    retries: int = 2,
) -> OutputT:
    """Run a single structured-output LLM request (optionally multimodal / with tools)."""
    agent = create_agent(
        model,
        instructions=instructions,
        output_type=output_type,
        tools=tools,
        toolsets=toolsets,
        settings=settings,
        model_settings=model_settings,
        retries=retries,
    )
    payload = build_user_prompt(prompt, files=files, images=images, figures=figures)
    result = await agent.run(payload, deps=deps, usage_limits=usage_limits)
    return result.output


def run_structured_sync[OutputT](
    model: str | Model,
    prompt: str,
    output_type: type[OutputT],
    *,
    instructions: str | None = None,
    files: Sequence[Path | str | BinaryContent] | None = None,
    images: Sequence[Path | str | bytes | BinaryContent] | None = None,
    figures: Sequence[Any] | None = None,
    deps: Any = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
    usage_limits: UsageLimits | None = None,
    retries: int = 2,
) -> OutputT:
    """Synchronous convenience wrapper around ``run_structured``."""
    agent = create_agent(
        model,
        instructions=instructions,
        output_type=output_type,
        tools=tools,
        toolsets=toolsets,
        settings=settings,
        model_settings=model_settings,
        retries=retries,
    )
    payload = build_user_prompt(prompt, files=files, images=images, figures=figures)
    result = agent.run_sync(payload, deps=deps, usage_limits=usage_limits)
    return result.output


async def run_batch[T, R](
    items: Sequence[T],
    worker: Callable[[T], Awaitable[R]],
    *,
    max_concurrency: int = 4,
    continue_on_error: bool = True,
) -> list[BatchItemResult[T, R]]:
    """Run an async AI worker over many items with bounded concurrency.

    Preserves input ordering and captures per-item exceptions when
    ``continue_on_error=True``.
    """
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _process(index: int, item: T) -> BatchItemResult[T, R]:
        async with semaphore:
            try:
                output = await worker(item)
                return BatchItemResult(index=index, item=item, output=output)
            except Exception as exc:
                if not continue_on_error:
                    raise
                return BatchItemResult(
                    index=index,
                    item=item,
                    error=f"{type(exc).__name__}: {exc}",
                )

    tasks = [_process(idx, item) for idx, item in enumerate(items)]
    results = await asyncio.gather(*tasks)
    return sorted(results, key=lambda r: r.index)
