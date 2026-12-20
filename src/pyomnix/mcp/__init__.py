"""Reusable MCP foundation, PyOmnix scientific tools, server, and JSON CLI."""

from __future__ import annotations

from pyomnix.mcp.base import (
    configure_stdio_logging,
    create_base_mcp_server,
    json_safe,
    resolve_root_dir,
    resolve_safe_path,
)
from pyomnix.mcp.dataset import compare_series, inspect_dataset
from pyomnix.mcp.tools import (
    analyze_sweep_symmetrization,
    compute_branch_difference,
    detect_sweeps,
    inspect_grid_file,
    inspect_tabular_file,
    list_palettes,
    render_scientific_plot,
    select_acquired_scan,
    summarize_plateau_events,
)


def create_mcp_server(*args, **kwargs):
    """Lazily construct the standalone PyOmnix MCP server (requires ``pyomnix[mcp]``)."""
    from pyomnix.mcp.server import create_mcp_server as _create_mcp_server

    return _create_mcp_server(*args, **kwargs)


def register_pyomnix_tools(*args, **kwargs):
    """Register PyOmnix's scientific tools onto any MCP server (e.g. ``pyflexlab``)."""
    from pyomnix.mcp.server import register_pyomnix_tools as _register_pyomnix_tools

    return _register_pyomnix_tools(*args, **kwargs)


__all__ = [
    "analyze_sweep_symmetrization",
    "compare_series",
    "compute_branch_difference",
    "configure_stdio_logging",
    "create_base_mcp_server",
    "create_mcp_server",
    "detect_sweeps",
    "inspect_dataset",
    "inspect_grid_file",
    "inspect_tabular_file",
    "json_safe",
    "list_palettes",
    "register_pyomnix_tools",
    "render_scientific_plot",
    "resolve_root_dir",
    "resolve_safe_path",
    "select_acquired_scan",
    "summarize_plateau_events",
]
