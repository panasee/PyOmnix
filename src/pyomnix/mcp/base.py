"""Reusable MCP Server foundation for PyOmnix, pyflexlab, and downstream libraries.

Centralizes:
- Stdio JSON-RPC stdout protection (``configure_stdio_logging``)
- MCP SDK v2 (``MCPServer``) / v1 (``FastMCP``) compatibility (``create_base_mcp_server``)
- Optional root directory path sandboxing (``resolve_safe_path``)
- Strict RFC-8259 JSON serialization for NumPy/Pandas/Path payloads (``json_safe``)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any


def configure_stdio_logging() -> None:
    """Route PyOmnix logs to stderr and silence stdout banners for stdio JSON-RPC."""
    os.environ.setdefault("PYOMNIX_LOG_STREAM", "stderr")
    os.environ.setdefault("PYOMNIX_DISABLE_FILE_LOG", "1")
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")


def resolve_root_dir(
    root_dir: Path | str | None = None,
    *,
    env_var: str = "PYOMNIX_MCP_ROOT",
) -> Path | None:
    """Resolve an explicit or environment-configured sandbox root directory."""
    if root_dir is not None:
        return Path(root_dir).expanduser().resolve()
    env_root = os.getenv(env_var, "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return None


def resolve_safe_path(
    path_str: Path | str,
    *,
    root_dir: Path | str | None = None,
    env_var: str = "PYOMNIX_MCP_ROOT",
    must_exist: bool = True,
) -> Path:
    """Resolve a path and enforce optional sandbox root containment."""
    root = resolve_root_dir(root_dir, env_var=env_var)
    candidate = Path(path_str).expanduser()
    if root is not None:
        resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Path {resolved} is outside allowed root {root}")
    else:
        resolved = candidate.resolve()

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path not found: {resolved}")
    return resolved


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Pandas/Path/non-finite values into strict JSON values."""
    import numpy as np
    import pandas as pd

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if pd.isna(value):
        return None
    return str(value)


def _load_mcp_server_class() -> type[Any]:
    """Return MCP SDK v2 ``MCPServer`` (falling back to v1 ``FastMCP`` if installed)."""
    try:
        from mcp.server import MCPServer

        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP
    except ImportError as exc:
        raise ImportError(
            "MCP server functionality requires the optional MCP SDK. "
            "Install it with: pip install 'pyomnix[mcp]'"
        ) from exc


def create_base_mcp_server(
    name: str,
    *,
    instructions: str | None = None,
) -> Any:
    """Create a blank MCP server ready for downstream tools (e.g. ``pyflexlab``).

    Example::

        from pyomnix.mcp import create_base_mcp_server, register_pyomnix_tools

        server = create_base_mcp_server("pyflexlab", instructions="Lab MCP")
        register_pyomnix_tools(server, root_dir="./lab_data")

        @server.tool()
        def get_cryostat_status() -> dict: ...
    """
    server_cls = _load_mcp_server_class()
    return server_cls(name, instructions=instructions)
