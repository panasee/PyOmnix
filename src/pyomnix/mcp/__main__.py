"""Allow ``python -m pyomnix.mcp`` to launch the scientific MCP server."""

from __future__ import annotations

from pyomnix.mcp.base import configure_stdio_logging

configure_stdio_logging()

from pyomnix.mcp.server import main  # noqa: E402

if __name__ == "__main__":
    main()
