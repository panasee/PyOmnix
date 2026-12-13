"""Dependency guards for optional ``pyomnix[ai]`` functionality."""

from __future__ import annotations

import importlib.util


def require_pydantic() -> None:
    """Raise a helpful ImportError if ``pydantic`` is not installed."""
    if importlib.util.find_spec("pydantic") is None:
        raise ImportError(
            "pyomnix.ai requires optional AI dependencies. "
            "Install them with: pip install 'pyomnix[ai]'"
        )


def require_pydantic_ai() -> None:
    """Raise a helpful ImportError if ``pydantic-ai`` is not installed."""
    if importlib.util.find_spec("pydantic_ai") is None:
        raise ImportError(
            "pyomnix.ai requires optional AI dependencies. "
            "Install them with: pip install 'pyomnix[ai]'"
        )
