"""Compatibility facade re-exporting ``pyomnix.ai.core`` and ``pyomnix.ai.scientific``."""

from __future__ import annotations

from pyomnix.ai.core import (
    BatchItemResult,
    agent_as_tool,
    create_agent,
    load_mcp_config_toolsets,
    mcp_http_toolset,
    mcp_stdio_toolset,
    pyomnix_function_toolset,
    pyomnix_mcp_toolset,
    run_batch,
    run_structured,
    run_structured_sync,
)
from pyomnix.ai.scientific import (
    LITERATURE_NOTE_INSTRUCTIONS,
    MEASUREMENT_DECISION_INSTRUCTIONS,
    PLOT_REVIEW_INSTRUCTIONS,
    LiteratureNote,
    MeasurementDecision,
    PlotReview,
    evaluate_measurement,
    evaluate_measurement_sync,
    extract_literature_note,
    extract_literature_note_sync,
    review_plot,
    review_plot_sync,
)

__all__ = [
    "LITERATURE_NOTE_INSTRUCTIONS",
    "MEASUREMENT_DECISION_INSTRUCTIONS",
    "PLOT_REVIEW_INSTRUCTIONS",
    "BatchItemResult",
    "LiteratureNote",
    "MeasurementDecision",
    "PlotReview",
    "agent_as_tool",
    "create_agent",
    "evaluate_measurement",
    "evaluate_measurement_sync",
    "extract_literature_note",
    "extract_literature_note_sync",
    "load_mcp_config_toolsets",
    "mcp_http_toolset",
    "mcp_stdio_toolset",
    "pyomnix_function_toolset",
    "pyomnix_mcp_toolset",
    "review_plot",
    "review_plot_sync",
    "run_batch",
    "run_structured",
    "run_structured_sync",
]
