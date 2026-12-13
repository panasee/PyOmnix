"""Reusable AI foundation for PyOmnix, pyflexlab, and downstream libraries.

Built on PydanticAI v2. Install optional dependencies with::

    pip install "pyomnix[ai]"

Architecture layers:
- Foundation (domain-agnostic): ``config``, ``models``, ``media``, ``session``,
  ``safety``, ``audit``, ``core``
- Scientific presets: ``scientific`` (also re-exported here for convenience)
"""

from __future__ import annotations

from pyomnix.ai._compat import require_pydantic

require_pydantic()

from pyomnix.ai.audit import (  # noqa: E402
    AuditLogger,
    RunAuditRecord,
    extract_tool_calls,
    extract_usage_dict,
)
from pyomnix.ai.config import (  # noqa: E402
    BUILTIN_PROVIDERS,
    PROVIDER_ALIASES,
    AISettings,
    ProviderEndpoint,
    canonicalize_provider_name,
    resolve_default_config_path,
)
from pyomnix.ai.core import (  # noqa: E402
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
from pyomnix.ai.media import (  # noqa: E402
    build_user_prompt,
    figure_to_binary_content,
    guess_media_type,
    load_binary_content,
)
from pyomnix.ai.models import (  # noqa: E402
    create_fallback_model,
    create_model,
    list_configured_providers,
    parse_model_spec,
)
from pyomnix.ai.safety import (  # noqa: E402
    ApprovalDecision,
    ApprovalRequest,
    ApproverFunc,
    ToolPolicy,
    ToolRisk,
    cli_approver,
    default_usage_limits,
    guarded_tool,
    run_with_approval,
    run_with_approval_sync,
    validate_numeric_bounds,
)
from pyomnix.ai.scientific import (  # noqa: E402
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
from pyomnix.ai.session import (  # noqa: E402
    AISession,
    JsonSessionStore,
    MemorySessionStore,
    SessionStore,
    SqliteSessionStore,
    compact_message_history,
)

__all__ = [
    "BUILTIN_PROVIDERS",
    "LITERATURE_NOTE_INSTRUCTIONS",
    "MEASUREMENT_DECISION_INSTRUCTIONS",
    "PLOT_REVIEW_INSTRUCTIONS",
    "PROVIDER_ALIASES",
    "AISession",
    "AISettings",
    "ApprovalDecision",
    "ApprovalRequest",
    "ApproverFunc",
    "AuditLogger",
    "BatchItemResult",
    "JsonSessionStore",
    "LiteratureNote",
    "MeasurementDecision",
    "MemorySessionStore",
    "PlotReview",
    "ProviderEndpoint",
    "RunAuditRecord",
    "SessionStore",
    "SqliteSessionStore",
    "ToolPolicy",
    "ToolRisk",
    "agent_as_tool",
    "build_user_prompt",
    "canonicalize_provider_name",
    "cli_approver",
    "compact_message_history",
    "create_agent",
    "create_fallback_model",
    "create_model",
    "default_usage_limits",
    "evaluate_measurement",
    "evaluate_measurement_sync",
    "extract_literature_note",
    "extract_literature_note_sync",
    "extract_tool_calls",
    "extract_usage_dict",
    "figure_to_binary_content",
    "guarded_tool",
    "guess_media_type",
    "list_configured_providers",
    "load_binary_content",
    "load_mcp_config_toolsets",
    "mcp_http_toolset",
    "mcp_stdio_toolset",
    "parse_model_spec",
    "pyomnix_function_toolset",
    "pyomnix_mcp_toolset",
    "resolve_default_config_path",
    "review_plot",
    "review_plot_sync",
    "run_batch",
    "run_structured",
    "run_structured_sync",
    "run_with_approval",
    "run_with_approval_sync",
    "validate_numeric_bounds",
]
