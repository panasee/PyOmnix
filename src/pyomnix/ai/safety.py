"""Safety guardrails, parameter bounds, dry-run mode, and human approval flows.

Built on PydanticAI v2's native ``DeferredToolRequests`` / ``ApprovalRequired`` /
``FilteredToolset`` / ``ApprovalRequiredToolset`` / ``UsageLimits`` so downstream
libraries controlling real hardware (such as ``pyflexlab``) or mutating external
state share one consistent, battle-tested safety layer.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from pyomnix.ai._compat import require_pydantic_ai

if TYPE_CHECKING:
    from pydantic_ai import Agent, RunContext, Tool, UsageLimits
    from pydantic_ai.toolsets import AbstractToolset

ToolRisk = Literal["read_only", "state_change", "hardware"]
NumericBound = tuple[float | None, float | None]


class ApprovalRequest(BaseModel):
    """Serializable description of a tool call paused for human or policy approval."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ApprovalDecision(BaseModel):
    """Decision returned by an approver callback for one ``ApprovalRequest``."""

    approved: bool
    override_args: dict[str, Any] | None = None
    reason: str = ""


ApproverFunc = Callable[
    [list[ApprovalRequest]],
    Mapping[str, ApprovalDecision | bool] | Awaitable[Mapping[str, ApprovalDecision | bool]],
]


def validate_numeric_bounds(
    bound_args: Mapping[str, Any],
    bounds: Mapping[str, NumericBound],
) -> None:
    """Validate numeric tool arguments against hard ``(min_val, max_val)`` limits."""
    for param_name, (low, high) in bounds.items():
        if param_name not in bound_args:
            continue
        value = bound_args[param_name]
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Parameter {param_name!r} must be numeric for bounds check, got {value!r}."
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Parameter {param_name!r} must be finite, got {value!r}.")
        if low is not None and fval < low:
            raise ValueError(
                f"Safety bound violation: {param_name}={fval} is below minimum {low}."
            )
        if high is not None and fval > high:
            raise ValueError(
                f"Safety bound violation: {param_name}={fval} exceeds maximum {high}."
            )


def guarded_tool(
    func: Callable[..., Any] | None = None,
    *,
    risk: ToolRisk = "state_change",
    requires_approval: bool | None = None,
    bounds: Mapping[str, NumericBound] | None = None,
    dry_run: bool = False,
    name: str | None = None,
    description: str | None = None,
    sequential: bool | None = None,
    timeout: float | None = None,
) -> Any:
    """Wrap a Python function into a safety-guarded PydanticAI ``Tool``.

    Features:
    - Defaults ``requires_approval=True`` and ``sequential=True`` for ``risk="hardware"``.
    - Enforces hard numeric ``bounds`` before execution (including overridden args).
    - Supports ``dry_run=True`` to simulate actions without hardware/state side effects.
    """

    def _decorate(fn: Callable[..., Any]) -> Tool[Any]:
        require_pydantic_ai()
        from pydantic_ai import Tool

        resolved_approval = (risk == "hardware") if requires_approval is None else requires_approval
        resolved_sequential = (risk == "hardware") if sequential is None else sequential
        tool_name = name or fn.__name__
        sig = inspect.signature(fn)
        bounds_dict = dict(bounds) if bounds else {}
        unknown = bounds_dict.keys() - sig.parameters.keys()
        if unknown:
            raise ValueError(f"Unknown bounds parameter(s) for {tool_name}: {sorted(unknown)}")
        metadata: dict[str, Any] = {
            "risk": risk,
            "dry_run": dry_run,
            "requires_approval": resolved_approval,
        }
        if bounds_dict:
            metadata["bounds"] = {k: list(v) for k, v in bounds_dict.items()}

        def _check_and_maybe_dry_run(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            if bounds_dict:
                validate_numeric_bounds(bound.arguments, bounds_dict)
            if dry_run:
                printable = {
                    k: v
                    for k, v in bound.arguments.items()
                    if not (k == "ctx" and hasattr(v, "deps") and hasattr(v, "usage"))
                }
                return {
                    "dry_run": True,
                    "tool": tool_name,
                    "risk": risk,
                    "args": printable,
                }
            return None

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                simulated = _check_and_maybe_dry_run(args, kwargs)
                if simulated is not None:
                    return simulated
                return await fn(*args, **kwargs)

            wrapped: Callable[..., Any] = async_wrapper
        else:

            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                simulated = _check_and_maybe_dry_run(args, kwargs)
                if simulated is not None:
                    return simulated
                return fn(*args, **kwargs)

            wrapped = sync_wrapper

        return Tool(
            wrapped,
            name=name,
            description=description,
            requires_approval=resolved_approval,
            sequential=resolved_sequential,
            timeout=timeout,
            metadata=metadata,
        )

    if func is not None:
        return _decorate(func)
    return _decorate


class ToolPolicy:
    """Apply allowlists, denylists, and approval gates to any PydanticAI toolset.

    Works uniformly over ``FunctionToolset``, ``MCPToolset``, and ``CombinedToolset``.
    """

    def __init__(
        self,
        *,
        allow: Sequence[str] | None = None,
        deny: Sequence[str] | None = None,
        require_approval_for: Sequence[str] | Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.allow = frozenset(allow) if allow is not None else None
        self.deny = frozenset(deny) if deny is not None else frozenset()
        self.require_approval_for = require_approval_for

    def wrap(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        """Return a wrapped toolset enforcing this policy."""
        require_pydantic_ai()
        from pydantic_ai import ApprovalRequiredToolset, FilteredToolset

        wrapped = toolset
        if self.allow is not None or self.deny:
            allow_set = self.allow
            deny_set = self.deny

            def _filter(_ctx: RunContext[Any], tool_def: Any) -> bool:
                tname = tool_def.name
                if tname in deny_set:
                    return False
                if allow_set is not None and tname not in allow_set:
                    return False
                return True

            wrapped = FilteredToolset(wrapped, _filter)

        if self.require_approval_for is not None:
            rule = self.require_approval_for
            if callable(rule):

                def _needs_approval(
                    _ctx: RunContext[Any],
                    tool_def: Any,
                    args: dict[str, Any],
                ) -> bool:
                    return bool(rule(tool_def.name, args))

            else:
                gated_names = frozenset(rule)

                def _needs_approval(
                    _ctx: RunContext[Any],
                    tool_def: Any,
                    _args: dict[str, Any],
                ) -> bool:
                    return tool_def.name in gated_names

            wrapped = ApprovalRequiredToolset(wrapped, _needs_approval)

        return wrapped


def default_usage_limits(
    *,
    request_limit: int | None = 25,
    tool_calls_limit: int | None = 20,
    total_tokens_limit: int | None = None,
    cost_limit: float | Decimal | None = None,
) -> UsageLimits:
    """Create conservative ``UsageLimits`` to prevent runaway autonomous loops."""
    require_pydantic_ai()
    from pydantic_ai import UsageLimits

    resolved_cost = Decimal(str(cost_limit)) if cost_limit is not None else None
    return UsageLimits(
        request_limit=request_limit,
        tool_calls_limit=tool_calls_limit,
        total_tokens_limit=total_tokens_limit,
        cost_limit=resolved_cost,
    )


def _to_deferred_results(
    requests: Sequence[ApprovalRequest],
    decisions: Mapping[str, ApprovalDecision | bool],
    audit_overrides: dict[str, dict[str, Any]] | None,
) -> Any:
    from pydantic_ai import DeferredToolResults, ToolApproved, ToolDenied

    approvals: dict[str, Any] = {}
    for req in requests:
        raw = decisions.get(req.tool_call_id)
        if raw is None:
            approvals[req.tool_call_id] = ToolDenied(
                message="Tool call denied (no decision returned by approver)."
            )
        elif isinstance(raw, bool):
            approvals[req.tool_call_id] = (
                ToolApproved() if raw else ToolDenied(message="Tool call denied by approver.")
            )
        elif raw.approved:
            approvals[req.tool_call_id] = ToolApproved(override_args=raw.override_args)
            if audit_overrides is not None and raw.override_args is not None:
                audit_overrides[req.tool_call_id] = raw.override_args
        else:
            approvals[req.tool_call_id] = ToolDenied(
                message=raw.reason or "Tool call denied by approver."
            )
    return DeferredToolResults(approvals=approvals)


def _requests_from_deferred(agent: Agent[Any, Any], deferred: Any) -> list[ApprovalRequest]:
    from pydantic_ai import FunctionToolset

    # Native approval pauses carry per-call metadata separately from Tool.metadata.
    tool_metadata: dict[str, dict[str, Any]] = {}

    def collect(toolset: AbstractToolset[Any]) -> None:
        if isinstance(toolset, FunctionToolset):
            for name, tool in toolset.tools.items():
                if tool.metadata:
                    tool_metadata[name] = tool.metadata

    for toolset in agent.toolsets:
        toolset.apply(collect)

    metadata_map = getattr(deferred, "metadata", {}) or {}
    requests: list[ApprovalRequest] = []
    for call in getattr(deferred, "approvals", ()):
        args_dict = call.args_as_dict() if hasattr(call, "args_as_dict") else {}
        requests.append(
            ApprovalRequest(
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                args=args_dict,
                metadata={
                    **tool_metadata.get(call.tool_name, {}),
                    **metadata_map.get(call.tool_call_id, {}),
                },
            )
        )
    return requests


async def run_with_approval(
    agent: Agent[Any, Any],
    prompt: Any = None,
    *,
    approver: ApproverFunc,
    message_history: Sequence[Any] | None = None,
    deps: Any = None,
    usage_limits: UsageLimits | None = None,
    max_rounds: int = 5,
    _audit_overrides: dict[str, dict[str, Any]] | None = None,
    **run_kwargs: Any,
) -> Any:
    """Execute ``agent.run`` and transparently handle ``DeferredToolRequests`` approval pauses."""
    require_pydantic_ai()
    from pydantic_ai import DeferredToolRequests, RunUsage

    shared_usage = run_kwargs.pop("usage", None) or RunUsage()
    result = await agent.run(
        prompt,
        message_history=message_history,
        deps=deps,
        usage_limits=usage_limits,
        usage=shared_usage,
        **run_kwargs,
    )

    rounds = 0
    while isinstance(result.output, DeferredToolRequests):
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError(
                f"Exceeded max_rounds={max_rounds} waiting for tool approvals."
            )
        requests = _requests_from_deferred(agent, result.output)
        raw_decisions = approver(requests)
        decisions = (
            await raw_decisions if inspect.isawaitable(raw_decisions) else raw_decisions
        )
        deferred_results = _to_deferred_results(requests, decisions, _audit_overrides)
        result = await agent.run(
            message_history=result.all_messages(),
            deferred_tool_results=deferred_results,
            deps=deps,
            usage_limits=usage_limits,
            usage=shared_usage,
            **run_kwargs,
        )
    return result


def run_with_approval_sync(
    agent: Agent[Any, Any],
    prompt: Any = None,
    *,
    approver: Callable[[list[ApprovalRequest]], Mapping[str, ApprovalDecision | bool]],
    message_history: Sequence[Any] | None = None,
    deps: Any = None,
    usage_limits: UsageLimits | None = None,
    max_rounds: int = 5,
    _audit_overrides: dict[str, dict[str, Any]] | None = None,
    **run_kwargs: Any,
) -> Any:
    """Synchronous variant of ``run_with_approval`` for blocking CLI/instrument scripts."""
    require_pydantic_ai()
    from pydantic_ai import DeferredToolRequests, RunUsage

    shared_usage = run_kwargs.pop("usage", None) or RunUsage()
    result = agent.run_sync(
        prompt,
        message_history=message_history,
        deps=deps,
        usage_limits=usage_limits,
        usage=shared_usage,
        **run_kwargs,
    )

    rounds = 0
    while isinstance(result.output, DeferredToolRequests):
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError(
                f"Exceeded max_rounds={max_rounds} waiting for tool approvals."
            )
        requests = _requests_from_deferred(agent, result.output)
        decisions = approver(requests)
        deferred_results = _to_deferred_results(requests, decisions, _audit_overrides)
        result = agent.run_sync(
            message_history=result.all_messages(),
            deferred_tool_results=deferred_results,
            deps=deps,
            usage_limits=usage_limits,
            usage=shared_usage,
            **run_kwargs,
        )
    return result


def cli_approver(requests: list[ApprovalRequest]) -> dict[str, ApprovalDecision]:
    """Interactive terminal confirmation callback for guarded/hardware tool calls."""
    decisions: dict[str, ApprovalDecision] = {}
    for req in requests:
        risk = req.metadata.get("risk", "unknown")
        print(f"\n[Approval Required] tool={req.tool_name} risk={risk}")
        print(f"  args: {json.dumps(req.args, ensure_ascii=False, default=str)}")
        answer = input("Approve this tool call? [y/N]: ").strip().lower()
        approved = answer in {"y", "yes"}
        decisions[req.tool_call_id] = ApprovalDecision(
            approved=approved,
            reason="" if approved else "User rejected in CLI prompt.",
        )
    return decisions
