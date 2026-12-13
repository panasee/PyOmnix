"""Reproducible observability, token usage extraction, and JSONL audit logging.

Designed as a shared foundation for ``pyomnix``, ``pyflexlab``, and other
downstream libraries that require traceable AI decisions and usage accounting.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pyomnix import consts

_DEFAULT_PREVIEW_CHARS = 400


def _truncate_preview(value: Any, max_chars: int = _DEFAULT_PREVIEW_CHARS) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... [truncated, total={len(text)} chars]"


def extract_usage_dict(obj: Any) -> dict[str, int]:
    """Extract normalized token/request counters from a RunResult, Stream, or RunUsage."""
    usage_obj = getattr(obj, "usage", obj)
    if callable(usage_obj) and not hasattr(usage_obj, "input_tokens"):
        usage_obj = usage_obj()

    def _int_attr(name: str) -> int:
        val = getattr(usage_obj, name, 0)
        return int(val) if isinstance(val, (int, float)) else 0

    input_tokens = _int_attr("input_tokens")
    output_tokens = _int_attr("output_tokens")
    total_tokens = _int_attr("total_tokens") or (input_tokens + output_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cache_read_tokens": _int_attr("cache_read_tokens"),
        "cache_write_tokens": _int_attr("cache_write_tokens"),
        "requests": _int_attr("requests"),
        "tool_calls": _int_attr("tool_calls"),
    }


def extract_tool_calls(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Extract tool call metadata from a sequence of PydanticAI messages."""
    calls: list[dict[str, Any]] = []
    for msg in messages:
        for part in getattr(msg, "parts", ()):
            if getattr(part, "part_kind", "") == "tool-call":
                args_dict: Any
                if hasattr(part, "args_as_dict") and callable(part.args_as_dict):
                    try:
                        args_dict = part.args_as_dict()
                    except Exception:
                        args_dict = getattr(part, "args", None)
                else:
                    args_dict = getattr(part, "args", None)
                calls.append(
                    {
                        "tool_name": str(getattr(part, "tool_name", "")),
                        "tool_call_id": str(getattr(part, "tool_call_id", "")),
                        "args": args_dict,
                    }
                )
    return calls


class RunAuditRecord(BaseModel):
    """Single auditable AI execution record suitable for JSONL persistence."""

    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    app_name: str = "pyomnix"
    session_id: str | None = None
    model: str = ""
    status: Literal["ok", "approval_required", "error"] = "ok"
    duration_ms: float = 0.0
    prompt_preview: str = ""
    output_preview: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditLogger:
    """In-memory and optional JSONL file sink for reproducible AI run auditing."""

    def __init__(
        self,
        *,
        app_name: str = "pyomnix",
        path: Path | str | None = None,
        persist: bool = True,
    ) -> None:
        self.app_name = app_name
        self.records: list[RunAuditRecord] = []
        self.path: Path | None = None
        if path is not None:
            self.path = Path(path).expanduser().resolve()
        elif persist and consts.OMNIX_PATH is not None:
            self.path = Path(consts.OMNIX_PATH) / "ai_audit" / f"{app_name}.jsonl"

    def record(
        self,
        *,
        model: str = "",
        session_id: str | None = None,
        prompt: Any = "",
        output: Any = "",
        messages: Sequence[Any] = (),
        approved_overrides: Mapping[str, dict[str, Any]] | None = None,
        usage: Any = None,
        duration_ms: float = 0.0,
        status: Literal["ok", "approval_required", "error"] = "ok",
        error: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> RunAuditRecord:
        """Create, store, and optionally append a ``RunAuditRecord`` to JSONL."""
        usage_dict = (
            dict(usage)
            if isinstance(usage, Mapping)
            else (extract_usage_dict(usage) if usage is not None else {})
        )
        tool_calls = extract_tool_calls(messages)
        if approved_overrides:
            for call in tool_calls:
                if call["tool_call_id"] in approved_overrides:
                    call["requested_args"] = call["args"]
                    call["args"] = approved_overrides[call["tool_call_id"]]
        entry = RunAuditRecord(
            app_name=self.app_name,
            session_id=session_id,
            model=model,
            status=status,
            duration_ms=round(float(duration_ms), 2),
            prompt_preview=_truncate_preview(prompt),
            output_preview=_truncate_preview(output),
            tool_calls=tool_calls,
            usage=usage_dict,
            error=error,
            metadata=dict(metadata) if metadata else {},
        )
        self.records.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(entry.model_dump_json() + "\n")
        return entry

    def summary(self) -> dict[str, Any]:
        """Aggregate execution counts, errors, tool calls, and token usage."""
        totals = {
            "runs": len(self.records),
            "errors": sum(1 for r in self.records if r.status == "error"),
            "approval_pauses": sum(1 for r in self.records if r.status == "approval_required"),
            "tool_calls": sum(len(r.tool_calls) for r in self.records),
            "input_tokens": sum(r.usage.get("input_tokens", 0) for r in self.records),
            "output_tokens": sum(r.usage.get("output_tokens", 0) for r in self.records),
            "total_tokens": sum(r.usage.get("total_tokens", 0) for r in self.records),
            "cache_read_tokens": sum(r.usage.get("cache_read_tokens", 0) for r in self.records),
        }
        return totals

    @staticmethod
    def read_records(path: Path | str) -> list[RunAuditRecord]:
        """Load historical ``RunAuditRecord`` entries from a JSONL audit file."""
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file():
            return []
        entries: list[RunAuditRecord] = []
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                entries.append(RunAuditRecord.model_validate_json(stripped))
        return entries
