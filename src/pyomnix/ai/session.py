"""Multi-turn persistent sessions, pluggable stores, and tool-safe compaction.

Uses PydanticAI's native ``ModelMessagesTypeAdapter`` for lossless JSON
serialization alongside zero-dependency storage backends (in-memory, JSON files,
or single-file SQLite via stdlib ``sqlite3``).
"""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from pyomnix.ai._compat import require_pydantic_ai
from pyomnix.ai.audit import AuditLogger, extract_usage_dict
from pyomnix.ai.media import build_user_prompt
from pyomnix.ai.safety import ApproverFunc, run_with_approval, run_with_approval_sync

if TYPE_CHECKING:
    from pydantic_ai import Agent, BinaryContent, ModelMessage, UsageLimits


def _dump_messages_json(messages: Sequence[Any]) -> str:
    require_pydantic_ai()
    from pydantic_ai import ModelMessagesTypeAdapter

    return ModelMessagesTypeAdapter.dump_json(list(messages)).decode("utf-8")


def _load_messages_json(raw: str) -> list[ModelMessage]:
    require_pydantic_ai()
    from pydantic_ai import ModelMessagesTypeAdapter

    return list(ModelMessagesTypeAdapter.validate_json(raw))


class SessionStore(Protocol):
    """Persistence protocol for multi-turn ``AISession`` histories."""

    def load(self, session_id: str) -> list[Any]: ...
    def save(self, session_id: str, messages: Sequence[Any]) -> None: ...
    def delete(self, session_id: str) -> None: ...
    def list_sessions(self) -> list[str]: ...


class MemorySessionStore:
    """Ephemeral in-memory session store (default for lightweight scripts & tests)."""

    def __init__(self) -> None:
        self._data: dict[str, list[Any]] = {}

    def load(self, session_id: str) -> list[Any]:
        return list(self._data.get(session_id, ()))

    def save(self, session_id: str, messages: Sequence[Any]) -> None:
        self._data[session_id] = list(messages)

    def delete(self, session_id: str) -> None:
        self._data.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return sorted(self._data)


class JsonSessionStore:
    """One human-inspectable JSON file per session using ``ModelMessagesTypeAdapter``."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, session_id: str) -> Path:
        if not session_id:
            raise ValueError("session_id must not be empty.")
        # The old filename alphabet excludes "~", so encoded IDs cannot alias legacy names.
        safe = session_id
        if not all(c.isalnum() or c in "-_." for c in session_id):
            safe = "~" + session_id.encode("utf-8").hex()
        path = self.directory / f"{safe}.json"
        if path.exists() and path.name not in os.listdir(self.directory):
            raise ValueError(f"Session ID conflicts with an existing filename: {session_id!r}")
        return path

    def load(self, session_id: str) -> list[Any]:
        path = self._path_for(session_id)
        if not path.is_file():
            return []
        return _load_messages_json(path.read_text(encoding="utf-8"))

    def save(self, session_id: str, messages: Sequence[Any]) -> None:
        path = self._path_for(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_dump_messages_json(messages), encoding="utf-8")

    def delete(self, session_id: str) -> None:
        path = self._path_for(session_id)
        if path.exists():
            path.unlink()

    def list_sessions(self) -> list[str]:
        return sorted(
            bytes.fromhex(p.stem[1:]).decode("utf-8") if p.stem.startswith("~") else p.stem
            for p in self.directory.glob("*.json")
        )


class SqliteSessionStore:
    """Zero-dependency single-file SQLite session store built on stdlib ``sqlite3``."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_sessions (
                    session_id TEXT PRIMARY KEY,
                    messages_json TEXT NOT NULL,
                    message_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def load(self, session_id: str) -> list[Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT messages_json FROM ai_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return []
        return _load_messages_json(row[0])

    def save(self, session_id: str, messages: Sequence[Any]) -> None:
        payload = _dump_messages_json(messages)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_sessions (session_id, messages_json, message_count, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    message_count = excluded.message_count,
                    updated_at = excluded.updated_at
                """,
                (session_id, payload, len(messages), now),
            )

    def delete(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM ai_sessions WHERE session_id = ?", (session_id,))

    def list_sessions(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM ai_sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def list_session_metadata(self) -> list[dict[str, Any]]:
        """Return ``session_id``, ``message_count``, and ``updated_at`` for all sessions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, message_count, updated_at
                FROM ai_sessions
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [
            {"session_id": str(r[0]), "message_count": int(r[1]), "updated_at": str(r[2])}
            for r in rows
        ]


def _has_tool_return(msg: Any) -> bool:
    return any(getattr(p, "part_kind", "") == "tool-return" for p in getattr(msg, "parts", ()))


def _is_model_response(msg: Any) -> bool:
    return getattr(msg, "kind", "") == "response"


def compact_message_history(
    messages: Sequence[Any],
    *,
    max_messages: int = 40,
) -> list[Any]:
    """Trim message history to a safe window without splitting tool-call/return pairs.

    Walks forward from the tentative slice boundary if it lands on a ``ModelResponse``
    or a ``ModelRequest`` carrying a ``ToolReturnPart`` whose calling response was cut.
    """
    if max_messages < 1:
        raise ValueError("max_messages must be >= 1")
    items = list(messages)
    if len(items) <= max_messages:
        return items

    start = len(items) - max_messages
    while start < len(items) and (
        _is_model_response(items[start]) or _has_tool_return(items[start])
    ):
        start += 1
    if start >= len(items):
        # Fallback: walk backward from the original cut to include the matching request turn
        start = len(items) - max_messages
        while start > 0 and (_is_model_response(items[start]) or _has_tool_return(items[start])):
            start -= 1
    return items[start:]


class AISession:
    """Resumable multi-turn AI session with persistence, safety approval, and auditing."""

    def __init__(
        self,
        agent: Agent[Any, Any],
        *,
        session_id: str | None = None,
        store: SessionStore | None = None,
        audit: AuditLogger | None = None,
        usage_limits: UsageLimits | None = None,
        max_history_messages: int | None = None,
        approver: ApproverFunc | None = None,
        default_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.agent = agent
        self.session_id = session_id or f"session-{uuid.uuid4().hex[:12]}"
        self.store: SessionStore = store or MemorySessionStore()
        self.audit = audit
        self.usage_limits = usage_limits
        self.max_history_messages = max_history_messages
        self.approver = approver
        self.default_metadata = dict(default_metadata) if default_metadata else {}
        self.total_usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "requests": 0,
            "tool_calls": 0,
        }
        self._history: list[Any] = self.store.load(self.session_id)

    @property
    def history(self) -> list[Any]:
        """Return a shallow copy of the current session message history."""
        return list(self._history)

    def _model_label(self) -> str:
        model = getattr(self.agent, "model", None)
        if model is None:
            return ""
        return str(getattr(model, "model_name", model))

    def _accumulate_usage(self, usage_dict: Mapping[str, int]) -> None:
        for key in self.total_usage:
            self.total_usage[key] += int(usage_dict.get(key, 0))

    def _prepared_history(self) -> list[Any] | None:
        if not self._history:
            return None
        if self.max_history_messages is not None:
            return compact_message_history(self._history, max_messages=self.max_history_messages)
        return list(self._history)

    def _commit_run(
        self,
        *,
        all_messages: Sequence[Any],
        new_messages: Sequence[Any],
        prompt: Any,
        output: Any,
        usage_source: Any,
        duration_ms: float,
        metadata: Mapping[str, Any] | None,
        approved_overrides: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        self._history = list(all_messages)
        self.store.save(self.session_id, self._history)
        usage_dict = extract_usage_dict(usage_source)
        self._accumulate_usage(usage_dict)
        if self.audit is not None:
            from pydantic_ai import DeferredToolRequests

            status = "approval_required" if isinstance(output, DeferredToolRequests) else "ok"
            self.audit.record(
                model=self._model_label(),
                session_id=self.session_id,
                prompt=prompt,
                output=output,
                messages=new_messages,
                approved_overrides=approved_overrides,
                usage=usage_dict,
                duration_ms=duration_ms,
                status=status,
                metadata={**self.default_metadata, **(dict(metadata) if metadata else {})},
            )

    async def run(
        self,
        prompt: str,
        *,
        files: Sequence[Path | str | BinaryContent] | None = None,
        images: Sequence[Path | str | bytes | BinaryContent] | None = None,
        figures: Sequence[Any] | None = None,
        deps: Any = None,
        approver: ApproverFunc | None = None,
        metadata: Mapping[str, Any] | None = None,
        **run_kwargs: Any,
    ) -> Any:
        """Run one turn asynchronously, updating history, usage, persistence, and audit log."""
        payload = build_user_prompt(prompt, files=files, images=images, figures=figures)
        history = self._prepared_history()
        effective_approver = approver if approver is not None else self.approver
        overrides: dict[str, dict[str, Any]] = {}
        started = time.perf_counter()

        try:
            if effective_approver is not None:
                result = await run_with_approval(
                    self.agent,
                    payload,
                    approver=effective_approver,
                    _audit_overrides=overrides,
                    message_history=history,
                    deps=deps,
                    usage_limits=self.usage_limits,
                    **run_kwargs,
                )
            else:
                result = await self.agent.run(
                    payload,
                    message_history=history,
                    deps=deps,
                    usage_limits=self.usage_limits,
                    **run_kwargs,
                )
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            if self.audit is not None:
                self.audit.record(
                    model=self._model_label(),
                    session_id=self.session_id,
                    prompt=prompt,
                    duration_ms=duration_ms,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    metadata={**self.default_metadata, **(dict(metadata) if metadata else {})},
                )
            raise

        duration_ms = (time.perf_counter() - started) * 1000.0
        all_msgs = result.all_messages()
        prev_len = len(history) if history is not None else 0
        turn_msgs = all_msgs[prev_len:] if len(all_msgs) >= prev_len else result.new_messages()
        self._commit_run(
            all_messages=all_msgs,
            new_messages=turn_msgs,
            approved_overrides=overrides,
            prompt=prompt,
            output=result.output,
            usage_source=result,
            duration_ms=duration_ms,
            metadata=metadata,
        )
        return result

    def run_sync(
        self,
        prompt: str,
        *,
        files: Sequence[Path | str | BinaryContent] | None = None,
        images: Sequence[Path | str | bytes | BinaryContent] | None = None,
        figures: Sequence[Any] | None = None,
        deps: Any = None,
        approver: Any = None,
        metadata: Mapping[str, Any] | None = None,
        **run_kwargs: Any,
    ) -> Any:
        """Run one turn synchronously (for scripts, notebooks, or blocking lab hooks)."""
        payload = build_user_prompt(prompt, files=files, images=images, figures=figures)
        history = self._prepared_history()
        effective_approver = approver if approver is not None else self.approver
        overrides: dict[str, dict[str, Any]] = {}
        started = time.perf_counter()

        try:
            if effective_approver is not None:
                result = run_with_approval_sync(
                    self.agent,
                    payload,
                    approver=effective_approver,
                    _audit_overrides=overrides,
                    message_history=history,
                    deps=deps,
                    usage_limits=self.usage_limits,
                    **run_kwargs,
                )
            else:
                result = self.agent.run_sync(
                    payload,
                    message_history=history,
                    deps=deps,
                    usage_limits=self.usage_limits,
                    **run_kwargs,
                )
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            if self.audit is not None:
                self.audit.record(
                    model=self._model_label(),
                    session_id=self.session_id,
                    prompt=prompt,
                    duration_ms=duration_ms,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    metadata={**self.default_metadata, **(dict(metadata) if metadata else {})},
                )
            raise

        duration_ms = (time.perf_counter() - started) * 1000.0
        all_msgs = result.all_messages()
        prev_len = len(history) if history is not None else 0
        turn_msgs = all_msgs[prev_len:] if len(all_msgs) >= prev_len else result.new_messages()
        self._commit_run(
            all_messages=all_msgs,
            new_messages=turn_msgs,
            approved_overrides=overrides,
            prompt=prompt,
            output=result.output,
            usage_source=result,
            duration_ms=duration_ms,
            metadata=metadata,
        )
        return result

    @asynccontextmanager
    async def stream(
        self,
        prompt: str,
        *,
        files: Sequence[Path | str | BinaryContent] | None = None,
        images: Sequence[Path | str | bytes | BinaryContent] | None = None,
        figures: Sequence[Any] | None = None,
        deps: Any = None,
        metadata: Mapping[str, Any] | None = None,
        **run_kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Stream one turn and automatically persist history, usage, and audit on exit."""
        payload = build_user_prompt(prompt, files=files, images=images, figures=figures)
        history = self._prepared_history()
        started = time.perf_counter()

        async with self.agent.run_stream(
            payload,
            message_history=history,
            deps=deps,
            usage_limits=self.usage_limits,
            **run_kwargs,
        ) as stream_res:
            yield stream_res
            duration_ms = (time.perf_counter() - started) * 1000.0
            output_preview = ""
            if hasattr(stream_res, "get_output"):
                try:
                    output_preview = await stream_res.get_output()
                except Exception:
                    output_preview = ""
            self._commit_run(
                all_messages=stream_res.all_messages(),
                new_messages=stream_res.new_messages(),
                prompt=prompt,
                output=output_preview,
                usage_source=stream_res,
                duration_ms=duration_ms,
                metadata=metadata,
            )

    def clear(self) -> None:
        """Clear in-memory and persisted history for this session."""
        self._history = []
        self.store.delete(self.session_id)

    def export_json(self, output_path: Path | str) -> Path:
        """Export the full lossless session history as a JSON file."""
        dest = Path(output_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(_dump_messages_json(self._history), encoding="utf-8")
        return dest
