"""Comprehensive unit tests for PyOmnix's reusable AI & MCP foundation layer.

Covers all 6 foundation pillars designed for pyflexlab and downstream libraries:
1. Model profiles & FallbackModel resilience
2. Multi-turn AISession with JSON / SQLite persistence, streaming & tool-safe compaction
3. Hardware/state safety guardrails (bounds, dry-run, ApprovalRequired, ToolPolicy, UsageLimits)
4. Reproducible JSONL AuditLogger & usage accounting
5. Subagent delegation (agent_as_tool) & in-process pyomnix_function_toolset
6. Composable MCP server base (create_base_mcp_server + register_pyomnix_tools)
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyomnix.ai.audit import AuditLogger
from pyomnix.ai.config import AISettings, ProviderEndpoint
from pyomnix.ai.safety import validate_numeric_bounds
from pyomnix.mcp import (
    create_base_mcp_server,
    json_safe,
    register_pyomnix_tools,
    resolve_safe_path,
)

HAS_PYDANTIC_AI = importlib.util.find_spec("pydantic_ai") is not None
HAS_MCP = importlib.util.find_spec("mcp") is not None


class TestFoundationWithoutExternalAI:
    """Tests that run even when optional pyomnix[ai] / pyomnix[mcp] are not installed."""

    def test_model_profiles_from_json_and_env(self, tmp_path: Path, monkeypatch):
        cfg = tmp_path / "api_config.json"
        cfg.write_text(
            json.dumps(
                {
                    "profiles": {
                        "default": "deepseek:deepseek-chat",
                        "fast": "gemini:gemini-2.5-flash",
                        "vision": "gemini:gemini-2.5-pro",
                    }
                }
            ),
            encoding="utf-8",
        )
        for key in (
            "PYOMNIX_AI_MODEL",
            "PYOMNIX_AI_MODEL_FAST",
            "PYOMNIX_AI_MODEL_REASONING",
            "PYOMNIX_AI_MODEL_VISION",
            "PYOMNIX_AI_PROFILE_LAB",
        ):
            monkeypatch.delenv(key, raising=False)

        monkeypatch.setenv("PYOMNIX_AI_MODEL_FAST", "openai:gpt-4.1-mini")
        monkeypatch.setenv("PYOMNIX_AI_PROFILE_LAB", "anthropic:claude-sonnet-4-5")

        settings = AISettings.load(config_path=cfg, use_dotenv=False)
        assert settings.resolve_model_spec("default") == "deepseek:deepseek-chat"
        assert settings.resolve_model_spec("fast") == "openai:gpt-4.1-mini"
        assert settings.resolve_model_spec("vision") == "gemini:gemini-2.5-pro"
        assert settings.resolve_model_spec("lab") == "anthropic:claude-sonnet-4-5"
        assert settings.resolve_model_spec("openai:gpt-4.1") == "openai:gpt-4.1"

        with pytest.raises(ValueError, match="unknown profile"):
            settings.resolve_model_spec("nonexistent_role")

    def test_cloud_credentials_without_project(self, tmp_path: Path, monkeypatch):
        for key in ("GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_LOCATION", "VERTEX_LOCATION"):
            monkeypatch.delenv(key, raising=False)
        cfg = tmp_path / "api_config.json"
        cfg.write_text(
            '{"google_cloud":{"credentials_path":"service.json","location":"us-central1"}}',
            encoding="utf-8",
        )
        cloud = AISettings.load(config_path=cfg, use_dotenv=False).google_cloud
        assert cloud.credentials_path == "service.json"
        assert cloud.location == "us-central1"

    def test_validate_numeric_bounds(self):
        validate_numeric_bounds({"target_t": 5.0, "rate": 0.1}, {"target_t": (-9.0, 9.0)})
        with pytest.raises(ValueError, match="exceeds maximum"):
            validate_numeric_bounds({"target_t": 12.0}, {"target_t": (-9.0, 9.0)})
        with pytest.raises(ValueError, match="below minimum"):
            validate_numeric_bounds({"target_t": -10.0}, {"target_t": (-9.0, 9.0)})
        with pytest.raises(ValueError, match="finite"):
            validate_numeric_bounds({"target_t": float("nan")}, {"target_t": (-9.0, 9.0)})

    def test_audit_logger_jsonl_roundtrip_and_summary(self, tmp_path: Path):
        log_path = tmp_path / "pyflexlab_audit.jsonl"
        audit = AuditLogger(app_name="pyflexlab", path=log_path)

        audit.record(
            model="gemini-2.5-flash",
            session_id="run-1",
            prompt="Check B sweep",
            output="normal",
            usage={"input_tokens": 100, "output_tokens": 25, "total_tokens": 125, "requests": 1},
            duration_ms=120.5,
            metadata={"sample": "Fe3GeTe2"},
        )
        audit.record(
            model="gemini-2.5-flash",
            session_id="run-1",
            prompt="Ramp field",
            status="error",
            error="TimeoutError: exceeded",
            duration_ms=50.0,
        )

        summary = audit.summary()
        assert summary["runs"] == 2
        assert summary["errors"] == 1
        assert summary["total_tokens"] == 125

        loaded = AuditLogger.read_records(log_path)
        assert len(loaded) == 2
        assert loaded[0].app_name == "pyflexlab"
        assert loaded[0].metadata["sample"] == "Fe3GeTe2"
        assert loaded[1].status == "error"

    def test_mcp_base_helpers(self, tmp_path: Path):
        sample = tmp_path / "data.csv"
        sample.write_text("a,b\n1,2\n", encoding="utf-8")
        assert resolve_safe_path("data.csv", root_dir=tmp_path) == sample.resolve()

        payload = json_safe(
            {"val": np.float64(1.5), "nan": float("nan"), "arr": np.array([1, 2]), "p": sample}
        )
        assert payload["val"] == 1.5
        assert payload["nan"] is None
        assert payload["arr"] == [1, 2]
        assert payload["p"] == str(sample)


@pytest.mark.skipif(not HAS_PYDANTIC_AI, reason="Requires optional pyomnix[ai] dependencies")
class TestAIFoundationWithPydanticAI:
    """Full foundation tests against real PydanticAI v2 (zero live network)."""

    def test_create_model_via_profile_and_fallback_failover(self):
        from pydantic_ai.exceptions import ModelAPIError
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.models.test import TestModel

        from pyomnix.ai import create_agent, create_fallback_model, create_model

        settings = AISettings(
            profiles={"fast": "openai:gpt-4.1-mini"},
            openai=ProviderEndpoint(api_key="k-test"),
        )
        fast_model = create_model("fast", settings=settings)
        assert isinstance(fast_model, OpenAIChatModel)
        assert fast_model.model_name == "gpt-4.1-mini"

        def _failing(_messages, _info):
            raise ModelAPIError(model_name="primary", message="simulated 429")

        fb_model = create_fallback_model(
            [FunctionModel(_failing), TestModel(custom_output_text="backup succeeded")]
        )
        agent = create_agent(fb_model)
        result = agent.run_sync("ping")
        assert result.output == "backup succeeded"

    def test_guarded_tool_rejects_unknown_bound(self):
        from pyomnix.ai import guarded_tool

        def set_value(x: float) -> float:
            return x

        with pytest.raises(ValueError, match="target"):
            guarded_tool(set_value, risk="hardware", bounds={"target": (0, 1)})

    def test_guarded_tool_bounds_dry_run_and_approval_override(self):
        from pydantic_ai.models.test import TestModel

        from pyomnix.ai import (
            AISession,
            ApprovalDecision,
            AuditLogger,
            create_agent,
            default_usage_limits,
            guarded_tool,
            run_with_approval_sync,
        )

        executed_fields: list[float] = []

        @guarded_tool(risk="hardware", bounds={"target_t": (-9.0, 9.0)})
        def set_magnetic_field(target_t: float) -> str:
            """Set superconducting magnet field in Tesla."""
            executed_fields.append(target_t)
            return f"field={target_t}"

        agent = create_agent(
            TestModel(call_tools=["set_magnetic_field"]),
            tools=[set_magnetic_field],
            allow_approval=True,
        )

        # 1) Approve with safe override_args (clamping setpoint to 3.5 T)
        seen_requests = []

        def approve_clamped(requests):
            seen_requests.extend(requests)
            return {
                req.tool_call_id: ApprovalDecision(approved=True, override_args={"target_t": 3.5})
                for req in requests
            }

        res = run_with_approval_sync(
            agent,
            "Ramp field",
            approver=approve_clamped,
            usage_limits=default_usage_limits(request_limit=10, tool_calls_limit=5),
        )
        assert len(seen_requests) == 1
        assert seen_requests[0].tool_name == "set_magnetic_field"
        assert seen_requests[0].metadata["risk"] == "hardware"
        assert seen_requests[0].metadata["bounds"] == {"target_t": [-9.0, 9.0]}
        assert executed_fields == [3.5]
        assert "3.5" in str(res.output)

        # 2) Deny execution — hardware function must NOT be called
        executed_fields.clear()
        res_denied = run_with_approval_sync(
            agent,
            "Ramp field again",
            approver=lambda reqs: {
                r.tool_call_id: ApprovalDecision(approved=False, reason="cryostat warming")
                for r in reqs
            },
        )
        assert executed_fields == []
        assert res_denied.output is not None

        # 3) Dry-run mode skips real execution even without approval pause
        dry_called: list[bool] = []

        @guarded_tool(risk="state_change", requires_approval=False, dry_run=True)
        def set_temp(target_k: float) -> str:
            """Set cryostat temperature."""
            dry_called.append(True)
            return f"T={target_k}"

        dry_agent = create_agent(TestModel(call_tools=["set_temp"]), tools=[set_temp])
        dry_res = dry_agent.run_sync("Set T=4.2K")
        assert dry_called == []
        assert "dry_run" in str(dry_res.output)

        # 4) AISession integrates approver + AuditLogger seamlessly
        audit = AuditLogger(app_name="pyflexlab", persist=False)
        session = AISession(agent, session_id="lab-01", audit=audit, approver=approve_clamped)
        session.run_sync("Set field via session")
        assert executed_fields == [3.5]
        assert audit.summary()["runs"] == 1
        assert audit.summary()["tool_calls"] >= 1
        # TestModel schedules tools only on the first turn of a history.
        async_session = AISession(agent, session_id="lab-02", audit=audit, approver=approve_clamped)
        asyncio.run(async_session.run("Set field asynchronously"))
        assert executed_fields == [3.5, 3.5]
        assert len(audit.records) == 2
        for record in audit.records:
            call = record.tool_calls[0]
            assert call["args"] == {"target_t": 3.5}
            assert call["requested_args"] == {"target_t": 0.0}

    def test_json_session_ids_round_trip_without_aliasing(self, tmp_path: Path):
        from pydantic_ai.messages import ModelRequest, UserPromptPart

        from pyomnix.ai import JsonSessionStore

        store = JsonSessionStore(tmp_path)
        ids = ["lab/1", "lab_1", "lab:1", "~6c61622f31"]
        for sid in ids:
            store.save(sid, [ModelRequest(parts=[UserPromptPart(sid)])])
        assert (tmp_path / "lab_1.json").is_file()
        assert store.list_sessions() == sorted(ids)
        store.delete("lab:1")
        assert store.load("lab:1") == []
        for sid in set(ids) - {"lab:1"}:
            assert store.load(sid)[0].parts[0].content == sid

    def test_session_persistence_json_sqlite_stream_and_compaction(self, tmp_path: Path):
        from pydantic_ai.models.test import TestModel

        from pyomnix.ai import (
            AISession,
            AuditLogger,
            JsonSessionStore,
            SqliteSessionStore,
            compact_message_history,
            create_agent,
        )

        # JSON store roundtrip across separate AISession instances
        json_store = JsonSessionStore(tmp_path / "sessions")
        agent = create_agent(TestModel(custom_output_text="acknowledged"))
        s1 = AISession(agent, session_id="cooldown-01", store=json_store)
        s1.run_sync("Turn 1")
        s1.run_sync("Turn 2")
        assert len(s1.history) == 4
        assert "cooldown-01" in json_store.list_sessions()

        s1_reloaded = AISession(agent, session_id="cooldown-01", store=json_store)
        assert len(s1_reloaded.history) == 4
        exported = s1_reloaded.export_json(tmp_path / "export.json")
        assert exported.is_file()

        # SQLite store roundtrip + metadata listing
        sql_store = SqliteSessionStore(tmp_path / "lab_sessions.db")
        s2 = AISession(agent, session_id="scan-99", store=sql_store, max_history_messages=2)
        s2.run_sync("Step A")
        s2.run_sync("Step B")
        meta = sql_store.list_session_metadata()
        assert len(meta) == 1
        assert meta[0]["session_id"] == "scan-99"

        # Streaming updates history & audit automatically
        audit = AuditLogger(app_name="stream_test", persist=False)
        s_stream = AISession(agent, session_id="stream-1", audit=audit)

        async def _run_stream():
            async with s_stream.stream("Stream hello") as stream:
                return [chunk async for chunk in stream.stream_text(delta=True)]

        chunks = asyncio.run(_run_stream())
        assert "".join(chunks) == "acknowledged"
        assert len(s_stream.history) == 2
        assert audit.summary()["runs"] == 1

        # Compaction never orphans a tool-return message at index 0
        def echo(text: str) -> str:
            """Echo text."""
            return text

        tool_agent = create_agent(TestModel(call_tools=["echo"]), tools=[echo])
        tool_res = tool_agent.run_sync("Call echo")
        msgs = tool_res.all_messages()
        assert len(msgs) >= 4
        compacted = compact_message_history(msgs, max_messages=2)
        first_parts = [getattr(p, "part_kind", "") for p in getattr(compacted[0], "parts", ())]
        assert "tool-return" not in first_parts

    def test_delegation_respects_exhausted_parent_budget(self):
        from pydantic_ai import UsageLimits
        from pydantic_ai.exceptions import UsageLimitExceeded
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.models.test import TestModel

        from pyomnix.ai import agent_as_tool, create_agent

        def unexpected_request(messages, info):
            pytest.fail("Subagent called after the parent consumed its request budget")

        child = create_agent(FunctionModel(unexpected_request))
        delegate = agent_as_tool(child, name="consult", description="Consult a specialist")
        parent = create_agent(TestModel(call_tools=["consult"]), tools=[delegate])
        with pytest.raises(UsageLimitExceeded):
            parent.run_sync("Ask", usage_limits=UsageLimits(request_limit=1))

    def test_plateau_window_validation(self, tmp_path: Path):
        from pyomnix.ai import pyomnix_function_toolset

        (tmp_path / "events.csv").write_text(
            "cycle_id,pulse_id,I_read,time_since_pulse_s\n1,1,1,0\n1,1,99,2\n",
            encoding="utf-8",
        )
        tools = pyomnix_function_toolset(root_dir=tmp_path)
        summarize = tools.tools["summarize_plateau_events"].function
        with pytest.raises(ValueError, match="time_window"):
            summarize("events.csv", time_window=[1])
        result = summarize("events.csv", time_window=[1, 3])
        assert result["events_preview"][0]["I_read_mean"] == 99

    def test_agent_as_tool_and_in_process_function_toolset_with_policy(self, tmp_path: Path):
        from pydantic_ai.models.test import TestModel

        from pyomnix.ai import (
            ToolPolicy,
            agent_as_tool,
            create_agent,
            pyomnix_function_toolset,
        )

        # Create sample tabular file
        csv_path = tmp_path / "hall.csv"
        pd.DataFrame({"B": [-1.0, 0.0, 1.0], "Rxy": [-2.0, 0.0, 2.0]}).to_csv(
            csv_path, index=False
        )

        # 1) In-process FunctionToolset + ToolPolicy allowlist
        policy = ToolPolicy(allow=["list_palettes", "inspect_tabular_file"])
        toolset = pyomnix_function_toolset(root_dir=tmp_path, policy=policy)
        lab_agent = create_agent(
            TestModel(call_tools=["list_palettes"]),
            toolsets=[toolset],
        )
        res = lab_agent.run_sync("List palettes")
        assert "discrete_count" in str(res.output)

        # 2) Subagent delegation via agent_as_tool
        specialist = create_agent(TestModel(custom_output_text="specialist verdict: OK"))
        specialist_tool = agent_as_tool(
            specialist,
            name="consult_specialist",
            description="Delegate specialized diagnosis to a subagent.",
        )
        coordinator = create_agent(
            TestModel(call_tools=["consult_specialist"]),
            tools=[specialist_tool],
        )
        coord_res = coordinator.run_sync("Check with specialist")
        assert "specialist verdict: OK" in str(coord_res.output)
        # Parent usage includes subagent request thanks to forward_usage=True
        assert coord_res.usage.requests >= 2


@pytest.mark.skipif(not HAS_MCP, reason="Requires optional pyomnix[mcp] dependency")
def test_composable_mcp_server_for_downstream_library(tmp_path: Path):
    """Simulate pyflexlab composing its own tools with PyOmnix's 9 scientific tools."""
    server = create_base_mcp_server("pyflexlab", instructions="Lab hardware & analysis MCP")
    register_pyomnix_tools(server, root_dir=tmp_path, register_skill_resource=True)

    @server.tool()
    def get_cryostat_temp() -> dict[str, float]:
        """Read current cryostat temperature in Kelvin."""
        return {"temperature_k": 4.2}

    if hasattr(server, "_tool_manager"):
        tool_names = set(server._tool_manager._tools.keys())
        assert "get_cryostat_temp" in tool_names
        assert "inspect_tabular_file" in tool_names
        assert "inspect_grid_file" in tool_names
        assert "render_scientific_plot" in tool_names
