"""Unit tests for the modern ``pyomnix.ai`` package."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from pyomnix.ai.config import (
    AISettings,
    ProviderEndpoint,
    canonicalize_provider_name,
)
from pyomnix.ai.models import create_model, parse_model_spec

HAS_PYDANTIC_AI = importlib.util.find_spec("pydantic_ai") is not None


class TestAIConfig:
    """Configuration loading works with pydantic alone (no network required)."""

    def test_canonicalize_provider_aliases(self):
        assert canonicalize_provider_name("GPT") == "openai"
        assert canonicalize_provider_name("claude") == "anthropic"
        assert canonicalize_provider_name("google_genai") == "gemini"
        assert canonicalize_provider_name("google-vertexai") == "google_cloud"
        assert canonicalize_provider_name("vertex") == "google_cloud"
        assert canonicalize_provider_name("openai-compatible") == "openai_compatible"
        assert canonicalize_provider_name("SiliconFlow") == "siliconflow"

    def test_env_overrides_legacy_json_and_all_fields_optional(self, tmp_path: Path, monkeypatch):
        cfg_file = tmp_path / "api_config.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "langsmith": {"api_key": "ls-ignored", "base_url": "https://smith.example"},
                    "deepseek": {"api_key": "json-ds-key", "base_url": "https://api.deepseek.com"},
                    "google_genai": {"api_key": "json-gem-key"},
                    "google_vertexai": {
                        "api_key": "json-vertex-key",
                        "provider_kwargs": {"project": "proj-json", "location": "us-central1"},
                    },
                    "siliconflow": {
                        "api_key": "sf-key",
                        "base_url": "https://api.siliconflow.cn/v1",
                    },
                    "unknown_extra_field": 123,
                }
            ),
            encoding="utf-8",
        )

        # Clear relevant env vars then override only deepseek and openai
        for key in (
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "ANTHROPIC_API_KEY",
            "DEEPSEEK_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_CLOUD_LOCATION",
            "GOOGLE_CLOUD_API_KEY",
            "OPENAI_COMPATIBLE_BASE_URL",
            "OPENAI_COMPATIBLE_API_KEY",
            "PYOMNIX_AI_MODEL",
        ):
            monkeypatch.delenv(key, raising=False)

        monkeypatch.setenv("DEEPSEEK_API_KEY", "env-ds-key")
        monkeypatch.setenv("OPENAI_API_KEY", "env-oai-key")

        settings = AISettings.load(config_path=cfg_file, use_dotenv=False)

        assert settings.deepseek.api_key == "env-ds-key"
        assert settings.deepseek.base_url == "https://api.deepseek.com"
        assert settings.openai.api_key == "env-oai-key"
        assert settings.gemini.api_key == "json-gem-key"
        assert settings.google_cloud.project == "proj-json"
        assert settings.google_cloud.location == "us-central1"
        assert settings.anthropic.api_key is None
        assert "siliconflow" in settings.custom_providers
        assert "langsmith" not in settings.custom_providers

        # Secrets must never leak in repr()
        assert "env-ds-key" not in repr(settings)
        assert "sf-key" not in repr(settings.custom_providers["siliconflow"])

        configured = settings.configured_providers()
        assert {"deepseek", "gemini", "google_cloud", "openai", "siliconflow"} <= set(configured)
        assert "anthropic" not in configured

    def test_parse_model_spec_handles_colon_in_model_tag(self):
        assert parse_model_spec("openai_compatible:qwen2.5:32b") == (
            "openai_compatible",
            "qwen2.5:32b",
        )
        assert parse_model_spec("google_genai:gemini-2.5-flash") == ("gemini", "gemini-2.5-flash")
        with pytest.raises(ValueError, match="provider:model_name"):
            parse_model_spec("deepseek-chat")


@pytest.mark.skipif(HAS_PYDANTIC_AI, reason="Only relevant when pydantic-ai is not installed")
def test_helpful_import_error_without_pydantic_ai():
    with pytest.raises(ImportError, match=r"pyomnix\[ai\]"):
        create_model("openai:gpt-4.1")


@pytest.mark.skipif(not HAS_PYDANTIC_AI, reason="Requires optional pyomnix[ai] dependencies")
class TestPydanticAIIntegration:
    """Full tests against PydanticAI v2 using TestModel (zero network)."""

    def test_create_model_all_six_providers(self):
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.models.deepseek import DeepSeekChatModel
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.models.openai import OpenAIChatModel

        settings = AISettings(
            openai=ProviderEndpoint(api_key="test-oai"),
            anthropic=ProviderEndpoint(api_key="test-ant"),
            deepseek=ProviderEndpoint(api_key="test-ds"),
            gemini=ProviderEndpoint(api_key="test-gem"),
            google_cloud=ProviderEndpoint(api_key="test-gcp"),
            openai_compatible=ProviderEndpoint(
                api_key="test-compat",
                base_url="http://localhost:11434/v1",
            ),
            custom_providers={
                "siliconflow": ProviderEndpoint(
                    api_key="test-sf",
                    base_url="https://api.siliconflow.cn/v1",
                )
            },
        )

        assert isinstance(create_model("openai:gpt-4.1", settings=settings), OpenAIChatModel)
        assert isinstance(
            create_model("anthropic:claude-sonnet-4-5", settings=settings), AnthropicModel
        )
        assert isinstance(
            create_model("deepseek:deepseek-chat", settings=settings), DeepSeekChatModel
        )
        assert isinstance(
            create_model("gemini:gemini-2.5-flash", settings=settings), GoogleModel
        )
        assert isinstance(
            create_model("google_cloud:gemini-2.5-pro", settings=settings), GoogleModel
        )
        compat = create_model("openai_compatible:qwen2.5:32b", settings=settings)
        assert isinstance(compat, OpenAIChatModel)
        assert compat.model_name == "qwen2.5:32b"

        sf_model = create_model("siliconflow:deepseek-ai/DeepSeek-V3", settings=settings)
        assert isinstance(sf_model, OpenAIChatModel)

        with pytest.raises(ValueError, match="requires 'base_url'"):
            create_model("openai_compatible:llama3", settings=AISettings())

    def test_figure_and_file_binary_content(self, tmp_path: Path):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from pyomnix.ai import build_user_prompt, figure_to_binary_content, load_binary_content

        fig = Figure(figsize=(3, 2))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.plot([0, 1, 2], [0, 1, 4])

        bc = figure_to_binary_content(fig, dpi=100)
        assert bc.media_type == "image/png"
        assert bc.data.startswith(b"\x89PNG")

        png_path = tmp_path / "sample.png"
        png_path.write_bytes(bc.data)
        loaded = load_binary_content(png_path)
        assert loaded.media_type == "image/png"
        assert loaded.data == bc.data

        prompt = build_user_prompt("Inspect plot", figures=[fig], images=[png_path])
        assert isinstance(prompt, list)
        assert len(prompt) == 3

        with pytest.raises(ValueError, match="exceeds limit"):
            load_binary_content(b"0123456789", max_bytes=4)

    def test_scientific_structured_workflows_with_test_model(self, tmp_path: Path):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from pydantic_ai.models.test import TestModel

        from pyomnix.ai import (
            LiteratureNote,
            MeasurementDecision,
            PlotReview,
            evaluate_measurement_sync,
            extract_literature_note_sync,
            review_plot_sync,
        )

        fig = Figure(figsize=(3, 2))
        FigureCanvasAgg(fig)
        fig.add_subplot(111).plot([-1, 0, 1], [1, 0, 1])

        plot_model = TestModel(
            custom_output_args={
                "quality_score": 8,
                "is_publication_ready": True,
                "summary": "Parabolic magnetoresistance curve.",
                "physical_observations": ["Symmetric positive MR"],
                "anomalies": [],
                "visual_issues": [],
                "suggested_fixes": [],
            }
        )
        review = review_plot_sync(plot_model, fig, context="2K MR sweep")
        assert isinstance(review, PlotReview)
        assert review.quality_score == 8
        assert review.is_publication_ready is True

        decision_model = TestModel(
            custom_output_args={
                "status": "warning",
                "recommended_action": "pause_for_human",
                "confidence": 0.85,
                "diagnosis": "Temperature drifted by 0.4 K during sweep.",
                "anomalies": ["thermal drift"],
                "suggested_parameters": {"wait_s": 5.0},
                "reasoning": "Mean T deviated from 2.0 K setpoint.",
            }
        )
        decision = evaluate_measurement_sync(
            decision_model,
            {"temperature_K": {"min": 1.9, "max": 2.4}, "points": 100},
            goal="Keep T stable at 2.0 K",
            visual=fig,
        )
        assert isinstance(decision, MeasurementDecision)
        assert decision.recommended_action == "pause_for_human"

        pdf_file = tmp_path / "paper.txt"
        pdf_file.write_text(
            "Anomalous Hall effect in Fe3GeTe2 measured at 4.2 K.",
            encoding="utf-8",
        )
        lit_model = TestModel(
            custom_output_args={
                "title": "Anomalous Hall effect in Fe3GeTe2",
                "authors": ["A. Researcher"],
                "year": 2025,
                "material_system": "Fe3GeTe2",
                "methods": ["Hall transport"],
                "key_findings": ["Strong AHE at 4.2 K"],
                "relevant_metrics": {"T_c": "220 K"},
                "tags": ["AHE", "2D magnet"],
                "summary": "Transport study of Fe3GeTe2.",
            }
        )
        note = extract_literature_note_sync(lit_model, file_path=pdf_file, focus="AHE")
        assert isinstance(note, LiteratureNote)
        assert note.material_system == "Fe3GeTe2"

    def test_run_batch_preserves_order_and_handles_errors(self):
        from pyomnix.ai import run_batch

        async def worker(val: int) -> int:
            await asyncio.sleep(0.01 * (4 - val))
            if val == 2:
                raise RuntimeError("boom")
            return val * 10

        results = asyncio.run(run_batch([1, 2, 3], worker, max_concurrency=2))
        assert [r.index for r in results] == [0, 1, 2]
        assert results[0].ok and results[0].output == 10
        assert not results[1].ok and "RuntimeError: boom" in (results[1].error or "")
        assert results[2].ok and results[2].output == 30

    def test_mcp_toolset_builders(self, tmp_path: Path):
        from pydantic_ai.mcp import MCPToolset

        from pyomnix.ai import mcp_http_toolset, mcp_stdio_toolset, pyomnix_mcp_toolset

        assert isinstance(pyomnix_mcp_toolset(root_dir=tmp_path), MCPToolset)
        assert isinstance(mcp_stdio_toolset("python", ["-V"]), MCPToolset)
        assert isinstance(mcp_http_toolset("http://localhost:8000/mcp"), MCPToolset)
