"""Scientific & experimental-physics AI presets built on top of ``pyomnix.ai.core``.

Serves both as ready-to-use workflows (figure review, pyflexlab measurement
supervision, literature extraction) and as reference patterns for building
domain-specific AI workflows on top of the PyOmnix foundation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from pyomnix.ai._compat import require_pydantic_ai
from pyomnix.ai.config import AISettings
from pyomnix.ai.core import run_structured, run_structured_sync
from pyomnix.ai.media import figure_to_binary_content, load_binary_content

if TYPE_CHECKING:
    from pydantic_ai import BinaryContent
    from pydantic_ai.models import Model
    from pydantic_ai.settings import ModelSettings

PLOT_REVIEW_INSTRUCTIONS = (
    "You are an experimental physics and scientific visualization reviewer. "
    "Evaluate plots rigorously for both physical features (hysteresis, transitions, "
    "noise, outliers, drift, saturation, missing branches) and publication figure quality "
    "(axis labels/units, readability, overlap, color contrast, legend clarity). "
    "Ground every observation strictly in what is visible in the figure and context."
)

MEASUREMENT_DECISION_INSTRUCTIONS = (
    "You are a scientific measurement quality supervisor for automated laboratory workflows "
    "(such as pyflexlab sweeps and grid scans). Inspect the provided measurement summary "
    "and optional plot, detect anomalies (open/short circuit, contact loss, excessive noise, "
    "instrument saturation, thermal/field drift, incomplete sweeps), and output a conservative, "
    "actionable decision. Prefer 'pause_for_human' over risky autonomous parameter jumps when "
    "evidence is ambiguous."
)

LITERATURE_NOTE_INSTRUCTIONS = (
    "You are a scientific literature analyst. Extract accurate, structured notes from the "
    "provided paper or text. Never invent authors, numbers, materials, or metrics that are "
    "not explicitly stated in the source."
)


class PlotReview(BaseModel):
    """Structured review of an experimental or publication scientific plot."""

    quality_score: int = Field(ge=1, le=10, description="Overall figure quality score (1-10).")
    is_publication_ready: bool = Field(
        description="Whether the figure is ready for publication without major visual fixes."
    )
    summary: str = Field(description="Concise summary of what the plot shows.")
    physical_observations: list[str] = Field(
        default_factory=list,
        description="Observed physical trends, features, or transitions.",
    )
    anomalies: list[str] = Field(
        default_factory=list,
        description="Potential measurement artifacts, outliers, noise, or missing data.",
    )
    visual_issues: list[str] = Field(
        default_factory=list,
        description="Layout, labeling, unit, legend, or readability issues.",
    )
    suggested_fixes: list[str] = Field(
        default_factory=list,
        description="Concrete next steps to improve data processing or plotting.",
    )


class MeasurementDecision(BaseModel):
    """Structured closed-loop decision for automated measurement workflows (e.g. pyflexlab)."""

    status: Literal["normal", "warning", "anomaly", "stop_recommended"]
    recommended_action: Literal[
        "continue",
        "adjust_parameters",
        "repeat_scan",
        "pause_for_human",
        "abort",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    diagnosis: str = Field(description="Concise diagnostic explanation.")
    anomalies: list[str] = Field(default_factory=list)
    suggested_parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional parameter adjustments when recommended_action='adjust_parameters'.",
    )
    reasoning: str = Field(description="Brief supporting evidence from data/plot.")


class LiteratureNote(BaseModel):
    """Structured reading note extracted from a scientific paper or excerpt."""

    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    material_system: str | None = None
    methods: list[str] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    relevant_metrics: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    summary: str


def _coerce_visual_input(visual: Path | str | bytes | Any, *, dpi: int = 150) -> BinaryContent:
    require_pydantic_ai()
    from pydantic_ai import BinaryContent

    if isinstance(visual, BinaryContent):
        return visual
    if isinstance(visual, (Path, str)):
        return load_binary_content(visual)
    if isinstance(visual, bytes):
        return load_binary_content(visual, media_type="image/png")
    return figure_to_binary_content(visual, dpi=dpi)


async def review_plot(
    model: str | Model,
    visual: Path | str | bytes | Any,
    *,
    context: str = "",
    dpi: int = 150,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
) -> PlotReview:
    """Analyze a scientific figure (file path, bytes, Matplotlib or Plotly figure)."""
    binary = _coerce_visual_input(visual, dpi=dpi)
    prompt = "Review the attached scientific plot."
    if context.strip():
        prompt = f"{prompt}\n\nExperimental context:\n{context.strip()}"
    return await run_structured(
        model,
        prompt,
        PlotReview,
        instructions=PLOT_REVIEW_INSTRUCTIONS,
        images=[binary],
        settings=settings,
        model_settings=model_settings,
    )


def review_plot_sync(
    model: str | Model,
    visual: Path | str | bytes | Any,
    *,
    context: str = "",
    dpi: int = 150,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
) -> PlotReview:
    """Synchronous wrapper for ``review_plot``."""
    binary = _coerce_visual_input(visual, dpi=dpi)
    prompt = "Review the attached scientific plot."
    if context.strip():
        prompt = f"{prompt}\n\nExperimental context:\n{context.strip()}"
    return run_structured_sync(
        model,
        prompt,
        PlotReview,
        instructions=PLOT_REVIEW_INSTRUCTIONS,
        images=[binary],
        settings=settings,
        model_settings=model_settings,
    )


async def evaluate_measurement(
    model: str | Model,
    summary: Mapping[str, Any] | str,
    *,
    goal: str = "",
    visual: Path | str | bytes | Any | None = None,
    dpi: int = 150,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
) -> MeasurementDecision:
    """Evaluate a measurement summary (and optional plot) for closed-loop control."""
    serialized = (
        summary
        if isinstance(summary, str)
        else json.dumps(dict(summary), ensure_ascii=False, indent=2, default=str)
    )
    prompt_lines = ["Evaluate the following experimental measurement snapshot:"]
    if goal.strip():
        prompt_lines.append(f"Measurement goal: {goal.strip()}")
    prompt_lines.append(f"Data summary:\n{serialized}")
    images = [_coerce_visual_input(visual, dpi=dpi)] if visual is not None else None
    return await run_structured(
        model,
        "\n\n".join(prompt_lines),
        MeasurementDecision,
        instructions=MEASUREMENT_DECISION_INSTRUCTIONS,
        images=images,
        settings=settings,
        model_settings=model_settings,
    )


def evaluate_measurement_sync(
    model: str | Model,
    summary: Mapping[str, Any] | str,
    *,
    goal: str = "",
    visual: Path | str | bytes | Any | None = None,
    dpi: int = 150,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
) -> MeasurementDecision:
    """Synchronous wrapper for ``evaluate_measurement``."""
    serialized = (
        summary
        if isinstance(summary, str)
        else json.dumps(dict(summary), ensure_ascii=False, indent=2, default=str)
    )
    prompt_lines = ["Evaluate the following experimental measurement snapshot:"]
    if goal.strip():
        prompt_lines.append(f"Measurement goal: {goal.strip()}")
    prompt_lines.append(f"Data summary:\n{serialized}")
    images = [_coerce_visual_input(visual, dpi=dpi)] if visual is not None else None
    return run_structured_sync(
        model,
        "\n\n".join(prompt_lines),
        MeasurementDecision,
        instructions=MEASUREMENT_DECISION_INSTRUCTIONS,
        images=images,
        settings=settings,
        model_settings=model_settings,
    )


async def extract_literature_note(
    model: str | Model,
    *,
    text: str | None = None,
    file_path: Path | str | None = None,
    focus: str = "",
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
) -> LiteratureNote:
    """Extract a structured ``LiteratureNote`` from text and/or a PDF/document file."""
    if not text and file_path is None:
        raise ValueError("Provide at least one of 'text' or 'file_path'.")

    prompt_parts = ["Extract a structured literature note from the provided source."]
    if focus.strip():
        prompt_parts.append(f"Focus areas: {focus.strip()}")
    if text:
        prompt_parts.append(f"Source text:\n{text}")

    files = [file_path] if file_path is not None else None
    return await run_structured(
        model,
        "\n\n".join(prompt_parts),
        LiteratureNote,
        instructions=LITERATURE_NOTE_INSTRUCTIONS,
        files=files,
        settings=settings,
        model_settings=model_settings,
    )


def extract_literature_note_sync(
    model: str | Model,
    *,
    text: str | None = None,
    file_path: Path | str | None = None,
    focus: str = "",
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
) -> LiteratureNote:
    """Synchronous wrapper for ``extract_literature_note``."""
    if not text and file_path is None:
        raise ValueError("Provide at least one of 'text' or 'file_path'.")

    prompt_parts = ["Extract a structured literature note from the provided source."]
    if focus.strip():
        prompt_parts.append(f"Focus areas: {focus.strip()}")
    if text:
        prompt_parts.append(f"Source text:\n{text}")

    files = [file_path] if file_path is not None else None
    return run_structured_sync(
        model,
        "\n\n".join(prompt_parts),
        LiteratureNote,
        instructions=LITERATURE_NOTE_INSTRUCTIONS,
        files=files,
        settings=settings,
        model_settings=model_settings,
    )
