"""Model and provider factory built on PydanticAI v2.

Supports:
- ``openai:<model>``
- ``anthropic:<model>``
- ``deepseek:<model>``
- ``gemini:<model>`` (Google AI Studio / Gemini API)
- ``google_cloud:<model>`` (Google Cloud Vertex AI)
- ``openai_compatible:<model>`` or ``<custom_provider>:<model>``
- Logical profile aliases configured in ``AISettings.profiles`` (e.g. ``'default'``,
  ``'fast'``, ``'reasoning'``, ``'vision'``)
- Multi-model resilience via ``create_fallback_model([...])``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pyomnix.ai._compat import require_pydantic_ai
from pyomnix.ai.config import AISettings, ProviderEndpoint, canonicalize_provider_name

if TYPE_CHECKING:
    from pydantic_ai.models import Model
    from pydantic_ai.settings import ModelSettings


def parse_model_spec(model_spec: str) -> tuple[str, str]:
    """Parse ``'provider:model_name'`` into ``(canonical_provider, model_name)``.

    Splits on the first colon so model tags containing colons
    (e.g. ``'openai_compatible:qwen2.5:32b'``) remain intact.
    """
    spec = model_spec.strip()
    if ":" not in spec:
        raise ValueError(
            f"Invalid model spec {model_spec!r}. Expected 'provider:model_name', "
            "for example 'gemini:gemini-2.5-flash' or 'deepseek:deepseek-chat'."
        )
    raw_provider, model_name = spec.split(":", 1)
    raw_provider = raw_provider.strip()
    model_name = model_name.strip()
    if not raw_provider or not model_name:
        raise ValueError(
            f"Invalid model spec {model_spec!r}. Both provider and model_name must be non-empty."
        )
    return canonicalize_provider_name(raw_provider), model_name


def _load_gcp_credentials(credentials_path: str) -> Any:
    try:
        from google.oauth2 import service_account
    except ImportError as exc:
        raise ImportError(
            "Loading service account credentials requires google-auth "
            "(included in 'pyomnix[ai]')."
        ) from exc
    return service_account.Credentials.from_service_account_file(credentials_path)


def create_model(
    model_spec: str | Model,
    *,
    settings: AISettings | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    project: str | None = None,
    location: str | None = None,
    credentials: Any | None = None,
    credentials_path: str | None = None,
    provider_name: str | None = None,
    model_settings: ModelSettings | None = None,
) -> Model:
    """Create a PydanticAI ``Model`` for any supported provider or configured profile.

    If ``model_spec`` is already a PydanticAI ``Model`` instance (including
    ``TestModel`` / ``FunctionModel``), it is returned unchanged.
    """
    require_pydantic_ai()

    from pydantic_ai.models import Model as PydanticAIModel
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.deepseek import DeepSeekChatModel
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    if isinstance(model_spec, PydanticAIModel):
        return model_spec

    resolved_settings = settings or AISettings.load()
    resolved_spec = resolved_settings.resolve_model_spec(model_spec)
    raw_provider, model_name = parse_model_spec(resolved_spec)
    canonical, endpoint, is_custom_compatible = resolved_settings.get_endpoint(raw_provider)

    merged = endpoint.merged_with(
        ProviderEndpoint(
            api_key=api_key,
            base_url=base_url,
            project=project,
            location=location,
            credentials_path=credentials_path,
        )
    )

    if canonical == "openai":
        provider = OpenAIProvider(api_key=merged.api_key, base_url=merged.base_url)
        return OpenAIChatModel(model_name, provider=provider, settings=model_settings)

    if canonical == "deepseek":
        provider = DeepSeekProvider(api_key=merged.api_key, base_url=merged.base_url)
        return DeepSeekChatModel(model_name, provider=provider, settings=model_settings)

    if canonical == "anthropic":
        provider = AnthropicProvider(api_key=merged.api_key, base_url=merged.base_url)
        return AnthropicModel(model_name, provider=provider, settings=model_settings)

    if canonical == "gemini":
        provider = GoogleProvider(api_key=merged.api_key, base_url=merged.base_url)
        return GoogleModel(model_name, provider=provider, settings=model_settings)

    if canonical == "google_cloud":
        resolved_credentials = credentials
        if resolved_credentials is None and merged.credentials_path:
            resolved_credentials = _load_gcp_credentials(merged.credentials_path)
        provider = GoogleCloudProvider(
            api_key=merged.api_key,
            credentials=resolved_credentials,
            project=merged.project,
            location=merged.location,
            base_url=merged.base_url,
        )
        return GoogleModel(model_name, provider=provider, settings=model_settings)

    # OpenAI-compatible gateway (generic or custom named endpoint in api_config.json)
    if is_custom_compatible:
        if not merged.base_url:
            raise ValueError(
                f"Provider {canonical!r} uses OpenAI-compatible mode and requires 'base_url'. "
                "Pass base_url=..., set OPENAI_COMPATIBLE_BASE_URL, or configure it in "
                "api_config.json."
            )
        compat_provider = OpenAICompatibleProvider(
            name=provider_name or canonical,
            base_url=merged.base_url,
            api_key=merged.api_key,
        )
        return OpenAIChatModel(model_name, provider=compat_provider, settings=model_settings)

    raise ValueError(f"Unsupported provider: {canonical!r}")


def create_fallback_model(
    model_specs: Sequence[str | Model],
    *,
    settings: AISettings | None = None,
    model_settings: ModelSettings | None = None,
    fallback_on: tuple[type[Exception], ...] | None = None,
) -> Model:
    """Create a resilient ``FallbackModel`` that automatically fails over across providers.

    Ideal for unattended or overnight workflows (e.g. ``pyflexlab`` measurement loops)
    where a single provider rate-limit or transient API outage should not halt execution.
    """
    require_pydantic_ai()
    from pydantic_ai.models.fallback import FallbackModel

    if not model_specs:
        raise ValueError("model_specs must contain at least one model spec or Model instance.")

    resolved_settings = settings or AISettings.load()
    resolved_models = [
        create_model(spec, settings=resolved_settings, model_settings=model_settings)
        for spec in model_specs
    ]
    if len(resolved_models) == 1:
        return resolved_models[0]

    first, *rest = resolved_models
    if fallback_on is not None:
        return FallbackModel(first, *rest, fallback_on=fallback_on)
    return FallbackModel(first, *rest)


def list_configured_providers(settings: AISettings | None = None) -> list[str]:
    """List provider names that have credentials or endpoint settings configured."""
    resolved_settings = settings or AISettings.load()
    return resolved_settings.configured_providers()
