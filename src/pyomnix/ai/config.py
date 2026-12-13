"""Flexible, env-first configuration for PyOmnix AI foundation and downstream libraries.

Supported providers:
- ``openai``
- ``anthropic``
- ``deepseek``
- ``gemini`` (aliases: ``google``, ``google_genai``, ``aistudio``, ``genai``)
- ``google_cloud`` (aliases: ``vertex``, ``vertexai``, ``google_vertexai``, ``gcp``)
- ``openai_compatible`` (plus any custom named provider with ``base_url``/``api_key``)

Model profiles (role aliases):
- Configure logical model roles such as ``default``, ``fast``, ``reasoning``, ``vision``
  via env vars (``PYOMNIX_AI_MODEL``, ``PYOMNIX_AI_MODEL_FAST``,
  ``PYOMNIX_AI_MODEL_REASONING``, ``PYOMNIX_AI_MODEL_VISION``, or any
  ``PYOMNIX_AI_PROFILE_<NAME>``) or via ``"profiles": {...}`` in ``api_config.json``.

Precedence (highest to lowest):
1. Explicit function arguments passed to ``create_model`` / ``AISettings``
2. Environment variables (including ``.env`` when ``python-dotenv`` is available)
3. Optional legacy ``{OMNIX_PATH}/api_config.json`` (all providers optional)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from pyomnix import consts
from pyomnix.omnix_logger import get_logger

logger = get_logger(__name__)

BUILTIN_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "deepseek",
        "gemini",
        "google_cloud",
        "openai_compatible",
    }
)

PROVIDER_ALIASES: dict[str, str] = {
    "openai": "openai",
    "gpt": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "deepseek": "deepseek",
    "gemini": "gemini",
    "google": "gemini",
    "google_genai": "gemini",
    "google-genai": "gemini",
    "genai": "gemini",
    "aistudio": "gemini",
    "google_cloud": "google_cloud",
    "google-cloud": "google_cloud",
    "google_vertexai": "google_cloud",
    "google-vertexai": "google_cloud",
    "vertexai": "google_cloud",
    "vertex": "google_cloud",
    "gcp": "google_cloud",
    "openai_compatible": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "compatible": "openai_compatible",
    "custom": "openai_compatible",
}

# Non-LLM keys from legacy api_config.json that should not be treated as chat providers
_NON_LLM_CONFIG_KEYS = frozenset({"langsmith", "gdrive_key", "request_appendix", "profiles"})

_ENV_SPECS: dict[str, dict[str, tuple[str, ...]]] = {
    "openai": {
        "api_key": ("OPENAI_API_KEY",),
        "base_url": ("OPENAI_BASE_URL",),
    },
    "anthropic": {
        "api_key": ("ANTHROPIC_API_KEY",),
        "base_url": ("ANTHROPIC_BASE_URL",),
    },
    "deepseek": {
        "api_key": ("DEEPSEEK_API_KEY",),
        "base_url": ("DEEPSEEK_BASE_URL",),
    },
    "gemini": {
        "api_key": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "base_url": ("GEMINI_BASE_URL", "GOOGLE_GEMINI_BASE_URL"),
    },
    "google_cloud": {
        "api_key": ("GOOGLE_CLOUD_API_KEY", "VERTEX_API_KEY"),
        "base_url": ("GOOGLE_CLOUD_BASE_URL",),
        "project": ("GOOGLE_CLOUD_PROJECT", "GOOGLE_PROJECT_ID", "GCLOUD_PROJECT"),
        "location": ("GOOGLE_CLOUD_LOCATION", "VERTEX_LOCATION"),
        "credentials_path": ("GOOGLE_APPLICATION_CREDENTIALS",),
    },
    "openai_compatible": {
        "api_key": ("OPENAI_COMPATIBLE_API_KEY",),
        "base_url": ("OPENAI_COMPATIBLE_BASE_URL",),
    },
}

_BUILTIN_PROFILE_ENV_VARS: dict[str, tuple[str, ...]] = {
    "default": ("PYOMNIX_AI_MODEL", "PYOMNIX_AI_PROFILE_DEFAULT"),
    "fast": ("PYOMNIX_AI_MODEL_FAST", "PYOMNIX_AI_PROFILE_FAST"),
    "reasoning": ("PYOMNIX_AI_MODEL_REASONING", "PYOMNIX_AI_PROFILE_REASONING"),
    "vision": ("PYOMNIX_AI_MODEL_VISION", "PYOMNIX_AI_PROFILE_VISION"),
}
_PROFILE_ENV_PREFIX = "PYOMNIX_AI_PROFILE_"


def canonicalize_provider_name(provider: str) -> str:
    """Normalize known provider aliases while preserving custom provider names."""
    normalized = provider.strip().lower()
    return PROVIDER_ALIASES.get(normalized, normalized)


def _first_env(names: tuple[str, ...]) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return None


def _try_load_dotenv(dotenv_path: Path | str | None = None) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    if dotenv_path is not None:
        load_dotenv(dotenv_path=Path(dotenv_path), override=False)
    else:
        load_dotenv(override=False)


def resolve_default_config_path() -> Path | None:
    """Resolve ``{OMNIX_PATH}/api_config.json`` dynamically at runtime."""
    base = consts.OMNIX_PATH
    if base is None:
        env_path = os.getenv("OMNIX_PATH") or os.getenv("PYLAB_DB_LOCAL")
        if env_path:
            base = Path(env_path)
    if base is None:
        return None
    return Path(base) / "api_config.json"


class ProviderEndpoint(BaseModel):
    """Credentials and endpoint configuration for a single model provider."""

    model_config = ConfigDict(extra="allow")

    api_key: str | None = Field(default=None, repr=False)
    base_url: str | None = None
    project: str | None = None
    location: str | None = None
    credentials_path: str | None = None
    extra_kwargs: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_configured(self) -> bool:
        """Return True if at least one connection/credential field is present."""
        return bool(
            self.api_key
            or self.base_url
            or self.project
            or self.credentials_path
        )

    def merged_with(self, override: ProviderEndpoint | None) -> ProviderEndpoint:
        """Return a new endpoint where non-empty fields in ``override`` take precedence."""
        if override is None:
            return self.model_copy(deep=True)
        return ProviderEndpoint(
            api_key=override.api_key or self.api_key,
            base_url=override.base_url or self.base_url,
            project=override.project or self.project,
            location=override.location or self.location,
            credentials_path=override.credentials_path or self.credentials_path,
            extra_kwargs={**self.extra_kwargs, **override.extra_kwargs},
        )


def _endpoint_from_json_entry(raw: dict[str, Any]) -> ProviderEndpoint:
    """Convert a legacy or modern JSON provider dict into ``ProviderEndpoint``."""
    kwargs = raw.get("provider_kwargs")
    extra_kwargs = dict(kwargs) if isinstance(kwargs, dict) else {}
    project = raw.get("project") or extra_kwargs.pop("project", None)
    location = raw.get("location") or extra_kwargs.pop("location", None)
    credentials_path = (
        raw.get("credentials_path")
        or raw.get("credentials")
        or extra_kwargs.pop("credentials_path", None)
    )
    api_key = raw.get("api_key")
    base_url = raw.get("base_url")
    return ProviderEndpoint(
        api_key=str(api_key).strip() if api_key else None,
        base_url=str(base_url).strip() if base_url else None,
        project=str(project).strip() if project else None,
        location=str(location).strip() if location else None,
        credentials_path=str(credentials_path).strip() if credentials_path else None,
        extra_kwargs=extra_kwargs,
    )


class AISettings(BaseModel):
    """Runtime settings for PyOmnix AI providers and logical model profiles.

    All providers are optional. Unknown keys are allowed so legacy configs never break.
    """

    model_config = ConfigDict(extra="allow")

    default_model: str | None = None
    profiles: dict[str, str] = Field(default_factory=dict)
    openai: ProviderEndpoint = Field(default_factory=ProviderEndpoint)
    anthropic: ProviderEndpoint = Field(default_factory=ProviderEndpoint)
    deepseek: ProviderEndpoint = Field(default_factory=ProviderEndpoint)
    gemini: ProviderEndpoint = Field(default_factory=ProviderEndpoint)
    google_cloud: ProviderEndpoint = Field(default_factory=ProviderEndpoint)
    openai_compatible: ProviderEndpoint = Field(default_factory=ProviderEndpoint)
    custom_providers: dict[str, ProviderEndpoint] = Field(default_factory=dict)

    @classmethod
    def load(
        cls,
        *,
        config_path: Path | str | None = None,
        dotenv_path: Path | str | None = None,
        use_dotenv: bool = True,
        use_json_config: bool = True,
    ) -> AISettings:
        """Load settings from optional JSON file and environment variables.

        Environment variables always override JSON file values.
        """
        if use_dotenv:
            _try_load_dotenv(dotenv_path)

        file_endpoints: dict[str, ProviderEndpoint] = {}
        custom_providers: dict[str, ProviderEndpoint] = {}
        profiles: dict[str, str] = {}
        default_model: str | None = None

        resolved_path = Path(config_path) if config_path is not None else (
            resolve_default_config_path() if use_json_config else None
        )
        if resolved_path is not None and resolved_path.is_file():
            try:
                raw_data = json.loads(resolved_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to read AI config at %s: %s", resolved_path, exc)
                raw_data = {}
            if isinstance(raw_data, dict):
                if isinstance(raw_data.get("default_model"), str):
                    default_model = raw_data["default_model"].strip() or None
                raw_profiles = raw_data.get("profiles")
                if isinstance(raw_profiles, dict):
                    for p_key, p_val in raw_profiles.items():
                        if isinstance(p_val, str) and p_val.strip():
                            profiles[str(p_key).strip().lower()] = p_val.strip()

                for raw_key, raw_val in raw_data.items():
                    key_lower = str(raw_key).strip().lower()
                    if key_lower in _NON_LLM_CONFIG_KEYS or not isinstance(raw_val, dict):
                        continue
                    canonical = canonicalize_provider_name(key_lower)
                    if canonical != "google_cloud" and not any(
                        k in raw_val for k in ("api_key", "base_url", "project")
                    ):
                        continue
                    endpoint = _endpoint_from_json_entry(raw_val)
                    if canonical in BUILTIN_PROVIDERS:
                        prev = file_endpoints.get(canonical)
                        file_endpoints[canonical] = (
                            prev.merged_with(endpoint) if prev else endpoint
                        )
                    else:
                        custom_providers[canonical] = endpoint

        # Built-in role env vars (PYOMNIX_AI_MODEL, PYOMNIX_AI_MODEL_FAST, ...)
        for role, env_names in _BUILTIN_PROFILE_ENV_VARS.items():
            val = _first_env(env_names)
            if val:
                profiles[role] = val

        # Arbitrary custom profile env vars: PYOMNIX_AI_PROFILE_<ROLE>=provider:model
        for env_key, env_val in os.environ.items():
            if env_key.startswith(_PROFILE_ENV_PREFIX) and env_val.strip():
                role = env_key[len(_PROFILE_ENV_PREFIX) :].strip().lower()
                if role:
                    profiles[role] = env_val.strip()

        if "default" in profiles:
            default_model = profiles["default"]
        elif default_model:
            profiles["default"] = default_model

        merged: dict[str, ProviderEndpoint] = {}
        for provider_name, env_map in _ENV_SPECS.items():
            env_endpoint = ProviderEndpoint(
                api_key=_first_env(env_map.get("api_key", ())),
                base_url=_first_env(env_map.get("base_url", ())),
                project=_first_env(env_map.get("project", ())),
                location=_first_env(env_map.get("location", ())),
                credentials_path=_first_env(env_map.get("credentials_path", ())),
            )
            base_endpoint = file_endpoints.get(provider_name, ProviderEndpoint())
            merged[provider_name] = base_endpoint.merged_with(env_endpoint)

        return cls(
            default_model=default_model,
            profiles=profiles,
            openai=merged["openai"],
            anthropic=merged["anthropic"],
            deepseek=merged["deepseek"],
            gemini=merged["gemini"],
            google_cloud=merged["google_cloud"],
            openai_compatible=merged["openai_compatible"],
            custom_providers=custom_providers,
        )

    def resolve_model_spec(self, spec_or_profile: str) -> str:
        """Resolve a logical profile alias (e.g. ``'vision'``) or pass through ``'provider:model'``.

        Raises ``ValueError`` if ``spec_or_profile`` has no colon and is not a configured profile.
        """
        raw = spec_or_profile.strip()
        if ":" in raw:
            return raw
        key = raw.lower()
        if key in self.profiles:
            return self.profiles[key]
        if key == "default" and self.default_model:
            return self.default_model
        available = sorted(self.profiles)
        hint = f" Configured profiles: {available}." if available else ""
        raise ValueError(
            f"Invalid model spec or unknown profile {spec_or_profile!r}. "
            f"Expected 'provider:model_name' or a configured profile name.{hint}"
        )

    def get_endpoint(self, provider: str) -> tuple[str, ProviderEndpoint, bool]:
        """Resolve ``provider`` into ``(canonical_name, endpoint, is_custom_compatible)``."""
        canonical = canonicalize_provider_name(provider)
        if canonical in BUILTIN_PROVIDERS:
            endpoint: ProviderEndpoint = getattr(self, canonical)
            return canonical, endpoint, canonical == "openai_compatible"
        if canonical in self.custom_providers:
            return canonical, self.custom_providers[canonical], True
        return canonical, ProviderEndpoint(), True

    def configured_providers(self) -> list[str]:
        """Return names of all configured providers (without exposing secrets)."""
        names = [
            name
            for name in sorted(BUILTIN_PROVIDERS)
            if getattr(self, name).is_configured
        ]
        names.extend(
            name
            for name, endpoint in sorted(self.custom_providers.items())
            if endpoint.is_configured
        )
        return names
