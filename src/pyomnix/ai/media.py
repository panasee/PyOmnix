"""Provider-agnostic multimodal helpers built on PydanticAI ``BinaryContent``.

Supports local files (images, PDFs, audio, CSVs), raw bytes, and in-memory
Matplotlib or Plotly figures without temporary files or public cloud uploads.
"""

from __future__ import annotations

import io
import mimetypes
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pyomnix.ai._compat import require_pydantic_ai

if TYPE_CHECKING:
    from pydantic_ai import BinaryContent

DEFAULT_MAX_MEDIA_BYTES = 20_000_000

_FALLBACK_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".json": "application/json",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
}


def guess_media_type(path: Path | str, default: str = "application/octet-stream") -> str:
    """Infer MIME type from a filename or path."""
    path_obj = Path(path)
    guessed, _ = mimetypes.guess_type(str(path_obj))
    if guessed:
        return guessed
    return _FALLBACK_MIME_TYPES.get(path_obj.suffix.lower(), default)


def load_binary_content(
    source: Path | str | bytes,
    *,
    media_type: str | None = None,
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> BinaryContent:
    """Load a local file or raw bytes into PydanticAI ``BinaryContent``."""
    require_pydantic_ai()
    from pydantic_ai import BinaryContent

    if isinstance(source, bytes):
        if len(source) > max_bytes:
            raise ValueError(f"Binary payload exceeds limit ({len(source)} > {max_bytes} bytes).")
        resolved_mime = media_type or "application/octet-stream"
        return BinaryContent(data=source, media_type=resolved_mime)

    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")
    data = path.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"File {path.name!r} exceeds limit ({len(data)} > {max_bytes} bytes).")
    resolved_mime = media_type or guess_media_type(path)
    return BinaryContent(data=data, media_type=resolved_mime)


def figure_to_binary_content(
    fig: Any,
    *,
    fmt: str = "png",
    dpi: int = 150,
) -> BinaryContent:
    """Render an in-memory Matplotlib or Plotly figure to ``BinaryContent``."""
    require_pydantic_ai()
    from pydantic_ai import BinaryContent

    fmt_clean = fmt.strip().lower().lstrip(".")
    media_type = _FALLBACK_MIME_TYPES.get(f".{fmt_clean}", f"image/{fmt_clean}")

    # Matplotlib Figure (or object exposing savefig)
    if hasattr(fig, "savefig") and callable(fig.savefig):
        buffer = io.BytesIO()
        fig.savefig(buffer, format=fmt_clean, dpi=dpi, bbox_inches="tight")
        return BinaryContent(data=buffer.getvalue(), media_type=media_type)

    # Plotly Figure (or object exposing to_image)
    if hasattr(fig, "to_image") and callable(fig.to_image):
        data = fig.to_image(format=fmt_clean)
        return BinaryContent(data=data, media_type=media_type)

    raise TypeError(
        f"Unsupported figure type {type(fig).__name__!r}. "
        "Expected a Matplotlib Figure (savefig) or Plotly Figure (to_image)."
    )


def build_user_prompt(
    text: str,
    *,
    files: Sequence[Path | str | BinaryContent] | None = None,
    images: Sequence[Path | str | bytes | BinaryContent] | None = None,
    figures: Sequence[Any] | None = None,
    figure_dpi: int = 150,
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> str | list[Any]:
    """Compose a text-only or multimodal PydanticAI prompt payload."""
    if not files and not images and not figures:
        return text

    require_pydantic_ai()
    from pydantic_ai import BinaryContent

    parts: list[Any] = [text]
    for item in files or ():
        if isinstance(item, BinaryContent):
            parts.append(item)
        else:
            parts.append(load_binary_content(item, max_bytes=max_bytes))

    for item in images or ():
        if isinstance(item, BinaryContent):
            parts.append(item)
        elif isinstance(item, bytes):
            parts.append(load_binary_content(item, media_type="image/png", max_bytes=max_bytes))
        else:
            parts.append(load_binary_content(item, max_bytes=max_bytes))

    for fig in figures or ():
        parts.append(figure_to_binary_content(fig, dpi=figure_dpi))

    return parts
