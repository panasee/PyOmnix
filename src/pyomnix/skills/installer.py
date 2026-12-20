"""Sync packaged PyOmnix Agent Skill markdown files to common agent harness directories.

Usage::

    pyomnix-skill install --target antigravity     # ./.agents/skills/pyomnix
    pyomnix-skill install --target claude          # ./.claude/skills/pyomnix
    pyomnix-skill install --target codex           # ./.codex/skills/pyomnix
    pyomnix-skill install --target gemini          # ./.gemini/skills/pyomnix
    pyomnix-skill install --path /custom/dir/pyomnix
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path

SKILL_FILES = ("SKILL.md", "reference.md", "examples.md", "ai-api.md")

_TARGET_RELATIVE_DIRS: dict[str, Path] = {
    "antigravity": Path(".agents") / "skills" / "pyomnix",
    "claude": Path(".claude") / "skills" / "pyomnix",
    "codex": Path(".codex") / "skills" / "pyomnix",
    "gemini": Path(".gemini") / "skills" / "pyomnix",
}


def get_skill_source_dir() -> Path:
    """Return the directory containing packaged skill markdown files."""
    return Path(__file__).resolve().parent


def resolve_target_dir(
    target: str,
    *,
    base_dir: Path | str | None = None,
    global_install: bool = False,
) -> Path:
    """Resolve a preset target name (antigravity/claude/codex/gemini) to a path."""
    key = target.strip().lower()
    if key not in _TARGET_RELATIVE_DIRS:
        valid = ", ".join(sorted(_TARGET_RELATIVE_DIRS))
        raise ValueError(f"Unknown skill target {target!r}. Expected one of: {valid}")
    root = Path.home() if global_install else Path(base_dir or Path.cwd()).resolve()
    return root / _TARGET_RELATIVE_DIRS[key]


def install_skill(
    destination: Path | str,
    *,
    overwrite: bool = True,
) -> list[Path]:
    """Copy packaged PyOmnix skill files into ``destination``."""
    src_dir = get_skill_source_dir()
    dst_dir = Path(destination).expanduser().resolve()
    files = [dst_dir / name for name in SKILL_FILES]
    for dst in files:
        src = src_dir / dst.name
        if not src.is_file():
            raise FileNotFoundError(f"Missing packaged skill file: {src}")
        if dst.exists() and not overwrite:
            raise FileExistsError(f"Skill file already exists and overwrite=False: {dst}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    for dst in files:
        shutil.copy2(src_dir / dst.name, dst)
    return files


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``pyomnix-skill``."""
    parser = argparse.ArgumentParser(
        prog="pyomnix-skill",
        description="Install or show packaged PyOmnix agent skill files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_install = sub.add_parser("install", help="Copy skill files into an agent skill directory.")
    group = p_install.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--target",
        choices=tuple(sorted(_TARGET_RELATIVE_DIRS)),
        help="Preset agent harness directory.",
    )
    group.add_argument("--path", help="Explicit destination directory path.")
    p_install.add_argument(
        "--base-dir",
        default=None,
        help="Workspace base directory for preset targets (defaults to current working directory).",
    )
    p_install.add_argument(
        "--global",
        dest="global_install",
        action="store_true",
        help="Install under user home directory instead of current workspace.",
    )
    p_install.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail instead of overwriting existing skill files.",
    )

    sub.add_parser("path", help="Print the directory of packaged PyOmnix skill files.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "path":
        print(get_skill_source_dir())
        return 0

    dest = (
        Path(args.path)
        if args.path is not None
        else resolve_target_dir(
            args.target,
            base_dir=args.base_dir,
            global_install=args.global_install,
        )
    )
    copied = install_skill(dest, overwrite=not args.no_overwrite)
    print(f"Installed {len(copied)} PyOmnix skill file(s) to {dest}")
    for path in copied:
        print(f"  - {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
