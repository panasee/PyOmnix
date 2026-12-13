"""Packaged Agent Skill files and sync installer for PyOmnix."""

from __future__ import annotations

from pyomnix.skills.installer import (
    SKILL_FILES,
    get_skill_source_dir,
    install_skill,
    resolve_target_dir,
)

__all__ = [
    "SKILL_FILES",
    "get_skill_source_dir",
    "install_skill",
    "resolve_target_dir",
]
