"""Prompt file loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class PromptSet:
    """Container holding prompts and their optional category grouping."""

    prompts: list[str]
    categories: dict[str, list[str]]


def load_prompt_file(path: str | Path) -> PromptSet:
    """Load prompts from a text file with optional `# category` sections."""

    prompts: list[str] = []
    categories: dict[str, list[str]] = {}
    current_category = "default"

    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            current_category = line.lstrip("#").strip() or "default"
            categories.setdefault(current_category, [])
            continue
        if line.startswith("//"):
            continue

        prompts.append(line)
        categories.setdefault(current_category, []).append(line)

    return PromptSet(prompts=prompts, categories=categories)
