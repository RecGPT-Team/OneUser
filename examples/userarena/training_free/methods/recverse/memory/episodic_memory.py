from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EpisodicMemoryEntry:
    """A model-generated summary of an in-session event."""
    step: int
    summary: str
    trigger: str


class EpisodicMemory:
    """Model-generated episodic summaries with no fixed per-session capacity."""

    def __init__(self):
        self._entries: list[EpisodicMemoryEntry] = []

    def add(self, step: int, summary: str, trigger: str) -> None:
        self._entries.append(EpisodicMemoryEntry(
            step=step,
            summary=summary,
            trigger=trigger,
        ))

    @property
    def entries(self) -> list[EpisodicMemoryEntry]:
        return list(self._entries)

    def to_prompt(self) -> str:
        if not self._entries:
            return ""
        lines = []
        for i, e in enumerate(self._entries, 1):
            lines.append(f"{i}. {e.summary}")
        return "\n".join(lines)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
