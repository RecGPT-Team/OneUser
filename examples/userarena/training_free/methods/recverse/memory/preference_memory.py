"""Preference Memory: stable long-term user preferences with VLM-triggered writes."""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class PreferenceEntry:
    """A single preference memory entry with stable ID reference."""

    memory_id: str
    content: str
    created_step: int
    last_updated_step: int


class PreferenceMemory:
    """Bounded preference store with FIFO eviction and stable memory_id references."""

    def __init__(self, max_entries: int = 10):
        self.max_entries = max_entries
        self._entries: list[PreferenceEntry] = []
        self._id_counter: int = 0

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"pm_{self._id_counter:03d}"

    def write(self, content: str, step: int) -> PreferenceEntry:
        """Append a new preference entry, evicting the oldest if at capacity."""
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        entry = PreferenceEntry(
            memory_id=self._next_id(),
            content=content,
            created_step=step,
            last_updated_step=step,
        )
        self._entries.append(entry)
        return entry

    def update(self, memory_id: str, new_content: str, step: int) -> bool:
        """Update an existing entry by memory_id. Returns True if found."""
        for entry in self._entries:
            if entry.memory_id == memory_id:
                entry.content = new_content
                entry.last_updated_step = step
                return True
        return False

    def clear(self) -> None:
        self._entries.clear()
        self._id_counter = 0

    @property
    def entries(self) -> list[PreferenceEntry]:
        return list(self._entries)

    def to_prompt(self) -> str:
        """Serialize entries as JSON for prompt injection."""
        if not self._entries:
            return ""
        items = []
        for e in self._entries:
            items.append({
                "memory_id": e.memory_id,
                "content": e.content,
                "created_step": e.created_step,
                "last_updated_step": e.last_updated_step,
            })
        return json.dumps(items, ensure_ascii=False, indent=2)

    def __len__(self) -> int:
        return len(self._entries)
