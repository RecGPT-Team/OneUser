from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image as PILImage

from ..action import Action


@dataclass
class WorkingMemoryEntry:
    """One browsing step, retained until evicted from Working Memory."""
    step: int
    action: Action
    mindset: str
    screenshot: PILImage.Image | None = None
    item_title: str | None = None
    item_price: float | None = None


def _format_action_desc(entry: WorkingMemoryEntry) -> str:
    """Format an action description for a Working Memory entry."""
    a = entry.action
    title = entry.item_title or ""
    price = entry.item_price
    if title:
        item_str = f'"{title}", price={price if price is not None else 0}'
    else:
        item_str = ""

    if a.type == "scroll_down":
        return "scrolled down"
    if a.type == "scroll_up":
        return "scrolled up"
    if a.is_click:
        return f"clicked {item_str}" if item_str else "clicked a product"
    if a.type == "purchase":
        return f"purchased {item_str}" if item_str else "purchased a product"
    if a.type == "add_to_cart":
        return f"added {item_str} to the cart" if item_str else "added a product to the cart"
    if a.type == "return_to_home":
        return "returned to the recommendation feed"
    if a.type == "end":
        return "ended the browsing session"
    return a.type


def _format_entry_line(entry: WorkingMemoryEntry) -> str:
    """Format: Step {step}: {action description}. Mindset: {mindset}"""
    desc = _format_action_desc(entry)
    mindset = entry.mindset or ""
    return f"- Step {entry.step}: {desc}. Mindset: {mindset}"


class WorkingMemory:
    """Keep the most recent observations in a sliding window."""

    def __init__(self, capacity: int = 3):
        self.buffer: deque[WorkingMemoryEntry] = deque(maxlen=capacity)

    def push(self, entry: WorkingMemoryEntry) -> None:
        self.buffer.append(entry)

    def to_prompt_interleaved(self) -> list[dict]:
        """Return interleaved content with each entry formatted as:
        - Step N: action description. Mindset: mindset
        Corresponding visual observation:
        <image>
        """
        result: list[dict] = []
        if not self.buffer:
            return result

        for e in self.buffer:
            result.append({"type": "text", "text": _format_entry_line(e)})
            if e.screenshot is not None:
                result.append({"type": "text", "text": "Corresponding visual observation:"})
                result.append({"type": "image", "image": e.screenshot})

        return result

    def clear(self) -> None:
        self.buffer.clear()
