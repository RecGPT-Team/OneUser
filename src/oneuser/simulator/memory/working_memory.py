"""Working memory buffer supporting text and pre-action visual observations."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List

from oneuser.environment.actions import ACTION_LABELS, normalize_action
from oneuser.types import Block, Blocks


@dataclass(frozen=True)
class WorkingMemoryEntry:
    step: int
    action: str
    thought: str = ""
    screenshot: str | None = None
    item_title: str | None = None
    item_price: object = None


def _describe_entry(entry: WorkingMemoryEntry) -> str:
    act = normalize_action(entry.action)
    item_str = ""
    if entry.item_title:
        price_part = (
            f", price={entry.item_price}" if entry.item_price not in (None, "") else ""
        )
        item_str = f'"{entry.item_title}"{price_part}'

    if act == "scroll_down":
        desc = "scrolled down"
    elif act == "scroll_up":
        desc = "scrolled up"
    elif act == "click":
        desc = f"clicked {item_str}" if item_str else "clicked a product"
    elif act == "view_detail":
        desc = (
            f"viewed full detail for {item_str}"
            if item_str
            else "viewed product detail"
        )
    elif act == "add_to_cart":
        desc = f"added {item_str} to the cart" if item_str else "added item to cart"
    elif act == "purchase":
        desc = f"purchased {item_str}" if item_str else "purchased item"
    elif act == "save":
        desc = f"saved {item_str}" if item_str else "saved item"
    elif act == "like":
        desc = f"liked {item_str}" if item_str else "liked item"
    elif act == "back":
        desc = "returned to the recommendation feed"
    elif act == "end":
        desc = "ended the browsing session"
    else:
        desc = ACTION_LABELS.get(act, act).lower()

    thought_part = f" Thought: {entry.thought}" if entry.thought else ""
    return f"- Step {entry.step}: {desc}.{thought_part}"


class WorkingMemory:
    """Bounded recent step buffer with sliding-window or accumulation eviction."""

    def __init__(self, capacity: int = 5, mode: str = "accumulate") -> None:
        if mode not in ("sliding_window", "accumulate"):
            raise ValueError(f"Unsupported WorkingMemory mode: {mode}")
        self.capacity = capacity
        self.mode = mode
        self.buffer: deque[WorkingMemoryEntry] = deque()

    def push(self, entry: WorkingMemoryEntry) -> None:
        self.buffer.append(entry)
        if self.mode == "sliding_window":
            while len(self.buffer) > self.capacity:
                self.buffer.popleft()

    @property
    def is_full(self) -> bool:
        if self.mode == "sliding_window":
            return False
        return len(self.buffer) >= self.capacity

    @property
    def status(self) -> dict[str, object]:
        return {
            "is_full": self.is_full,
            "capacity": self.capacity,
            "current_size": len(self.buffer),
        }

    def evict(self, keep_recent: int = 2) -> None:
        if keep_recent <= 0:
            self.buffer.clear()
            return
        if len(self.buffer) > keep_recent:
            self.buffer = deque(list(self.buffer)[-keep_recent:])

    def to_prompt(self) -> str:
        if not self.buffer:
            return ""
        return "\n".join(_describe_entry(e) for e in self.buffer)

    def to_blocks(self, *, include_images: bool = True) -> Blocks:
        if not self.buffer:
            return ()
        blocks: List[Block] = []
        for entry in self.buffer:
            blocks.append(Block("text", _describe_entry(entry)))
            if include_images and entry.screenshot:
                blocks.append(Block("image", entry.screenshot))
        return tuple(blocks)

    def clear(self) -> None:
        self.buffer.clear()

    def __len__(self) -> int:
        return len(self.buffer)
