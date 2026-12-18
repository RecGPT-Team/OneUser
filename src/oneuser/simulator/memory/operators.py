"""Memory operators for individual stores."""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Optional

from oneuser.types import Block, Blocks, Decision, Observation, Transition
from .episodic_memory import EpisodicMemory
from .preference_memory import PreferenceMemory
from .working_memory import WorkingMemory, WorkingMemoryEntry


def _extract_item_context(result: Transition) -> tuple[Optional[str], Any]:
    for event in result.events:
        title = event.get("item_title")
        price = event.get("item_price")
        if title or price is not None:
            return (str(title) if title else None, price)
    return (None, None)


def _extract_screenshot(before: Observation) -> Optional[str]:
    for block in before.content:
        if block.kind == "image":
            return block.value
    return None


class NoMemory:
    """Return no context and discard writes."""

    def reset(self) -> None:
        pass

    def read(self, observation: Observation) -> Blocks:
        del observation
        return ()

    def write(self, before: Observation, decision: Decision, result: Transition) -> None:
        del before, decision, result


class RecentMemory:
    """Keep a sliding window of executed actions and optional thoughts."""

    def __init__(self, capacity: int = 4) -> None:
        if capacity < 1:
            raise ValueError("RecentMemory capacity must be >= 1")
        self.capacity = capacity
        self.entries: deque[Block] = deque(maxlen=capacity)

    def reset(self) -> None:
        self.entries.clear()

    def read(self, observation: Observation) -> Blocks:
        del observation
        return tuple(self.entries)

    def write(self, before: Observation, decision: Decision, result: Transition) -> None:
        if result.executed is not None:
            thought_suffix = f" ({decision.thought})" if decision.thought else ""
            self.entries.append(
                Block("text", f"{before.page}: {result.executed.name}{thought_suffix}")
            )


class WorkingMemoryOperator:
    """Store executed steps with optional pre-action screenshots."""

    def __init__(
        self,
        capacity: int = 3,
        mode: str = "sliding_window",
        include_images: bool = True,
    ) -> None:
        self.store = WorkingMemory(capacity=capacity, mode=mode)
        self.include_images = include_images
        self.step = 0

    def reset(self) -> None:
        self.store.clear()
        self.step = 0

    def read(self, observation: Observation) -> Blocks:
        del observation
        return self.store.to_blocks(include_images=self.include_images)

    def write(self, before: Observation, decision: Decision, result: Transition) -> None:
        if result.executed is None:
            return
        self.step += 1
        title, price = _extract_item_context(result)
        self.store.push(
            WorkingMemoryEntry(
                step=self.step,
                action=result.executed.name,
                thought=decision.thought,
                screenshot=_extract_screenshot(before) if self.include_images else None,
                item_title=title,
                item_price=price,
            )
        )


class EpisodicMemoryOperator:
    """Store event summaries supplied by the simulator."""

    def __init__(self) -> None:
        self.store = EpisodicMemory()
        self.step = 0

    def write_schema(self) -> Mapping[str, Any]:
        return {
            "summary": "concise summary of a notable browsing event (optional)",
            "trigger": "reason for recording this episodic summary (optional)",
        }

    def reset(self) -> None:
        self.store.clear()
        self.step = 0

    def read(self, observation: Observation) -> Blocks:
        del observation
        text = self.store.to_prompt()
        return (Block("text", text),) if text else ()

    def write(self, before: Observation, decision: Decision, result: Transition) -> None:
        del before
        self.step += 1
        payload = decision.memory_write
        if result.executed is None or not payload:
            return
        summary = payload.get("summary") or payload.get("episodic_summary")
        trigger = payload.get("trigger") or "proactive"
        if isinstance(summary, str) and summary.strip() and isinstance(trigger, str):
            self.store.add(self.step, summary.strip(), trigger.strip())


class PreferenceMemoryOperator:
    """Add preferences or update them by ID."""

    def __init__(self, max_entries: int = 10) -> None:
        self.store = PreferenceMemory(max_entries=max_entries)
        self.step = 0

    def write_schema(self) -> Mapping[str, Any]:
        return {
            "preference": {
                "operation": "add | update",
                "content": "inferred user preference",
                "memory_id": "pm_xxx (for update)",
            }
        }

    def reset(self) -> None:
        self.store.clear()
        self.step = 0

    def read(self, observation: Observation) -> Blocks:
        del observation
        text = self.store.to_prompt()
        return (Block("text", text),) if text else ()

    def write(self, before: Observation, decision: Decision, result: Transition) -> None:
        del before
        self.step += 1
        payload = decision.memory_write
        if result.executed is None or not payload:
            return
        pref = payload.get("preference")
        if isinstance(pref, str) and pref.strip():
            self.store.write(pref.strip(), self.step)
        elif isinstance(pref, Mapping):
            content = str(pref.get("content") or pref.get("updated_memory") or pref.get("memory") or "").strip()
            if not content:
                return
            op = str(pref.get("operation") or "add")
            target_id = pref.get("memory_id") or pref.get("target_memory_id")
            if op == "update" and target_id is not None:
                mid = str(target_id)
                if not mid.startswith("pm_") and mid.isdigit():
                    mid = f"pm_{int(mid):03d}"
                if not self.store.update(mid, content, self.step):
                    self.store.write(content, self.step)
            else:
                self.store.write(content, self.step)
