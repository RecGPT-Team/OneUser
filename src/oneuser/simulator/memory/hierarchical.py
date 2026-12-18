from __future__ import annotations

from typing import Any, List, Mapping, Optional

from oneuser.environment.actions import HIGH_INTENT_ACTIONS, normalize_action
from oneuser.types import Block, Blocks, Decision, Observation, Transition
from .episodic_memory import EpisodicMemory
from .operators import EpisodicMemoryOperator, _extract_item_context, _extract_screenshot
from .preference_memory import PreferenceMemory
from .working_memory import WorkingMemory, WorkingMemoryEntry


class HierarchicalMemory:
    """Combine working, episodic, and preference memory.

    Record at most one episode before pushing the current step. A full
    buffer in accumulate mode takes priority (``wm_full``) and provides
    a fallback summary. Otherwise, tag model summaries as ``high_intent``
    for view_detail, add_to_cart, or purchase, ``positive_interaction``
    for a click, or ``proactive`` for other actions. Update preferences last.
    """

    def __init__(
        self,
        wm_capacity: int = 3,
        wm_retain_count: int = 0,
        pm_max: int = 10,
        wm_mode: str = "sliding_window",
        wm_text_only: bool = False,
        enable_episodic: bool = True,
        enable_preference: bool = True,
    ) -> None:
        self.wm_retain_count = wm_retain_count
        self.wm_text_only = wm_text_only
        self.enable_episodic = enable_episodic
        self.enable_preference = enable_preference
        self.working = WorkingMemory(capacity=wm_capacity, mode=wm_mode)
        self.episodic = EpisodicMemory()
        self.preference = PreferenceMemory(max_entries=pm_max)
        self.step = 0

    def write_schema(self) -> Mapping[str, Any]:
        schema: dict[str, Any] = {}
        if self.enable_episodic:
            schema["episodic_summary"] = "optional concise summary of this browsing event"
        if self.enable_preference:
            schema["preference"] = {
                "operation": "add | update",
                "content": "stable preference statement",
                "memory_id": "optional pm_xxx for update",
            }
        return schema

    def reset(self) -> None:
        self.working.clear()
        self.episodic.clear()
        self.preference.clear()
        self.step = 0

    def read(self, observation: Observation) -> Blocks:
        del observation
        blocks: List[Block] = []
        if self.enable_preference:
            pm_text = self.preference.to_prompt()
            if pm_text:
                blocks.append(Block("text", f"### Long-Term Preferences\n{pm_text}"))
        if self.enable_episodic:
            em_text = self.episodic.to_prompt()
            if em_text:
                blocks.append(Block("text", f"### Episodic Summaries\n{em_text}"))
        wm_blocks = self.working.to_blocks(include_images=not self.wm_text_only)
        if wm_blocks:
            blocks.append(
                Block(
                    "text",
                    f"### Working Memory ({len(self.working)}/{self.working.capacity})",
                )
            )
            blocks.extend(wm_blocks)
        return tuple(blocks)

    def _extract_episodic_summary(self, payload: Optional[Mapping[str, Any]]) -> str:
        if not payload:
            return ""
        val = (
            payload.get("episodic_summary")
            or payload.get("episodic_memory")
            or payload.get("summary")
            or ""
        )
        return val.strip() if isinstance(val, str) else ""

    def _apply_preference_write(self, payload: Optional[Mapping[str, Any]]) -> None:
        if not self.enable_preference or not payload:
            return
        pref = payload.get("preference") or payload.get("preference_memory")
        if isinstance(pref, str) and pref.strip():
            self.preference.write(pref.strip(), self.step)
        elif isinstance(pref, Mapping):
            content = str(
                pref.get("content")
                or pref.get("updated_memory")
                or pref.get("memory")
                or ""
            ).strip()
            if not content:
                return
            op = str(pref.get("operation") or "add")
            target_id = pref.get("memory_id") or pref.get("target_memory_id")
            if op == "update" and target_id is not None:
                mid = str(target_id)
                if not mid.startswith("pm_") and mid.isdigit():
                    mid = f"pm_{int(mid):03d}"
                if not self.preference.update(mid, content, self.step):
                    self.preference.write(content, self.step)
            else:
                self.preference.write(content, self.step)

    def write(self, before: Observation, decision: Decision, result: Transition) -> None:
        if result.executed is None:
            return
        self.step += 1
        act = normalize_action(result.executed.name)
        payload = decision.memory_write
        em_text = self._extract_episodic_summary(payload)

        if self.enable_episodic:
            if self.working.is_full:
                summary = em_text or self.working.to_prompt()
                if summary:
                    self.episodic.add(step=self.step, summary=summary, trigger="wm_full")
                self.working.evict(keep_recent=self.wm_retain_count)
            elif act in HIGH_INTENT_ACTIONS:
                if em_text:
                    self.episodic.add(step=self.step, summary=em_text, trigger="high_intent")
            elif act == "click":
                if em_text:
                    self.episodic.add(
                        step=self.step, summary=em_text, trigger="positive_interaction"
                    )
            elif em_text:
                self.episodic.add(step=self.step, summary=em_text, trigger="proactive")

        title, price = _extract_item_context(result)
        screenshot = None if self.wm_text_only else _extract_screenshot(before)
        self.working.push(
            WorkingMemoryEntry(
                step=self.step,
                action=act,
                thought=decision.thought,
                screenshot=screenshot,
                item_title=title,
                item_price=price,
            )
        )

        self._apply_preference_write(payload)


def build_memory() -> HierarchicalMemory:
    return HierarchicalMemory()


def build_episodic_operator() -> EpisodicMemoryOperator:
    return EpisodicMemoryOperator()
