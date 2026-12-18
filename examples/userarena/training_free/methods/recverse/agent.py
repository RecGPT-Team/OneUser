"""
RecVerseAgent — Agent workflow orchestration and three-layer memory management.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .action import Action
from .memory.working_memory import WorkingMemory, WorkingMemoryEntry
from .memory.episodic_memory import EpisodicMemory
from .memory.preference_memory import PreferenceMemory
from .output_parser import parse_vlm_output, ParsedOutput

if TYPE_CHECKING:
    from PIL import Image as PILImage


class RecVerseAgent:
    """Maintain working, episodic and preference memory for GUI evaluation."""

    def __init__(self, wm_capacity: int = 3, pm_max: int = 10):
        self.working_memory = WorkingMemory(capacity=wm_capacity)
        self.episodic_memory = EpisodicMemory()
        self.preference_memory = PreferenceMemory(max_entries=pm_max)

    def reset(self) -> None:
        self.working_memory.clear()
        self.episodic_memory.clear()
        self.preference_memory.clear()

    @staticmethod
    def parse(raw_vlm_output: str) -> ParsedOutput:
        return parse_vlm_output(raw_vlm_output)

    def update_memories(
        self,
        parsed: ParsedOutput,
        action: Action,
        step_count: int,
        obs_screenshot: PILImage.Image | None,
    ) -> None:
        """Update all three memory layers from the current step result."""
        if parsed.episodic_memory_write:
            if action.is_product_page_intent:
                trigger = "high_intent"
            elif action.is_click:
                trigger = "positive_interaction"
            else:
                trigger = "proactive"
            self.episodic_memory.add(step=step_count, summary=parsed.episodic_memory_write, trigger=trigger)

        self.working_memory.push(WorkingMemoryEntry(
            step=step_count,
            action=action,
            mindset=parsed.mindset or "",
            screenshot=obs_screenshot,
        ))

        if parsed.preference_write:
            op = parsed.preference_write
            if op.operation == "update" and op.target_memory_id is not None:
                content = op.updated_memory or ""
                memory_id = str(op.target_memory_id)
                if not memory_id.startswith("pm_"):
                    memory_id = f"pm_{int(memory_id):03d}"
                success = self.preference_memory.update(memory_id, content, step_count)
                if not success:
                    self.preference_memory.write(content=content, step=step_count)
            else:
                content = op.memory or ""
                self.preference_memory.write(content=content, step=step_count)

    def get_memory_interleaved(self) -> list[dict]:
        """Return interleaved WM -> EM -> PM content with section headings and descriptions."""
        parts: list[dict] = []

        wm_items = self.working_memory.to_prompt_interleaved()
        wm_header = (
            "# Current Session Memory\n\n"
            "## Working Memory\n\n"
            "Working Memory is a short-term buffer of the most recent page observations in the current session. "
            "It records recently viewed products, page content, and local browsing context in chronological order:"
        )
        if wm_items:
            parts.append({"type": "text", "text": wm_header})
            parts.extend(wm_items)
        else:
            parts.append({"type": "text", "text": f"{wm_header}\n\nNone"})

        em_text = self.episodic_memory.to_prompt()
        em_section = (
            "\n## Episodic Memory\n\n"
            "Episodic Memory tracks the current session state and behavior trajectory:\n"
            f"{em_text or 'None'}\n\n"
            "Decide adaptively whether to update Episodic Memory. Typical triggers include:\n"
            "- **After a positive interaction**: the user clicks a product, enters a product page, views details, "
            "adds an item to the cart, or makes a purchase. The summary should focus on the interaction event.\n"
            "- **A clear browsing-state change**: for example, interest in a category increases, a previous "
            "interest weakens or shifts, or the user moves from broad browsing to focused comparison.\n\n"
            "Episodic Memory records what happened and how the browsing state changed within the current session; "
            "it does not require evidence of a stable long-term preference. Keep it concise, avoid listing overly "
            "specific product titles, and prefer general descriptions of interests, behavior patterns, and state changes.\n\n"
            "Perform an Episodic Memory operation only when the user's browsing state changes meaningfully; otherwise, output null."
        )
        parts.append({"type": "text", "text": em_section})

        pm_text = self.preference_memory.to_prompt()
        pm_section = (
            "\n## Preference Memory\n\n"
            "Preference Memory stores relatively stable, reusable, high-level user preferences and may be empty.\n\n"
            "Example structure of each memory entry:\n\n"
            "{\n"
            '  "memory_id": "pm_001",\n'
            '  "content": "preference description",\n'
            '  "created_step": [step],\n'
            '  "last_updated_step": [step]\n'
            "}\n\n"
            "Current Preference Memory contents:\n\n"
            f"{pm_text or 'None'}\n\n"
            "created_step is the step at which the Preference Memory was first created, and last_updated_step is the "
            "step at which it was most recently edited. For a newly appended memory, both values should equal the current step."
        )
        parts.append({"type": "text", "text": pm_section})

        return parts
