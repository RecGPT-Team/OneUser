from __future__ import annotations

from typing import Sequence

from oneuser.types import Observation, Transition


class TaskGoalReward:
    """Reward the first completion of an ordered action sequence on the target item."""

    def __init__(
        self,
        target_item_id: str = "flask",
        sequence: Sequence[str] = ("click", "save", "add_to_cart", "back"),
    ) -> None:
        self.target_item_id = target_item_id
        self.sequence = tuple(sequence)
        self.progress = 0

    def reset(self, session=None) -> None:
        del session
        self.progress = 0

    def __call__(self, before: Observation, step: Transition) -> float:
        del before
        if self.progress == len(self.sequence):
            return 0.0
        for event in step.events:
            if (
                event.get("item_id") == self.target_item_id
                and event.get("type") == self.sequence[self.progress]
            ):
                self.progress += 1
                if self.progress == len(self.sequence):
                    return 1.0
            elif event.get("type") in ("click", "back"):
                self.progress = int(
                    event.get("type") == "click"
                    and event.get("item_id") == self.target_item_id
                )
        return 0.0
