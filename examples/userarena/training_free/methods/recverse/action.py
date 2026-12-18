"""Unified Action dataclass used across the entire pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass


SCROLL_TYPES = ("scroll_down", "scroll_up")
PRODUCT_PAGE_INTENT_TYPES = ("add_to_cart", "purchase")
ALL_ACTION_TYPES = (
    "scroll_down", "scroll_up", "click", "end",
    "click_to_detail", "add_to_cart", "purchase", "return_to_home",
)


@dataclass(frozen=True)
class Action:
    """Immutable structured action.

    - scroll: type + distance
    - click (title): type + target
    - click (coordinate): type + coordinate
    - simple actions (end/product-page actions): type only
    """

    type: str
    target: str | None = None
    coordinate: tuple[int, int] | None = None
    distance: int | None = None

    @property
    def is_scroll(self) -> bool:
        return self.type in SCROLL_TYPES

    @property
    def is_click(self) -> bool:
        return self.type == "click"

    @property
    def is_product_page_intent(self) -> bool:
        return self.type in PRODUCT_PAGE_INTENT_TYPES

    def to_json(self) -> dict:
        """Serialize to JSON format for VLM output / SFT labels."""
        d: dict = {"type": self.type}
        if self.is_click:
            if self.coordinate is not None:
                d["coordinate"] = list(self.coordinate)
            elif self.target is not None:
                d["target"] = self.target
        if self.is_scroll and self.distance is not None:
            d["distance"] = self.distance
        return d

    @classmethod
    def from_json(cls, obj: dict) -> Action:
        """Parse from nested JSON (VLM output format)."""
        action_type = str(obj.get("type", "")).strip()
        target = obj.get("target")
        if target is not None:
            target = str(target).strip()
        coord = obj.get("coordinate")
        coordinate = None
        if isinstance(coord, (list, tuple)) and len(coord) == 2:
            try:
                coordinate = tuple(int(c) for c in coord)
            except (TypeError, ValueError):
                coordinate = None
        elif coord is not None and not isinstance(coord, (list, tuple)):
            logging.getLogger(__name__).warning(
                "Action.from_json: discarded non-iterable coordinate of type %s: %r",
                type(coord).__name__, coord,
            )
        distance = obj.get("distance")
        if distance is not None:
            try:
                distance = int(distance)
            except (ValueError, TypeError):
                distance = None
        return cls(
            type=action_type,
            target=target,
            coordinate=coordinate,
            distance=distance,
        )

    @classmethod
    def from_env_string(cls, s: str, scroll_step: int = 439) -> Action:
        """Parse the compact environment action format.

        Supported formats:
          "scroll_down" -> Action(type="scroll_down", distance=scroll_step)
          "scroll_down:300" -> Action(type="scroll_down", distance=300)
          "click:product_title" -> Action(type="click", target="product_title")
          "click:<312,456>" -> Action(type="click", coordinate=(312,456))
          "end" / "purchase" / ... -> Action(type=...)
        """
        s = s.strip()

        if s.startswith("scroll_down") or s.startswith("scroll_up"):
            if ":" in s:
                parts = s.split(":", 1)
                scroll_type = parts[0]
                try:
                    dist = int(parts[1])
                except ValueError:
                    dist = scroll_step
            else:
                scroll_type = s
                dist = scroll_step
            return cls(type=scroll_type, distance=dist)

        if s.startswith("click:"):
            payload = s[6:]
            if payload.startswith("<") and "," in payload:
                stripped = payload.strip("<>")
                parts = stripped.split(",")
                try:
                    coord = (int(parts[0]), int(parts[1]))
                    return cls(type="click", coordinate=coord)
                except (ValueError, IndexError):
                    pass
            return cls(type="click", target=payload)

        return cls(type=s)

    @classmethod
    def end(cls) -> Action:
        return cls(type="end")


def action_to_display_json(action: Action) -> dict:
    d = action.to_json()
    if action.is_scroll:
        d["distance"] = "non-negative integer"
    if action.is_click:
        d.pop("target", None)
        d["coordinate"] = "[x, y]"
    return d
