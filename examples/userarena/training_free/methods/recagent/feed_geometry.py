"""Feed coordinates for the 402x874 frame.

``bbox`` uses document coordinates and ``screen_bbox`` uses image coordinates.
At scroll offset zero the document starts below the fixed header, so
``screen_y = doc_y - scroll_y + CHROME_TOP``.
"""

from __future__ import annotations

from typing import Optional, Sequence


SCREEN_WIDTH = 402
SCREEN_HEIGHT = 874

CHROME_TOP = 126.734
CHROME_BOTTOM = 53.766

VIEWPORT_HEIGHT = SCREEN_HEIGHT - CHROME_TOP - CHROME_BOTTOM

SCROLL_STEP = 331

MIN_SCROLL_DISTANCE = 1
MAX_SCROLL_DISTANCE = int(round(VIEWPORT_HEIGHT))

EXPOSURE_VISIBLE = 0.5

DEFAULT_CARD_HEIGHT = 328.0


def visible_height(
    bbox: Optional[dict], scroll_y: float, viewport_height: float = VIEWPORT_HEIGHT
) -> float:
    """Height of the intersection between a card and the content viewport."""
    if not bbox:
        return 0.0
    top = float(bbox.get("y", 0.0))
    height = float(bbox.get("height", DEFAULT_CARD_HEIGHT))
    view_top = float(scroll_y)
    view_bottom = view_top + float(viewport_height)
    return max(0.0, min(top + height, view_bottom) - max(top, view_top))


def exposure_ratio(
    bbox: Optional[dict], scroll_y: float, viewport_height: float = VIEWPORT_HEIGHT
) -> float:
    """Fraction of the card inside the content viewport, the log's ``expo_ratio``."""
    if not bbox:
        return 0.0
    height = float(bbox.get("height", DEFAULT_CARD_HEIGHT)) or 1.0
    return visible_height(bbox, scroll_y, viewport_height) / height


def is_visible(
    bbox: Optional[dict], scroll_y: float, viewport_height: float = VIEWPORT_HEIGHT
) -> bool:
    """Whether the card is exposed enough to be described to the agent."""
    return exposure_ratio(bbox, scroll_y, viewport_height) >= EXPOSURE_VISIBLE


def is_clickable(
    bbox: Optional[dict], scroll_y: float, viewport_height: float = VIEWPORT_HEIGHT
) -> bool:
    """Any visible part of a card is clickable, even below the exposure threshold."""
    return visible_height(bbox, scroll_y, viewport_height) > 0.0


def scroll_y_from_visible_items(raw_items: Sequence[dict]) -> Optional[float]:
    """Recover the shared offset from the first item with both bounding boxes.

    None indicates missing geometry. Zero indicates the top of the document.
    """
    for raw in raw_items or ():
        bbox = raw.get("bbox")
        screen = raw.get("screen_bbox")
        if not bbox or not screen:
            continue
        if bbox.get("y") is None or screen.get("y") is None:
            continue
        offset = float(bbox["y"]) - float(screen["y"]) + CHROME_TOP
        return max(0.0, round(offset, 3))
    return None
