"""Compact page-position state captured before an evaluation action."""
from __future__ import annotations

from typing import Any, Dict


def environment_state(observation) -> Dict[str, Any]:
    scroll_y = int(getattr(observation, "scroll_position", 0) or 0)
    viewport_height = int(getattr(observation, "scroll_viewport_height", 0) or 0)
    return {
        "screen_type": str(getattr(observation, "screen_type", "") or ""),
        "scroll_y": scroll_y,
        "viewport_number": round(scroll_y / viewport_height + 1, 4) if viewport_height else 1.0,
    }
