"""STA replay labels and UserArena student actions."""

import json
import re
from typing import Optional

from recagent import ipv_geometry
from recagent.actions import (
    FEED_SCROLL_ACTIONS, IPV_SCROLL_ACTIONS, ActionPrediction, feed_scroll_pixels,
    ipv_scroll_argument, ipv_scroll_pixels, match_click_target, normalize_action,
)


TARGET_ACTIONS = frozenset(("click", "ipv_click_comment"))


DISTANCE_ACTIONS = frozenset(FEED_SCROLL_ACTIONS + IPV_SCROLL_ACTIONS)


def action_to_json(
    action: str,
    target: Optional[str] = None,
    distance: Optional[int] = None,
) -> dict:
    """Build the training-label JSON for one ground-truth action."""
    payload = {"type": action}
    if action in TARGET_ACTIONS and target:
        payload["target"] = target
    if action in DISTANCE_ACTIONS and distance is not None:
        payload["distance"] = int(distance)
    return payload


def _extract_json_object(text: str) -> Optional[dict]:
    """Best-effort extraction of the first JSON object in a model output."""
    if not text:
        return None
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1)
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def parse_response(text: str) -> tuple:
    """Parse a model response into ``(rationale, action_json)``.

    Returns ``(None, None)`` when no JSON object can be recovered, which the
    caller records as a parse failure rather than silently substituting an action.
    """
    payload = _extract_json_object(text)
    if payload is None:
        return None, None
    rationale = payload.get("rationale")
    action = payload.get("action")
    if isinstance(action, str):
        action = {"type": action}
    if not isinstance(action, dict):
        return rationale, None
    return rationale, action


def json_to_prediction(
    action_json: Optional[dict],
    visible_items=(),
    ipv_viewport_height: int = ipv_geometry.VIEWPORT_HEIGHT,
) -> Optional[ActionPrediction]:
    """Convert action JSON into an :class:`ActionPrediction` for the environment.

    ``visible_items`` resolves a Feed ``click`` target to a product. An
    ``ipv_click_comment`` alias is read out of the target string itself, so no
    review list is needed here; whether that alias exists on the page is the
    caller's check, since only it holds the state. ``ipv_viewport_height`` is the
    active page's one-screen pixel ceiling. Returns None when the action type is
    unknown, so the caller can count it as an invalid prediction.
    """
    if not action_json:
        return None
    action = normalize_action(action_json.get("type"))
    if action is None:
        return None

    target = action_json.get("target")
    if action == "click":
        biz_id, title = match_click_target(
            target if isinstance(target, str) else None, None, visible_items
        )
        return ActionPrediction(action, biz_id, title)

    if action == "ipv_click_comment":
        alias = None
        if isinstance(target, str):
            match = re.search(r"c?\s*(\d+)", target.strip(), re.IGNORECASE)
            alias = "C{}".format(int(match.group(1))) if match else None
        return ActionPrediction(action, target_alias=alias)

    if action in FEED_SCROLL_ACTIONS:
        return ActionPrediction(
            action, distance=feed_scroll_pixels(action_json.get("distance"))
        )

    if action in IPV_SCROLL_ACTIONS:
        raw, used_legacy_key = ipv_scroll_argument(action_json)
        return ActionPrediction(
            action,
            distance=ipv_scroll_pixels(raw, ipv_viewport_height),
            is_format_error=used_legacy_key,
        )

    return ActionPrediction(action)
