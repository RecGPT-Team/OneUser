"""V5 action protocol with RecAgent-compatible bracket parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from . import feed_geometry, ipv_geometry


FEED_ACTIONS = (
    "scroll_down", "scroll_up", "click", "end",
)
IPV_ACTIONS = (
    "ipv_scroll_down", "ipv_scroll_up", "ipv_swipe_pic", "ipv_click_pic",
    "ipv_zoom_pic", "ipv_click_param", "ipv_enter_comment", "ipv_click_comment",
    "ipv_cart", "ipv_buy", "back_home", "end",
)
ACTIONS = tuple(dict.fromkeys(FEED_ACTIONS + IPV_ACTIONS))

FEED_SCROLL_ACTIONS = ("scroll_down", "scroll_up")
IPV_SCROLL_ACTIONS = ("ipv_scroll_down", "ipv_scroll_up")

ACTION_GROUPS: Dict[str, str] = {
    "scroll_down": "feed_navigation", "scroll_up": "feed_navigation",
    "click": "feed_click", "end": "termination", "back_home": "transition",
    "ipv_scroll_down": "ipv_browse", "ipv_scroll_up": "ipv_browse",
    "ipv_swipe_pic": "ipv_media", "ipv_click_pic": "ipv_media",
    "ipv_zoom_pic": "ipv_media", "ipv_click_param": "ipv_information",
    "ipv_enter_comment": "ipv_information", "ipv_click_comment": "ipv_information",
    "ipv_cart": "conversion", "ipv_buy": "conversion",
}

ACTION_DEPTH = {
    "click": 0,
    "ipv_scroll_down": 1, "ipv_scroll_up": 1, "ipv_swipe_pic": 1,
    "ipv_click_pic": 1, "ipv_zoom_pic": 1, "ipv_click_param": 1,
    "ipv_enter_comment": 1, "ipv_click_comment": 1,
    "ipv_cart": 2, "ipv_buy": 3,
}

ACTION_TOKENS = {
    "scroll_down": "SCROLL_DOWN", "scroll_up": "SCROLL_UP",
    "click": "CLICK",
    "ipv_scroll_down": "IPV_SCROLL_DOWN", "ipv_scroll_up": "IPV_SCROLL_UP",
    "ipv_swipe_pic": "SWIPE_PIC", "ipv_click_pic": "CLICK_PIC",
    "ipv_zoom_pic": "ZOOM_PIC", "ipv_click_param": "CLICK_PARAM",
    "ipv_enter_comment": "ENTER_COMMENT", "ipv_click_comment": "CLICK_COMMENT",
    "ipv_cart": "ADD_TO_CART", "ipv_buy": "PURCHASE",
    "back_home": "BACK_HOME", "end": "END",
}
TOKEN_ACTIONS = {token: action for action, token in ACTION_TOKENS.items()}

ACTION_ALIASES = {
    "add_to_cart": "ipv_cart", "cart": "ipv_cart",
    "purchase": "ipv_buy", "buy": "ipv_buy",
    "return_to_home": "back_home", "return_home": "back_home",
    "go_back": "back_home", "swipe_pic": "ipv_swipe_pic", "zoom_pic": "ipv_zoom_pic",
    "click_param": "ipv_click_param", "enter_comment": "ipv_enter_comment",
    "click_comment": "ipv_click_comment",
}


@dataclass(frozen=True)
class ActionPrediction:
    action: str
    target_biz_id: Optional[str] = None
    target_title: Optional[str] = None
    distance: Optional[int] = None
    target_alias: Optional[str] = None
    raw_output: Optional[str] = None
    is_format_error: bool = False
    used_fallback: bool = False

    def to_dict(self) -> dict:
        result = {"type": self.action}
        if self.action == "click":
            if self.target_title:
                result["target"] = self.target_title
            if self.target_biz_id:
                result["target_biz_id"] = self.target_biz_id
        if self.target_alias:
            result["target"] = self.target_alias
        if self.distance is not None:
            result["distance"] = self.distance
        return result


def normalize_action(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    text = text.strip("[]{}()<>`'\"")
    text = ACTION_ALIASES.get(text, text)
    return text if text in ACTIONS else None


def valid_actions(screen_type: str) -> Tuple[str, ...]:
    return FEED_ACTIONS if screen_type == "feed" else IPV_ACTIONS


def _title_similarity(left: str, right: str) -> float:
    a = set(left.replace(" ", ""))
    b = set(right.replace(" ", ""))
    return len(a & b) / len(a | b) if a and b else 0.0


def match_click_target(
    title: Optional[str], biz_id: Optional[str], visible_items: Sequence[object]
) -> Tuple[Optional[str], Optional[str]]:
    if biz_id:
        for item in visible_items:
            if str(getattr(item, "biz_id", "")) == str(biz_id):
                return str(biz_id), str(getattr(item, "item_title", ""))
    cleaned = (title or "").strip().strip("「」《》\"'")
    if not cleaned:
        return None, None
    for item in visible_items:
        candidate = str(getattr(item, "item_title", "")).strip()
        if candidate == cleaned or candidate.replace(" ", "") == cleaned.replace(" ", ""):
            return str(getattr(item, "biz_id", "")), candidate
    best = None
    best_score = 0.0
    for item in visible_items:
        candidate = str(getattr(item, "item_title", "")).strip()
        score = _title_similarity(cleaned, candidate)
        if score > best_score:
            best_score, best = score, item
    if best is not None and best_score >= 0.4:
        return str(getattr(best, "biz_id", "")), str(getattr(best, "item_title", ""))
    return None, cleaned


def _bracket_argument(line: str, token: str) -> Optional[str]:
    """Text following ``[TOKEN]::`` on the same line, if any."""
    match = re.search(
        r"\[" + re.escape(token) + r"\]\s*::\s*(.+)", line, re.IGNORECASE
    )
    return match.group(1).strip() if match else None


def _review_alias(argument: Optional[str]) -> Optional[str]:
    """Normalize C1, c1 or 1 to C1. An omitted alias can select a sole review."""
    if not argument:
        return None
    match = re.search(r"c?\s*(\d+)", argument.strip(), re.IGNORECASE)
    return "C{}".format(int(match.group(1))) if match else None


def ipv_scroll_pixels(
    argument: Optional[object], max_distance: int = ipv_geometry.VIEWPORT_HEIGHT
) -> Optional[int]:
    """Parse a pixel-valued IPV scroll request, clamped to one viewport."""
    if argument is None:
        return None
    match = re.search(r"\d+", str(argument))
    if not match:
        return None
    ceiling = max(ipv_geometry.MIN_SCROLL_DISTANCE, int(max_distance))
    return max(
        ipv_geometry.MIN_SCROLL_DISTANCE,
        min(ceiling, int(match.group(0))),
    )


def ipv_scroll_argument(payload: dict) -> Tuple[Optional[object], bool]:
    """Read an IPV pixel distance and flag an obsolete per-mille key."""
    if not isinstance(payload, dict):
        return None, False
    if "distance" in payload:
        return payload["distance"], "per_mille" in payload
    return None, "per_mille" in payload


def feed_scroll_pixels(argument: Optional[str]) -> Optional[int]:
    """Parse a Feed scroll distance in pixels, clamped to one viewport."""
    if argument is None:
        return None
    match = re.search(r"\d+", str(argument))
    if not match:
        return None
    return max(
        feed_geometry.MIN_SCROLL_DISTANCE,
        min(feed_geometry.MAX_SCROLL_DISTANCE, int(match.group(0))),
    )


def parse_prediction(
    text: str,
    allowed: Sequence[str],
    visible_items: Sequence[object] = (),
    ipv_viewport_height: int = ipv_geometry.VIEWPORT_HEIGHT,
) -> Optional[ActionPrediction]:
    """Parse strict bracket output, then tolerate JSON/bare tokens as format errors."""
    first_line = (text or "").strip().split("\n")[0]
    allowed_set = set(allowed)
    click_match = re.search(r"\[CLICK\]\s*::\s*(.+)", first_line, re.IGNORECASE)
    if click_match and "click" in allowed_set:
        biz_id, title = match_click_target(click_match.group(1), None, visible_items)
        return ActionPrediction(
            "click", biz_id, title, raw_output=text,
            is_format_error=biz_id is None,
        )
    for token, action in TOKEN_ACTIONS.items():
        if "[{}]".format(token) not in first_line.upper() or action not in allowed_set:
            continue
        argument = _bracket_argument(first_line, token)
        if action == "ipv_click_comment":
            alias = _review_alias(argument)
            return ActionPrediction(action, target_alias=alias, raw_output=text)
        if action in IPV_SCROLL_ACTIONS:
            return ActionPrediction(
                action,
                distance=ipv_scroll_pixels(argument, ipv_viewport_height),
                raw_output=text,
            )
        if action in FEED_SCROLL_ACTIONS:
            return ActionPrediction(
                action, distance=feed_scroll_pixels(argument), raw_output=text
            )
        return ActionPrediction(action, raw_output=text)

    candidates = [first_line]
    obj = re.search(r"\{.*\}", text or "", re.DOTALL)
    if obj:
        candidates.append(obj.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            action = normalize_action(value.get("action") or value.get("type"))
            if action not in allowed_set:
                continue
            biz_id, title = (None, None)
            if action == "click":
                biz_id, title = match_click_target(
                    value.get("target") or value.get("title"),
                    value.get("target_biz_id") or value.get("biz_id"),
                    visible_items,
                )
            alias = None
            if action == "ipv_click_comment":
                alias = _review_alias(
                    value.get("target") or value.get("alias") or value.get("comment")
                )
            distance = None
            format_error = True
            if action in IPV_SCROLL_ACTIONS:
                raw, used_legacy_key = ipv_scroll_argument(value)
                distance = ipv_scroll_pixels(raw, ipv_viewport_height)
                format_error = used_legacy_key
            elif action in FEED_SCROLL_ACTIONS:
                distance = feed_scroll_pixels(value.get("distance"))
            return ActionPrediction(
                action, biz_id, title, distance=distance, target_alias=alias,
                raw_output=text, is_format_error=format_error,
            )

    option_match = re.match(r"\((\d+)\)", first_line)
    if option_match:
        position = int(option_match.group(1)) - 1
        if 0 <= position < len(allowed):
            action = allowed[position]
            if action == "click":
                title_match = re.search(r"[「《](.+?)[」》]", first_line)
                if title_match:
                    biz_id, title = match_click_target(
                        title_match.group(1), None, visible_items
                    )
                    return ActionPrediction(
                        action, biz_id, title, raw_output=text,
                        is_format_error=biz_id is None,
                    )
                return ActionPrediction(
                    "scroll_down", raw_output=text,
                    is_format_error=True, used_fallback=True,
                )
            return ActionPrediction(action, raw_output=text)

    lowered = first_line.lower()
    for token in sorted(tuple(ACTIONS) + tuple(ACTION_ALIASES), key=len, reverse=True):
        if re.search(r"(?<![a-z0-9_])" + re.escape(token) + r"(?![a-z0-9_])", lowered):
            action = normalize_action(token)
            if action in allowed_set:
                return ActionPrediction(action, raw_output=text, is_format_error=True)

    fallback = "scroll_down" if "click" in allowed_set else "back_home"
    if fallback not in allowed_set:
        fallback = "end"
    return ActionPrediction(
        fallback, raw_output=text, is_format_error=True, used_fallback=True
    )
