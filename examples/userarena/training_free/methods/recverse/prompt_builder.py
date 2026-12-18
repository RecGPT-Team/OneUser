from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image as PILImage

    from types import SimpleNamespace as FeedItem

from .action import Action, action_to_display_json


SYSTEM_PROMPT = """\
You will role-play a real user of a mobile e-commerce platform conducting a complete shopping and browsing session in the personalized recommendation feed on the home page.

Based on the user profile, interaction history, current session memory, and current page observation, predict the user's most likely next action and provide the first-person mindset behind that action.

You are not completing a predefined shopping task. You are simulating how a real user naturally browses an e-commerce recommendation feed. Behave consistently with realistic mobile shopping habits: you may scroll in either direction, open an interesting product page, enter its detail page, add it to the cart, purchase it, return to the feed, or end the session."""

_ACTION_SPACE_GLOBAL = """\

## Global Action

End the session: {"type": "end"}. Selecting this action ends the current browsing session."""

_ACTION_SPACE_FEED_GUI = """\

## Recommendation Feed

When the current page is the recommendation feed, the following actions are available in addition to the global action:

- Scroll down: {"type": "scroll_down", "distance": non-negative integer}
- Scroll up: {"type": "scroll_up", "distance": non-negative integer}
- Click a currently visible position: {"type": "click", "coordinate": [x, y]}. The coordinate uses normalized screen coordinates in the range 0-1000."""

_ACTION_SPACE_DETAIL = """\

## Product Page

When the current page is a product page, the following actions are available in addition to the global action:

"""


_DECISION_PRINCIPLES = """\
Based on the user profile, interaction history, current session memory, and current page observation, predict the next action that best matches the user's current intent. The behavior should resemble a realistic mobile shopping session: the user may browse casually, compare products, skip irrelevant recommendations, open an interesting product, view details, add it to the cart, purchase it, return to the feed, or end the session.

The action must be valid for the current page state and grounded in currently visible content. When clicking a product, the target or coordinate must identify a visible product on the current page. Scroll distances should reflect realistic mobile interaction. Avoid overly deterministic behavior: do not click, purchase, or update Preference Memory frequently without sufficient evidence.

Update Preference Memory only when the behavior reveals a clear and reusable preference; otherwise, set preference_memory to null. Avoid turning a single weak signal into a stable preference. Strong signals such as purchases, add-to-cart actions, or in-depth product inspection may justify a higher-level Preference Memory update."""

_EM_OUTPUT_REQUIREMENT = """\
If the current step meets an Episodic Memory trigger condition, provide a concise summary of the current session trajectory in the episodic_memory field.

Episodic Memory should describe important events or state changes in the current session, such as clicking a product category, entering a product page, viewing details, adding to the cart, purchasing, scrolling through several screens, or showing increased or decreased interest. It should not infer a long-term preference.

If the current step does not require an Episodic Memory update, set episodic_memory to null."""

_PM_OUTPUT_FORMAT = """\
To append a new Preference Memory, output:

{"operation": "append", "memory": "concise description of the new preference"}

To update an existing Preference Memory, output:

{"operation": "update", "target_memory_id": "pm_xxx", "updated_memory": "updated preference description"}

target_memory_id must match the memory_id of an existing Preference Memory entry.

If no Preference Memory update is needed, output:

null"""

_OUTPUT_FORMAT = """\
Output JSON only. Do not include Markdown, comments, or additional explanation.

The JSON object must contain exactly these four fields:

{"mindset": "A natural and concise first-person thought explaining the next action, written as an immediate user thought rather than a rule description.", "episodic_memory": null or "a concise summary of an important in-session event or browsing-state change", "preference_memory": null or a Preference Memory update object, "action": an action object}"""


def format_user_profile(user_info: dict) -> str:
    def _format_value(key: str, raw) -> str | None:
        if not raw:
            return None
        val = str(raw).strip()
        if key in ("age",):
            val = val.strip("[]").replace(",", "-")
            return f"{val} years old"
        if key in ("gender",):
            return {"F": "Female", "M": "Male"}.get(val, val)
        if key in ("has_vehicle", "has_car"):
            return {"Y": "Has a car", "N": "No car"}.get(val, val)
        if key in ("has_child", "has_baby"):
            return {"Y": "Has children", "N": "No children"}.get(val, val)
        return val

    fields = [
        ("age", ""), ("gender", ""), ("city", ""),
        ("has_vehicle", ""), ("has_car", ""),
        ("has_child", ""), ("has_baby", ""),
        ("mobile_brand", ""), ("phone_brand", ""),
    ]

    parts = []
    seen_keys: set[str] = set()
    for key, _ in fields:
        if key in seen_keys or key not in user_info:
            continue
        formatted = _format_value(key, user_info[key])
        if formatted:
            parts.append(formatted)
            seen_keys.add(key)
            aliases = {
                "has_vehicle": "has_car", "has_car": "has_vehicle",
                "has_child": "has_baby", "has_baby": "has_child",
                "mobile_brand": "phone_brand", "phone_brand": "mobile_brand",
            }
            if key in aliases:
                seen_keys.add(aliases[key])

    return ", ".join(parts) if parts else "Unknown"


def _format_history(items: list[dict], max_items: int = 20) -> str:
    lines = []
    for item in items[-max_items:]:
        title = (item.get("item_title") or item.get("title") or "").strip()
        if title:
            lines.append(f"- {title}")
    return "\n".join(lines) if lines else "None"


def _build_current_page_observation(screen_type: str, detail_item: FeedItem | None) -> str:
    if screen_type == "feed":
        return "Current page:\n\nRecommendation feed"
    text = "Current page:\n\nProduct page"
    if detail_item:
        text += f"\n\nCurrently visible content:\n\n- {detail_item.item_title or ''} ¥{detail_item.item_price}"
    return text


def _build_current_actions_text(screen_type: str, available_actions: list[Action]) -> str:
    page_name = "Recommendation feed" if screen_type == "feed" else "Product page"

    seen: set[str] = set()
    unique: list[dict] = []
    for a in available_actions:
        d = action_to_display_json(a)
        key = json.dumps(d, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        unique.append(d)

    return (
        f"\n\n## Currently Available Actions\nThe current page is the {page_name}. Available actions:\n\n"
        + json.dumps(unique, ensure_ascii=False)
    )


def build_user_message(
    *,
    turn_idx: int,
    user_info: dict,
    user_click_list: list[dict],
    user_buy_list: list[dict],
    memory_content: list[dict],
    screen_type: str,
    detail_item: FeedItem | None,
    available_actions: list[Action],
    obs_screenshot: PILImage.Image,
    detail_actions: str,
) -> list[dict]:
    content: list[dict] = []
    profile = format_user_profile(user_info) if user_info else ""
    click_hist = _format_history(user_click_list)
    buy_hist = _format_history(user_buy_list)

    user_info_text = (
        f"# User Information\n\n"
        f"## User Profile\n\n{profile}\n\n"
        f"## Interaction History\n\n"
        f"### Previously Clicked Products\n\n{click_hist}\n\n"
        f"### Previously Purchased Products\n\n{buy_hist}\n\n"
        f"Current step: {turn_idx}\n\n"
    )
    content.append({"type": "text", "text": user_info_text})

    for item in memory_content:
        if item["type"] == "text":
            content.append({"type": "text", "text": "\n" + item["text"]})
        elif item["type"] == "image":
            content.append(_pil_to_content(item["image"]))

    if available_actions or detail_item:
        page_obs = _build_current_page_observation(screen_type, detail_item)
        content.append({"type": "text", "text": f"\n\n# Current Page Observation\n\n{page_obs}"})
    content.append({"type": "text", "text": "Current screen screenshot:"})
    content.append(_pil_to_content(obs_screenshot))

    current_actions_text = _build_current_actions_text(screen_type, available_actions)
    tail = (
        f"\n\n# Action Space\n\n"
        f"Choose exactly one action allowed on the current page. `end` is a global action available on every page and ends the current e-commerce browsing session.\n"
        f"{_ACTION_SPACE_GLOBAL}\n{_ACTION_SPACE_FEED_GUI}\n{_ACTION_SPACE_DETAIL}{detail_actions}"
        f"{current_actions_text}\n\n"
        f"# Decision Principles\n\n{_DECISION_PRINCIPLES}\n\n"
        f"# Episodic Memory Output Requirements\n\n{_EM_OUTPUT_REQUIREMENT}\n\n"
        f"# Preference Memory Output Format\n\n{_PM_OUTPUT_FORMAT}\n\n"
        f"# Output Format\n\n{_OUTPUT_FORMAT}"
    )
    content.append({"type": "text", "text": tail})
    return content


def _pil_to_content(img: PILImage.Image) -> dict:
    import base64
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
