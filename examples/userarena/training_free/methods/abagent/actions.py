from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from recagent import ipv_geometry
from recagent.actions import (
    ACTIONS,
    FEED_SCROLL_ACTIONS,
    IPV_SCROLL_ACTIONS,
    ActionPrediction,
    feed_scroll_pixels,
    ipv_scroll_pixels,
)


ACTION_FATIGUE = {
    "scroll_down": 1.0,
    "scroll_up": 1.0,
    "click": 3.0,
    "ipv_scroll_down": 1.0,
    "ipv_scroll_up": 1.0,
    "ipv_swipe_pic": 2.0,
    "ipv_click_pic": 2.0,
    "ipv_zoom_pic": 2.0,
    "ipv_click_param": 2.0,
    "ipv_enter_comment": 2.0,
    "ipv_click_comment": 2.0,
    "ipv_cart": 3.0,
    "ipv_buy": 3.0,
    "back_home": 1.0,
    "end": 0.0,
}

ACTION_DESCRIPTIONS = {
    "scroll_down": "Scroll the Feed down by a pixel distance.",
    "scroll_up": "Scroll the Feed up by a pixel distance.",
    "click": "Open one currently visible product using its exact biz_id.",
    "ipv_scroll_down": "Scroll the product detail page down by a pixel distance.",
    "ipv_scroll_up": "Scroll the product detail page up by a pixel distance.",
    "ipv_swipe_pic": "Swipe to another product image.",
    "ipv_click_pic": "Open the current product image.",
    "ipv_zoom_pic": "Zoom the current product image.",
    "ipv_click_param": "Open the product parameter panel.",
    "ipv_enter_comment": "Enter the product review list.",
    "ipv_click_comment": "Open one visible review using its exact C<n> alias.",
    "ipv_cart": "Add the current product to cart.",
    "ipv_buy": "Purchase the current product.",
    "back_home": "Return to the Feed.",
    "end": "Stop browsing.",
}


@dataclass(frozen=True)
class ElementTable:
    item_titles: Mapping[str, str]
    review_aliases: frozenset[str]


def build_action_catalog(ActionType):
    return [
        ActionType(
            name=name,
            fatigue=ACTION_FATIGUE[name],
            description=ACTION_DESCRIPTIONS[name],
        )
        for name in ACTIONS
    ]


def action_schema(available_actions) -> str:
    lines = []
    for name in available_actions:
        if name == "click":
            shape = '{"action":{"name":"click","parameters":{"biz_id":"<visible biz_id>"}}}'
        elif name == "ipv_click_comment":
            shape = '{"action":{"name":"ipv_click_comment","parameters":{"target_alias":"C1"}}}'
        elif name in FEED_SCROLL_ACTIONS + IPV_SCROLL_ACTIONS:
            shape = '{{"action":{{"name":"{}","parameters":{{"distance":300}}}}}}'.format(name)
        else:
            shape = '{{"action":{{"name":"{}"}}}}'.format(name)
        lines.append("- {}: {} Example: ```json\n{}\n```".format(name, ACTION_DESCRIPTIONS[name], shape))
    return "\n".join(lines)


def translate_action(action, observation, elements: ElementTable) -> ActionPrediction:
    name = str(getattr(action, "name", "") or "")
    parameters = getattr(action, "parameters", None)
    parameters = parameters if isinstance(parameters, dict) else {}
    if name not in ACTIONS:
        raise ValueError("unknown ABAgent action")

    if name == "click":
        requested = str(parameters.get("biz_id") or "")
        title = elements.item_titles.get(requested)
        return ActionPrediction(
            name,
            target_biz_id=requested or None,
            target_title=title,
            is_format_error=not requested,
        )

    if name == "ipv_click_comment":
        alias = str(parameters.get("target_alias") or parameters.get("alias") or "").upper()
        if alias not in elements.review_aliases:
            alias = alias or "INVALID"
        return ActionPrediction(
            name,
            target_alias=alias,
            is_format_error=alias == "INVALID",
        )

    if name in FEED_SCROLL_ACTIONS:
        raw_distance: Optional[object] = parameters.get("distance")
        return ActionPrediction(
            name,
            distance=feed_scroll_pixels(raw_distance),
            is_format_error=raw_distance is not None and feed_scroll_pixels(raw_distance) is None,
        )

    if name in IPV_SCROLL_ACTIONS:
        raw_distance = parameters.get("distance")
        viewport = observation.scroll_viewport_height or ipv_geometry.VIEWPORT_HEIGHT
        return ActionPrediction(
            name,
            distance=ipv_scroll_pixels(raw_distance, viewport),
            is_format_error=raw_distance is not None and ipv_scroll_pixels(raw_distance, viewport) is None,
        )

    return ActionPrediction(name)
