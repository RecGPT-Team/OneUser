"""Action names, target resolution, rejection reasons, and item rules."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple

from oneuser.types import Action, ActionSpec, Fields, Product

FEED_ACTIONS: Tuple[str, ...] = (
    "scroll_down",
    "scroll_up",
    "click",
    "end",
)

BENCHMARK_DETAIL_ACTIONS: Tuple[str, ...] = (
    "detail_scroll_down",
    "detail_scroll_up",
    "swipe_image",
    "view_params",
    "open_reviews",
    "click_review",
    "add_to_cart",
    "purchase",
    "back",
    "end",
)

DEFAULT_CATALOG_DETAIL_ACTIONS: Tuple[str, ...] = (
    "like",
    "save",
    "add_to_cart",
    "purchase",
    "open_reviews",
    "comment",
)

EXTENSION_DETAIL_ACTIONS: Tuple[str, ...] = (
    "like",
    "save",
    "comment",
    "view_detail",
)

ALL_DETAIL_ACTIONS: Tuple[str, ...] = tuple(
    dict.fromkeys(BENCHMARK_DETAIL_ACTIONS + EXTENSION_DETAIL_ACTIONS)
)

BENCHMARK_ACTIONS: Tuple[str, ...] = tuple(
    dict.fromkeys(FEED_ACTIONS + BENCHMARK_DETAIL_ACTIONS)
)

ALL_ACTIONS: Tuple[str, ...] = tuple(
    dict.fromkeys(FEED_ACTIONS + ALL_DETAIL_ACTIONS)
)

FEED_SCROLL_ACTIONS: Tuple[str, ...] = ("scroll_down", "scroll_up")
DETAIL_SCROLL_ACTIONS: Tuple[str, ...] = ("detail_scroll_down", "detail_scroll_up")
SCROLL_ACTIONS: frozenset[str] = frozenset(FEED_SCROLL_ACTIONS + DETAIL_SCROLL_ACTIONS)

HIGH_INTENT_ACTIONS: frozenset[str] = frozenset(
    ("view_detail", "add_to_cart", "purchase")
)

INFO_ACQUISITION_ACTIONS: frozenset[str] = frozenset(
    ("view_params", "open_reviews", "click_review", "swipe_image", "view_detail")
)

INFO_CHANNELS: Mapping[str, Tuple[str, ...]] = {
    "reviews": ("open_reviews", "click_review"),
    "spec": ("view_params", "view_detail"),
    "media": ("swipe_image",),
}

BROWSE_ACTIONS: frozenset[str] = frozenset(DETAIL_SCROLL_ACTIONS)

ACTION_LABELS: Mapping[str, str] = {
    "scroll_down": "Feed scroll down",
    "scroll_up": "Feed scroll up",
    "click": "Click product",
    "detail_scroll_down": "Detail scroll down",
    "detail_scroll_up": "Detail scroll up",
    "swipe_image": "Swipe image",
    "view_params": "Click specification",
    "open_reviews": "Open reviews",
    "click_review": "Click review",
    "view_detail": "View full detail",
    "like": "Like",
    "save": "Save",
    "add_to_cart": "Add to cart",
    "purchase": "Purchase",
    "comment": "Post comment",
    "back": "Back to feed",
    "end": "End session",
}

LEGACY_ACTION_ALIASES: Mapping[str, str] = {
    "ipv_scroll_down": "detail_scroll_down",
    "ipv_scroll_up": "detail_scroll_up",
    "ipv_swipe_pic": "swipe_image",
    "ipv_click_param": "view_params",
    "ipv_enter_comment": "open_reviews",
    "read_reviews": "open_reviews",
    "ipv_click_comment": "click_review",
    "ipv_cart": "add_to_cart",
    "ipv_buy": "purchase",
    "back_home": "back",
    "return_to_home": "back",
    "click_to_detail": "view_detail",
}

LEGACY_SCREEN_ALIASES: Mapping[str, str] = {
    "ipv": "detail",
    "product_page": "detail",
    "nd": "detail",
}


def normalize_action(name: str | None) -> str:
    """Expand known action aliases and preserve unknown names."""
    text = str(name or "").strip()
    if not text:
        return ""
    return LEGACY_ACTION_ALIASES.get(text, text)


def normalize_screen(screen: str | None) -> str:
    """Lowercase the screen name and map legacy detail page aliases."""
    text = str(screen or "").strip().lower()
    if not text:
        return ""
    return LEGACY_SCREEN_ALIASES.get(text, text)


def layer_of(action: str) -> str:
    canonical = normalize_action(action)
    if canonical in ALL_DETAIL_ACTIONS and canonical not in FEED_ACTIONS:
        return "detail"
    if canonical in FEED_ACTIONS:
        return "feed"
    return "unknown"


def info_channel(action: str) -> str:
    canonical = normalize_action(action)
    for channel, members in INFO_CHANNELS.items():
        if canonical in members:
            return channel
    return ""


def match_click_target(
    title: Optional[str],
    item_id: Optional[str],
    candidates: Sequence[Product],
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve an exact item ID, or an exact full title when no ID is supplied."""
    target_id = str(item_id).strip() if item_id is not None and str(item_id).strip() else None
    target_title = str(title).strip() if title is not None and str(title).strip() else None
    for item in candidates:
        matched = (
            item.item_id == target_id
            if target_id is not None
            else bool(target_title) and item.title == target_title
        )
        if matched:
            return item.item_id, item.title
    return None, None


CANONICAL_REJECTIONS: Tuple[str, ...] = (
    "parse_failure",
    "fallback_substituted",
    "unknown_action",
    "illegal_in_state",
    "target_unresolved",
)


def classify_rejection(reason: str | None) -> str:
    text = (reason or "").strip()
    if not text:
        return ""
    if text in CANONICAL_REJECTIONS:
        return text
    lowered = text.lower()
    if "unparseable" in lowered or "parse" in lowered:
        return "parse_failure"
    if "unknown action" in lowered:
        return "unknown_action"
    if "not available" in lowered or "unavailable" in lowered:
        return "illegal_in_state"
    if "resolve" in lowered or "target" in lowered or "argument" in lowered or "text" in lowered:
        return "target_unresolved"
    return text


def rejection_gates(reason: str | None) -> Tuple[bool, bool, bool]:
    """Return ``(parse_ok, legal, target_resolved)`` for evaluation auditing."""
    canonical = classify_rejection(reason)
    if not canonical:
        return (True, True, True)
    if canonical in ("parse_failure", "fallback_substituted"):
        return (False, False, False)
    if canonical in ("unknown_action", "illegal_in_state"):
        return (True, False, False)
    return (True, True, False)


class ActionRule(Protocol):
    def available(self, state: Fields) -> ActionSpec | None: ...
    def apply(
        self, state: dict[str, Any], action: Action
    ) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]: ...


class BuiltinItemRule:
    """Apply an item action to the current session state."""

    SUPPORTED = frozenset(
        (
            "like",
            "save",
            "add_to_cart",
            "purchase",
            "open_reviews",
            "comment",
            "view_detail",
        )
    )

    def __init__(self, name: str) -> None:
        canonical = normalize_action(name)
        if canonical not in self.SUPPORTED:
            raise ValueError(f"Unknown built-in item rule: {name}")
        self.name = canonical

    def available(self, state: Fields) -> ActionSpec | None:
        if state.get("page") != "detail" or not state.get("current_item_id"):
            return None
        params = {"text": "nonempty string"} if self.name == "comment" else {}
        return ActionSpec(self.name, params, ACTION_LABELS.get(self.name, self.name))

    def apply(
        self, state: dict[str, Any], action: Action
    ) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
        item_id = str(state["current_item_id"])
        if self.name == "comment":
            text = action.arguments.get("text")
            if (
                set(action.arguments) != {"text"}
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError("Comment requires nonempty text")
            cleaned = text.strip()
            comments = dict(state.get("comments") or {})
            entries = list(comments.get(item_id) or ())
            first_time = len(entries) == 0
            entries.append(cleaned)
            comments[item_id] = entries
            state["comments"] = comments
            return state, (
                {
                    "type": "comment",
                    "item_id": item_id,
                    "text": cleaned,
                    "first_time": first_time,
                },
            )

        if action.arguments:
            raise ValueError("Detail item actions apply to the current product and take no arguments")

        if self.name == "open_reviews":
            seen_actions = list(state.get("detail_actions_taken") or ())
            first_time = "open_reviews" not in seen_actions
            state["subpage"] = "comment_list"
            return state, (
                {
                    "type": "open_reviews",
                    "item_id": item_id,
                    "first_time": first_time,
                },
            )

        set_key = {
            "like": "liked_items",
            "save": "saved_items",
            "add_to_cart": "carted_items",
            "purchase": "purchased_items",
            "view_detail": "viewed_detail_items",
        }[self.name]
        items = set(state.get(set_key) or ())
        first_time = item_id not in items
        items.add(item_id)
        state[set_key] = items
        return state, (
            {
                "type": self.name,
                "item_id": item_id,
                "first_time": first_time,
            },
        )
