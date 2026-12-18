from __future__ import annotations

from oneuser.types import Block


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
        ("age", ""),
        ("gender", ""),
        ("city", ""),
        ("has_vehicle", ""),
        ("has_car", ""),
        ("has_child", ""),
        ("has_baby", ""),
        ("mobile_brand", ""),
        ("phone_brand", ""),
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
                "has_vehicle": "has_car",
                "has_car": "has_vehicle",
                "has_child": "has_baby",
                "has_baby": "has_child",
                "mobile_brand": "phone_brand",
                "phone_brand": "mobile_brand",
            }
            if key in aliases:
                seen_keys.add(aliases[key])

    return ", ".join(parts) if parts else "Unknown"


def format_click_history(user_click_list: list[dict] | None, max_items: int = 20) -> str:
    if not user_click_list:
        return "None"
    lines = []
    for item in user_click_list[-max_items:]:
        title = (item.get("item_title") or item.get("title") or "").strip()
        if title:
            lines.append(f"- {title}")
    return "\n".join(lines) if lines else "None"


def format_buy_history(user_buy_list: list[dict] | None, max_items: int = 20) -> str:
    if not user_buy_list:
        return "None"
    lines = []
    for item in user_buy_list[-max_items:]:
        title = (item.get("item_title") or item.get("title") or "").strip()
        if title:
            lines.append(f"- {title}")
    return "\n".join(lines) if lines else "None"


class AttributeProfile:
    """Format attributes, clicks, and purchases as separate text blocks."""

    def build(self, user):
        return tuple(
            Block("text", value)
            for value in (
                format_user_profile(user.attributes),
                format_click_history(list(user.click_history)),
                format_buy_history(list(user.purchase_history)),
            )
        )
