from __future__ import annotations

from oneuser.types import Block

PROFILE_ITEMS = 20


def history_titles(items):
    """Read ordered titles from user interaction histories."""
    titles = [
        str(item.get("item_title") or item.get("title") or "").strip()
        for item in items or []
    ]
    return [title for title in titles if title]


def profile_block(raw) -> str:
    info = raw.get("user_info") or {}
    fields = [
        f"{label}{info[key]}"
        for key, label in (("age", "Age: "), ("gender", "Gender: "), ("city", "City: "))
        if info.get(key)
    ]
    lines = ["# User context", "## User profile", ", ".join(fields) or "Unknown profile"]
    for key, label in (
        ("user_buy_list", "Recent conversions"),
        ("user_click_list", "Recent clicks"),
    ):
        titles = history_titles(raw.get(key))
        lines.append(
            f"## {label} (up to {PROFILE_ITEMS} recent titles; consecutive duplicates collapsed)\n"
            + ("\n".join(("- " + title for title in titles)) or "None")
        )
    return "\n".join(lines)


class MarkdownProfile:
    """Format attributes and interaction histories as Markdown."""

    def build(self, user):
        text = profile_block(
            {
                "user_info": user.attributes,
                "user_click_list": user.click_history,
                "user_buy_list": user.purchase_history,
            }
        )
        return (Block("text", text),)
