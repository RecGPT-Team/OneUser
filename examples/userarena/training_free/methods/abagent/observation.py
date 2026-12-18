from __future__ import annotations

from recagent.environment import Observation
from recagent.ipv_snapshot import render_snapshot
from examples.userarena.training_free.pages import visible_reviews

from .actions import ElementTable, action_schema


def serialize_observation(observation: Observation) -> tuple[str, ElementTable]:
    item_titles = {
        str(item.biz_id): str(item.item_title)
        for item in observation.visible_items
        if item.biz_id and item.item_title
    }
    review_aliases = frozenset(visible_reviews(observation))
    if observation.screen_type == "feed":
        lines = [
            "UserArena Feed, step {}, scroll {}/{}.".format(
                observation.step_number,
                observation.scroll_position,
                observation.max_scroll_y,
            ),
            "Visible products:",
        ]
        for biz_id, title in item_titles.items():
            item = next(item for item in observation.visible_items if str(item.biz_id) == biz_id)
            lines.append(
                "- biz_id={} | title={} | price={} | category={}".format(
                    biz_id, title, item.item_price, item.item_cate
                )
            )
        body = "\n".join(lines)
    elif observation.snapshot is not None:
        body = render_snapshot(observation.snapshot, observation.step_number)
        if review_aliases:
            body += "\nVisible review aliases: {}".format(", ".join(sorted(review_aliases)))
    else:
        item = observation.current_item
        body = "UserArena IPV, step {}. Current product: {}".format(
            observation.step_number, item.item_title if item else "unknown"
        )

    content = (
        body
        + "\n\nAvailable actions (choose exactly one):\n"
        + action_schema(observation.available_actions)
        + "\nDescribe your reasoning concisely, then return one fenced JSON object in the shown action format."
    )
    return content, ElementTable(item_titles=item_titles, review_aliases=review_aliases)
