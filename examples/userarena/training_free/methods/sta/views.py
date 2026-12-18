"""Chinese Feed and product descriptions for the STA checkpoints."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import List, Optional

from recagent import ipv_geometry as geometry
from recagent.environment import Observation
from recagent.ipv_snapshot import (
    PageSnapshot, VisibleBlock, SUBPAGE_COMMENT_LIST, SUBPAGE_COMMENT_DETAIL,
)

from .context import build_action_candidates


ACTION_LABELS = {
    "ipv_scroll_down": "向下浏览", "ipv_scroll_up": "向上浏览",
    "ipv_swipe_pic": "滑动主图", "ipv_click_pic": "点开主图",
    "ipv_zoom_pic": "放大主图", "ipv_click_param": "查看参数",
    "ipv_enter_comment": "进入评价列表", "ipv_click_comment": "查看评价",
    "ipv_cart": "加入购物车", "ipv_buy": "购买",
}


def _price_text(price: object) -> str:
    if price is None or price == "":
        return "价格待确认"
    try:
        value = float(price)
    except (TypeError, ValueError):
        return "¥{}".format(price)
    return "¥{:g}".format(value)


def _short_category(category: str) -> str:
    return (category or "").split("-")[0]


def render_visible_block(
    block: geometry.Block,
    snapshot_parts: dict,
) -> Optional[VisibleBlock]:
    """Turn a laid-out block into its observation text.

    ``snapshot_parts`` carries the product-level content the blocks refer to.
    Returns ``None`` for blocks that render nothing.
    """
    kind = block.kind
    if kind == geometry.BLOCK_HERO:
        hero_index = snapshot_parts.get("hero_index")
        if hero_index is None:
            return VisibleBlock(kind, "商品主图")
        return VisibleBlock(kind, "主图：第 {} 张".format(hero_index + 1))
    if kind == geometry.BLOCK_PRICE:
        price = snapshot_parts.get("price")
        return VisibleBlock(kind, "价格：{}".format(_price_text(price))) if price not in (None, "") else None
    if kind == geometry.BLOCK_SKU:
        sku = snapshot_parts.get("sku") or ()
        if not sku:
            return None
        summary = " ".join("{} {}".format(label, value) for label, value in sku)
        return VisibleBlock(kind, "已选规格：{}".format(summary))
    if kind == geometry.BLOCK_PARAMS:
        parameters = snapshot_parts.get("parameters") or ()
        if not parameters:
            return None
        preview = " / ".join(
            "{} {}".format(label, value) for label, value in parameters[:3]
        )
        return VisibleBlock(kind, "商品参数入口：{}（共 {} 项）".format(
            preview, len(parameters)))
    if kind == geometry.BLOCK_REVIEW:
        reviews = snapshot_parts.get("reviews") or ()
        if not reviews:
            return None
        first = reviews[0]
        return VisibleBlock(kind, "评价区：{}「{}」".format(first.alias, first.content))
    return None


def render_snapshot(snapshot: PageSnapshot, step_number: int) -> str:
    """Serialize a snapshot into the observation text shown to the policy."""
    if snapshot.subpage == SUBPAGE_COMMENT_LIST:
        return _render_comment_list(snapshot, step_number)
    if snapshot.subpage == SUBPAGE_COMMENT_DETAIL:
        return _render_comment_detail(snapshot, step_number)
    return _render_main(snapshot, step_number)


def _header(snapshot: PageSnapshot, step_number: int, page_label: str) -> List[str]:
    lines = ["{}（第{}步）".format(page_label, step_number)]
    facts = ["商品：「{}」".format(snapshot.title)]
    if snapshot.price not in (None, ""):
        facts.append(_price_text(snapshot.price))
    if snapshot.category:
        facts.append("类目：{}".format(_short_category(snapshot.category)))
    lines.append("  ".join(facts))
    return lines


def _render_main(snapshot: PageSnapshot, step_number: int) -> str:
    lines = _header(snapshot, step_number, "IPV 商品详情页")
    state_facts = []
    if snapshot.tile_index is not None:
        state_facts.append("当前截图分片：第 {} 段".format(snapshot.tile_index + 1))
    elif snapshot.total_height:
        state_facts.append(
            "浏览位置：第 {:.1f} 屏 / 共 {:.1f} 屏（下方还剩 {:.1f} 屏）".format(
                snapshot.screen_position, snapshot.screen_count, snapshot.screens_below
            )
        )
    hero_visible = snapshot.tile_index == 0 or any(
        block.kind == geometry.BLOCK_HERO for block in snapshot.visible
    )
    if (
        hero_visible
        and snapshot.hero_index is not None
        and not snapshot.hero_opened
        and not snapshot.hero_zoomed
    ):
        state_facts.append("当前可见主图：第 {} 张".format(snapshot.hero_index + 1))
    if state_facts:
        lines.append("；".join(state_facts))

    if snapshot.visible:
        lines.extend(["", "当前屏可见："])
        lines.extend("- {}".format(block.text) for block in snapshot.visible)

    if snapshot.params_open:
        lines.append("")
        if snapshot.parameters:
            lines.append("参数抽屉（已展开，共 {} 项）：".format(len(snapshot.parameters)))
            lines.extend("- {}：{}".format(label, value) for label, value in snapshot.parameters)
        else:
            lines.append("参数抽屉：已展开（参数文本未结构化记录）")

    if snapshot.sku_open:
        lines.append("")
        if snapshot.sku_options:
            lines.append("规格选择层（已展开）：")
            lines.extend("- {}：{}".format(label, value) for label, value in snapshot.sku_options)
        else:
            lines.append("规格选择层：已展开（规格文本未结构化记录）")
    elif snapshot.sku_options:
        lines.append("已选规格：{}".format("；".join(
            "{}：{}".format(label, value) for label, value in snapshot.sku_options
        )))

    if snapshot.hero_zoomed:
        lines.append("主图查看器：已放大{}".format(
            "，第 {} 张".format(snapshot.hero_index + 1)
            if snapshot.hero_index is not None else ""))
    elif snapshot.hero_opened:
        lines.append("主图查看器：已打开{}".format(
            "，第 {} 张".format(snapshot.hero_index + 1)
            if snapshot.hero_index is not None else ""))

    if snapshot.selected_cta:
        lines.append("最近选择：{}".format(
            "加入购物车" if snapshot.selected_cta == "cart" else "立即购买"
        ))
    if snapshot.params_open:
        lines.append("底部操作栏：被参数抽屉遮挡")
    elif snapshot.selected_cta == "cart":
        lines.append("常显：底部操作栏（加入购物车（已加入） / 立即购买）")
    elif snapshot.selected_cta == "buy":
        lines.append("常显：底部操作栏（加入购物车 / 立即购买（已购买））")
    else:
        lines.append("常显：底部操作栏（加入购物车 / 立即购买）")
    lines.extend(_history_lines(snapshot))
    return "\n".join(lines)


def _history_lines(snapshot: PageSnapshot) -> List[str]:
    """Compact record of what the agent already did to this product."""
    if not snapshot.action_history:
        return []
    parts = []
    for action, count in snapshot.action_history:
        label = ACTION_LABELS.get(action, action)
        parts.append(label if count == 1 else "{}×{}".format(label, count))
    return ["你在本商品上已做过：{}".format("、".join(parts))]


def _render_comment_list(snapshot: PageSnapshot, step_number: int) -> str:
    lines = _header(snapshot, step_number, "IPV 评价列表页")
    if snapshot.reviews:
        lines.append("当前可见评价：")
        lines.extend(
            "- {}：「{}」".format(review.alias, review.content)
            for review in snapshot.reviews
        )
    else:
        lines.append("评价列表页（未记录结构化评价）")
    lines.extend(_off_page_bar_lines())
    lines.extend(_history_lines(snapshot))
    return "\n".join(lines)


def _render_comment_detail(snapshot: PageSnapshot, step_number: int) -> str:
    lines = _header(snapshot, step_number, "IPV 评价详情页")
    review = snapshot.open_review
    if review is None:
        lines.append("评价详情（正文未结构化记录）")
    else:
        lines.append("评价正文：「{}」".format(review.content))
    if snapshot.content_pv is not None:
        lines.append("评价内容位置：第 {} 项".format(snapshot.content_pv + 1))
    lines.extend(_off_page_bar_lines())
    lines.extend(_history_lines(snapshot))
    return "\n".join(lines)


def _off_page_bar_lines() -> List[str]:
    """Cart and buy return to the detail page from a review."""
    return [
        "底部操作栏：不可见（已离开商品详情页）",
        "加入购物车 / 立即购买仍可执行，执行时会先返回商品详情页",
    ]


def _top_category(value: object) -> str:
    return str(value or "").split("-")[0]


def _format_observation(observation: Observation) -> str:
    if observation.screen_type == "feed":
        lines = [
            "淘宝首页信息流（第{}步，滚动位置 {}/{}），当前可见商品：".format(
                observation.step_number, observation.scroll_position,
                observation.max_scroll_y,
            )
        ]
        for index, item in enumerate(observation.visible_items, 1):
            lines.append(
                "{}.「{}」¥{}（{}）".format(
                    index, item.item_title, item.item_price, _top_category(item.item_cate)
                )
            )
        return "\n".join(lines)
    if observation.snapshot is not None:
        return render_snapshot(observation.snapshot, observation.step_number)
    item = observation.current_item
    return "IPV 商品详情页（第{}步）：\n商品：「{}」".format(
        observation.step_number, item.item_title if item else ""
    )


def _visible_review_aliases(page_snapshot) -> List[str]:
    """Review targets explicitly named in the current observation."""
    if page_snapshot is None:
        return []
    from recagent import ipv_snapshot

    if page_snapshot.subpage == ipv_snapshot.SUBPAGE_COMMENT_LIST:
        return [review.alias for review in page_snapshot.reviews]
    if page_snapshot.subpage != ipv_snapshot.SUBPAGE_MAIN:
        return []
    visible = {
        review.alias
        for review in page_snapshot.reviews
        if any(review.alias in block.text for block in page_snapshot.visible)
    }
    return [review.alias for review in page_snapshot.reviews if review.alias in visible]


def action_candidates(observation: Observation) -> List[dict]:
    record = {
        "screen_type": observation.screen_type,
        "scroll_viewport_height": observation.scroll_viewport_height,
        "available_actions": list(observation.available_actions),
        "click_targets": list(
            dict.fromkeys(
                item.item_title
                for item in observation.visible_items
                if item.item_title
            )
        ),
        "comment_aliases": _visible_review_aliases(observation.snapshot),
    }
    return build_action_candidates(record)


def observation_text(observation: Observation, renderer) -> str:
    text = _format_observation(observation)
    note = getattr(renderer, "observation_note", lambda _: "")(observation)
    return text + ("\n" + note if note else "")


def student_view(observation):
    """Render exactly the blocks in the native viewport for the student prompt."""
    page = observation.snapshot
    if page is None or not page.visible:
        return observation
    parts = dict(price=page.price, parameters=page.parameters, sku=page.sku_options,
                 hero_index=page.hero_index, reviews=page.reviews)
    visible = tuple(render_visible_block(block, parts) for block in page.visible)
    return SimpleNamespace(**{**vars(observation), "snapshot": replace(page, visible=visible)})
