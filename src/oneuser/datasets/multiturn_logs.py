"""Build sessions from feed and product page events."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Mapping, Sequence

from oneuser.environment.actions import normalize_action, normalize_screen
from oneuser.types import LoggedStep, Product, SessionData, UserContext

MULTITURN_SCREEN_WIDTH = 640
MULTITURN_VIEWPORT_HEIGHT = 1308
MULTITURN_SCROLL_STEP = 439
MULTITURN_DEFAULT_CARD_HEIGHT = 430.0


def _infer_scroll_y(
    visible_ids: Sequence[str],
    products_by_id: Mapping[str, Product],
    viewport_height: int = MULTITURN_VIEWPORT_HEIGHT,
) -> int:
    bboxes = [
        (float(p.bbox["y"]), float(p.bbox.get("height", MULTITURN_DEFAULT_CARD_HEIGHT)))
        for item_id in visible_ids
        if (p := products_by_id.get(item_id)) is not None and p.bbox
    ]
    if not bboxes:
        return 0
    candidates: set[int] = {0}
    for y, h in bboxes:
        candidates.add(max(0, int(round(y))))
        candidates.add(max(0, int(round(y + h - viewport_height))))
    best_pos = 0
    best_hits = -1
    for pos in sorted(candidates):
        hits = sum(
            1
            for y, h in bboxes
            if max(0.0, min(y + h, pos + viewport_height) - max(y, float(pos)))
            >= 0.5 * h
        )
        if hits > best_hits:
            best_hits = hits
            best_pos = pos
    return best_pos


def load_multiturn_session(
    raw: Mapping[str, Any],
    *,
    index: int = 0,
    image_root: Path | str | None = None,
) -> SessionData:
    seen_items: dict[str, dict[str, Any]] = {}
    for entry in raw.get("feed_catalog") or ():
        if isinstance(entry, Mapping) and entry.get("item_id"):
            seen_items[str(entry["item_id"])] = dict(entry)

    for step in raw.get("trajectory") or ():
        for item in step.get("visible_items") or ():
            if isinstance(item, Mapping) and item.get("item_id"):
                iid = str(item["item_id"])
                merged = {**seen_items.get(iid, {}), **dict(item)}
                seen_items[iid] = merged

    products_list: List[Product] = []
    for iid, entry in seen_items.items():
        bbox = dict(entry["bbox"]) if entry.get("bbox") else None
        page_img = entry.get("product_page_image_url") or entry.get("ipv_first_image") or ""
        views = {"first": str(page_img), "long": str(page_img)} if page_img else {}
        products_list.append(
            Product(
                item_id=iid,
                title=str(entry.get("item_title") or ""),
                price=entry.get("item_price", 0.0),
                category=str(entry.get("item_category") or entry.get("item_cate") or ""),
                presentation="image",
                bbox=bbox,
                detail_views=views,
            )
        )
    products_list.sort(
        key=lambda p: (
            float(p.bbox["y"]) if p.bbox else 0.0,
            float(p.bbox["x"]) if p.bbox else 0.0,
        )
    )
    products = tuple(products_list)
    by_id = {p.item_id: p for p in products}

    max_bottom = max(
        (
            float(p.bbox["y"]) + float(p.bbox.get("height", MULTITURN_DEFAULT_CARD_HEIGHT))
            for p in products
            if p.bbox
        ),
        default=float(MULTITURN_VIEWPORT_HEIGHT),
    )
    feed_img = raw.get("feed_long_image")
    feed_ref = (
        str(feed_img["url"])
        if isinstance(feed_img, Mapping) and feed_img.get("url")
        else str(raw.get("screenshot_url") or "")
    )
    doc_height = (
        int(feed_img["height"])
        if isinstance(feed_img, Mapping) and feed_img.get("height")
        else int(round(max_bottom))
    )
    max_scroll_y = max(0, doc_height - MULTITURN_VIEWPORT_HEIGHT)

    gt_steps: List[LoggedStep] = []
    current_detail_id: str | None = None
    for step in raw.get("trajectory") or ():
        raw_screen = str(step.get("step_type") or "feed")
        screen = "detail" if normalize_screen(raw_screen) == "detail" else "feed"
        action = normalize_action(step.get("action"))
        vis_ids = tuple(
            str(it["item_id"]) if isinstance(it, Mapping) else str(it)
            for it in (step.get("visible_items") or ())
            if (isinstance(it, Mapping) and it.get("item_id")) or isinstance(it, str)
        )
        if screen == "feed" and action == "click":
            target_id = str(step.get("clicked_item_id") or "") or None
            current_detail_id = target_id
        elif screen == "detail":
            target_id = str(step.get("item_id") or "") or (vis_ids[0] if vis_ids else current_detail_id)
            if action == "back":
                current_detail_id = None
        else:
            target_id = None

        scroll_top = step.get("scroll_top")
        inferred_scroll = (
            float(scroll_top)
            if scroll_top is not None
            else float(_infer_scroll_y(vis_ids, by_id))
            if screen == "feed"
            else None
        )
        prod = by_id.get(target_id or "")
        gt_steps.append(
            LoggedStep(
                screen=screen,
                action=action,
                target_item_id=target_id,
                target_title=prod.title if prod else "",
                visible_item_ids=vis_ids,
                scroll_y=inferred_scroll,
                scroll_distance=float(step["scroll_delta_px"])
                if step.get("scroll_delta_px") is not None
                else float(MULTITURN_SCROLL_STEP)
                if action in ("scroll_down", "scroll_up")
                else None,
            )
        )

    raw_info = dict(raw.get("user_info") or {})
    attributes = {
        "age": raw_info.get("age") or raw_info.get("age_group") or "",
        "gender": raw_info.get("gender") or "",
        "city": raw_info.get("city") or raw_info.get("region") or "",
        **raw_info,
    }
    clicks = tuple(dict(x) for x in (raw.get("click_history") or raw.get("user_click_list") or ()))
    buys = tuple(dict(x) for x in (raw.get("purchase_history") or raw.get("user_buy_list") or ()))
    user = UserContext(
        attributes=attributes,
        click_history=clicks,
        purchase_history=buys,
        visitor_id=str(raw.get("visitor_id") or raw.get("user_id") or f"user-{index}"),
        history_counts={"clicks": len(clicks), "buys": len(buys)},
    )

    session_id = str(
        raw.get("session_id") or raw.get("public_session_id") or f"session-{index:04d}"
    )
    return SessionData(
        session_id=session_id,
        dataset="multiturn",
        user=user,
        products=products,
        feed_layout="logged_bbox",
        feed_geometry={
            "screen_width": MULTITURN_SCREEN_WIDTH,
            "screen_height": MULTITURN_VIEWPORT_HEIGHT,
            "chrome_top": 0.0,
            "chrome_bottom": 0.0,
            "viewport_height": float(MULTITURN_VIEWPORT_HEIGHT),
            "max_scroll_y": max_scroll_y,
            "scroll_step": MULTITURN_SCROLL_STEP,
            "max_scroll_distance": MULTITURN_VIEWPORT_HEIGHT,
            "default_card_height": MULTITURN_DEFAULT_CARD_HEIGHT,
            "feed_image_ref": feed_ref,
        },
        initial_state={"scroll_y": int(gt_steps[0].scroll_y or 0) if gt_steps else 0},
        ground_truth=tuple(gt_steps),
        termination_reason="end" if gt_steps and gt_steps[-1].action == "end" else "",
        image_root=Path(image_root).resolve() if image_root is not None else None,
    )


def load_multiturn_sessions(
    path: Path | str,
    *,
    image_root: Path | str | None = None,
) -> list[SessionData]:
    path = Path(path)
    root = Path(image_root).resolve() if image_root is not None else path.resolve().parent
    sessions: list[SessionData] = []
    with path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if line.strip():
                sessions.append(load_multiturn_session(json.loads(line), index=idx, image_root=root))
    return sessions
