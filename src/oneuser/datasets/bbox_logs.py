"""Load sessions from GUI logs with product bounding boxes."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from oneuser.environment.actions import normalize_action, normalize_screen
from oneuser.environment.layout import (
    LOGGED_CHROME_BOTTOM,
    LOGGED_CHROME_TOP,
    LOGGED_DEFAULT_CARD_HEIGHT,
    LOGGED_FEED_VIEWPORT_HEIGHT,
    LOGGED_SCREEN_HEIGHT,
    LOGGED_SCREEN_WIDTH,
    LOGGED_SCROLL_STEP,
    is_clickable,
)
from oneuser.types import LoggedStep, Product, SessionData, UserContext


def image_ref(value: Any) -> str | tuple[str, ...]:
    return tuple(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value or "")


def _parameter_pairs(raw_params: Any) -> tuple[tuple[str, str], ...]:
    return tuple(
        (str(entry["label"]).strip(), str(entry["value"]).strip())
        for entry in (raw_params or ())
    )


def _delimited_pairs(value: Any) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for part in str(value or "").split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        label, _, item = part.partition(":")
        label, item = label.strip(), item.strip()
        if label and item:
            pairs.append((label, item))
    return tuple(pairs)


def recent_history(items: Sequence[Mapping[str, Any]], limit: int = 20) -> tuple[dict[str, Any], ...]:
    chronological = sorted(
        (dict(item) for item in items), key=lambda entry: entry.get("timestamp", 0)
    )
    return tuple(chronological[-limit:])


def cross_session_visits(raw: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield visits in ``pv_ids`` order, each with its own catalog and feed image."""
    pages = {str(entry["pv_id"]): entry for entry in raw["feed_session_screenshots"]}
    steps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for step in raw["trajectory"]:
        steps[str(step["pv_id"])].append(step)
    for value in raw["pv_ids"]:
        pv = str(value)
        visit = {
            key: deepcopy(val)
            for key, val in raw.items()
            if key not in {"trajectory", "pv_ids", "num_sessions", "feed_session_screenshots"}
        }
        visit.update(session_id=pv, pv_id=pv, trajectory=deepcopy(steps[pv]))
        page = pages[pv]
        visit.update(
            {key: deepcopy(page[key]) for key in ("feed_long_image", "feed_catalog")}
        )
        yield visit


def _extract_products(raw_catalog: Sequence[Mapping[str, Any]]) -> tuple[Product, ...]:
    items: list[Product] = []
    for raw in raw_catalog:
        bbox = {"width": 196.5, **dict(raw["bbox"])}
        views: dict[str, Any] = {}
        for view in ("first", "long", "params", "reviews"):
            ref = image_ref(raw.get(f"ipv_{view}_image"))
            if ref:
                views[view] = ref
        if raw.get("ipv_capture_meta"):
            views["capture_meta"] = dict(raw["ipv_capture_meta"])
        items.append(
            Product(
                item_id=str(raw.get("item_id") or ""),
                title=str(raw.get("item_title") or ""),
                price=raw.get("item_price", 0),
                category=str(raw.get("item_cate") or ""),
                presentation="image",
                bbox=bbox,
                parameters=_parameter_pairs(raw.get("item_params")),
                reviews=tuple(str(r).strip() for r in (raw.get("item_reviews") or ())),
                detail_views=views,
            )
        )
    items.sort(key=lambda item: (float(item.bbox["y"]), float(item.bbox["x"])))
    return tuple(items)


def _raw_step_to_logged(raw: Mapping[str, Any]) -> LoggedStep:
    step_type = normalize_screen(raw["step_type"])
    action = normalize_action(raw.get("action"))
    is_feed = step_type == "feed"
    scroll_dist = raw.get("scroll_delta_px") if is_feed else raw.get("scroll_distance")
    scroll_top = raw.get("scroll_top")
    target_id = raw.get("clicked_item_id") if action == "click" else (raw.get("item_id") or raw.get("clicked_item_id"))
    return LoggedStep(
        screen=step_type,
        action=action,
        target_item_id=str(target_id) if target_id else None,
        target_title=str(raw.get("item_title") or ""),
        visible_item_ids=tuple(str(v) for v in (raw.get("visible_items") or ())),
        review_index=raw.get("review_index"),
        scroll_y=float(scroll_top) if scroll_top is not None else None,
        scroll_distance=float(scroll_dist) if scroll_dist is not None else None,
        gui_image=image_ref(raw.get("gui_image")),
        detail_ui_state=dict(raw.get("ipv_step_ui_state") or {}),
        sku_options=_delimited_pairs(raw.get("property_values")),
    )


def _feed_click_reaches_detail(steps: Sequence[LoggedStep], index: int) -> bool:
    for follower in steps[index + 1 :]:
        if follower.screen == "detail":
            return True
        if follower.screen == "feed" and follower.action == "click":
            return False
    return False


def _feed_click_unpresentable(
    step: LoggedStep, products_by_id: Mapping[str, Product]
) -> bool:
    if step.screen != "feed" or step.action != "click" or step.scroll_y is None:
        return False
    item = products_by_id.get(step.target_item_id or "")
    if item is None or not item.bbox:
        return True
    return not is_clickable(
        item.bbox,
        step.scroll_y,
        LOGGED_FEED_VIEWPORT_HEIGHT,
        LOGGED_DEFAULT_CARD_HEIGHT,
    )


def _prepare_trajectory(
    raw_steps: Sequence[LoggedStep],
    products_by_id: Mapping[str, Product],
) -> tuple[tuple[LoggedStep, ...], dict[str, int]]:
    merged: list[LoggedStep] = []
    discards: dict[str, int] = {}

    def discard(reason: str) -> None:
        discards[reason] = discards.get(reason, 0) + 1

    skipping: Optional[str] = None
    on_detail = False
    for pos, step in enumerate(raw_steps):
        if skipping is not None:
            if step.action == "end":
                skipping = None
            elif step.screen != "feed":
                discard(skipping)
                continue
            elif step.action == "click":
                skipping = None

        if (
            on_detail
            and step.screen == "feed"
            and step.action != "click"
            and _feed_click_reaches_detail(raw_steps, pos)
        ):
            discard("detail_excursion_feed_noise")
            continue
        if _feed_click_unpresentable(step, products_by_id):
            discard("feed_click_unpresentable")
            skipping = "feed_click_unpresentable_excursion"
            continue
        if (
            step.screen == "feed"
            and step.action == "click"
            and not _feed_click_reaches_detail(raw_steps, pos)
        ):
            discard("feed_click_without_detail")
            skipping = "feed_click_without_detail_excursion"
            continue

        if step.action == "back" and step.screen == "transition":
            if not on_detail:
                discard("redundant_back_home")
                continue
            step = replace(step, screen="detail")
        if step.action == "end" and step.screen == "transition":
            prev = merged[-1] if merged else None
            ends_on_detail = prev is not None and prev.screen == "detail" and prev.action != "back"
            step = replace(
                step,
                screen="detail" if ends_on_detail else "feed",
                target_item_id=prev.target_item_id if (prev and ends_on_detail) else None,
                visible_item_ids=prev.visible_item_ids if prev else (),
            )
        merged.append(step)
        if step.action == "back":
            on_detail = False
        elif step.screen == "detail":
            on_detail = True
        elif step.screen == "feed":
            on_detail = step.action == "click"

    return tuple(merged), discards


def _structural_defects(steps: Sequence[LoggedStep]) -> dict[str, int]:
    counts = {
        "orphan_detail_step": 0,
        "detail_product_mismatch": 0,
        "back_home_without_page": 0,
        "feed_without_return": 0,
    }
    on_detail = False
    active_product = ""
    for step in steps:
        if step.action == "back":
            if not on_detail:
                counts["back_home_without_page"] += 1
            on_detail = False
            active_product = ""
            continue
        if step.screen == "detail":
            if not on_detail:
                counts["orphan_detail_step"] += 1
            elif active_product and step.target_item_id and step.target_item_id != active_product:
                counts["detail_product_mismatch"] += 1
            on_detail = True
            continue
        if step.screen == "feed":
            if on_detail:
                counts["feed_without_return"] += 1
            on_detail = step.action == "click"
            active_product = str(step.target_item_id or "") if on_detail else ""
    return counts


def load_bbox_session(
    raw: Mapping[str, Any],
    *,
    image_root: Path | str | None = None,
) -> SessionData:
    products = _extract_products(raw["feed_catalog"])
    by_id = {p.item_id: p for p in products}
    raw_steps = [_raw_step_to_logged(s) for s in raw["trajectory"]]
    prepared_steps, dropped = _prepare_trajectory(raw_steps, by_id)
    defects = _structural_defects(prepared_steps)

    raw_clicks = raw.get("user_click_list") or ()
    raw_buys = raw.get("user_buy_list") or ()
    supplied_counts = raw.get("history_counts") or {}
    history_counts = {
        "clicks": int(supplied_counts.get("clicks", len(raw_clicks))),
        "buys": int(supplied_counts.get("buys", len(raw_buys))),
    }
    user = UserContext(
        attributes=dict(raw.get("user_info") or {}),
        click_history=recent_history(raw_clicks, 20),
        purchase_history=recent_history(raw_buys, 20),
        visitor_id=str(raw.get("visitor_id") or ""),
        history_counts=history_counts,
    )

    feed_img = raw["feed_long_image"]
    content_height = int(LOGGED_SCREEN_HEIGHT) - round(LOGGED_CHROME_TOP) - round(LOGGED_CHROME_BOTTOM)
    max_scroll_y = max(0, int(feed_img["height"]) - content_height)
    initial_scroll = 0
    for step in raw_steps:
        if step.screen == "feed" and step.scroll_y is not None:
            initial_scroll = max(0, min(int(round(step.scroll_y)), max_scroll_y))
            break

    feed_geometry = {
        "screen_width": LOGGED_SCREEN_WIDTH,
        "screen_height": LOGGED_SCREEN_HEIGHT,
        "chrome_top": LOGGED_CHROME_TOP,
        "chrome_bottom": LOGGED_CHROME_BOTTOM,
        "viewport_height": float(content_height),
        "max_scroll_y": max_scroll_y,
        "scroll_step": LOGGED_SCROLL_STEP,
        "max_scroll_distance": int(round(LOGGED_FEED_VIEWPORT_HEIGHT)),
        "default_card_height": LOGGED_DEFAULT_CARD_HEIGHT,
        "feed_image_ref": image_ref(feed_img.get("url")),
    }

    return SessionData(
        session_id=str(raw.get("session_id") or raw.get("pv_id") or ""),
        dataset="bbox_gui",
        user=user,
        products=products,
        feed_layout="logged_bbox",
        feed_geometry=feed_geometry,
        initial_state={"scroll_y": initial_scroll},
        ground_truth=prepared_steps,
        termination_reason=str(raw.get("termination_reason") or ""),
        dropped_steps=dropped,
        structural_defects=defects,
        image_root=Path(image_root).resolve() if image_root is not None else None,
    )


def iter_bbox_sessions(
    path: Path | str,
    *,
    image_root: Path | str | None = None,
    max_sessions: int | None = None,
    stats: dict[str, int] | None = None,
    skip_defective: bool = False,
) -> Iterator[SessionData]:
    path = Path(path)
    root = Path(image_root).resolve() if image_root is not None else path.resolve().parent
    counts = stats if stats is not None else {}
    seen: set[str] = set()
    yielded = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            visits = list(cross_session_visits(raw)) if "pv_ids" in raw else [raw]
            for visit in visits:
                session = load_bbox_session(visit, image_root=root)
                if not session.session_id or session.session_id in seen:
                    raise ValueError("Session IDs must be nonempty and unique")
                seen.add(session.session_id)
                counts["sessions"] = counts.get("sessions", 0) + 1
                if skip_defective and any(session.structural_defects.values()):
                    counts["dropped_sessions"] = counts.get("dropped_sessions", 0) + 1
                    for reason, num in session.structural_defects.items():
                        if num:
                            counts[reason] = counts.get(reason, 0) + num
                    continue
                yield session
                yielded += 1
                if max_sessions is not None and yielded >= max_sessions:
                    return
