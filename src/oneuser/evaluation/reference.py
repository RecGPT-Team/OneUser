"""Reference trace extraction and structural quality auditing from logged sessions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from oneuser.datasets.bbox_logs import (
    _feed_click_reaches_detail,
    _raw_step_to_logged,
    cross_session_visits,
    load_bbox_session,
)
from oneuser.environment.actions import layer_of
from oneuser.types import LoggedStep, SessionData
from .trace import RolloutStep, RolloutTrace, UserProfile, parse_price

FUNNEL_EVENTS = ("click", "detail", "cart", "buy")


def profile_from_session(session: SessionData) -> UserProfile:
    counts = session.user.history_counts or {}
    clicks = int(counts.get("clicks", len(session.user.click_history)))
    buys = int(counts.get("buys", len(session.user.purchase_history)))
    categories = [
        str(item.get("cate") or item.get("category") or "")
        for item in session.user.click_history
        if item.get("cate") or item.get("category")
    ]
    return UserProfile(
        visitor_id=str(session.user.visitor_id or ""),
        click_history=clicks,
        buy_history=buys,
        history_price_mean=None,
        history_categories=categories,
        attributes=dict(session.user.attributes or {}),
    )


def real_trace(session: SessionData) -> RolloutTrace:
    steps: List[RolloutStep] = []
    current_item_id: Optional[str] = None
    policy_steps = [s for s in session.ground_truth if s.action]
    for pos, step in enumerate(policy_steps, 1):
        layer = step.screen if step.screen in ("feed", "detail") else layer_of(step.action)
        if step.action == "click" and step.target_item_id:
            current_item_id = str(step.target_item_id)
        item_id = str(step.target_item_id) if step.target_item_id else None
        if layer == "detail" and not item_id:
            item_id = current_item_id
        prod = session.get_product(item_id) if item_id else None
        price = parse_price(prod.price) if prod else None
        cate = str(prod.category or "") if prod else ""
        title = step.target_title or (prod.title if (step.action != "end" and prod) else "")
        steps.append(
            RolloutStep(
                index=pos,
                layer=layer,
                action=step.action,
                executed=True,
                target_item_id=item_id,
                target_title=title,
                target_alias=(
                    f"C{step.review_index + 1}" if step.review_index is not None else None
                ),
                item_price=price,
                item_cate=cate,
                visible_item_ids=list(step.visible_item_ids),
            )
        )
    return RolloutTrace(
        session_id=session.session_id,
        source="real",
        rollout_index=0,
        visitor_id=str(session.user.visitor_id or ""),
        profile=profile_from_session(session),
        steps=steps,
        terminated=True,
        truncated=False,
        termination_reason=session.termination_reason or "",
        max_steps=len(steps),
        model="ground_truth",
    )


def _funnel_flags(steps: Sequence[LoggedStep]) -> Dict[str, bool]:
    actions = {s.action for s in steps}
    return {
        "click": "click" in actions,
        "detail": any(s.screen == "detail" or s.action == "back" for s in steps),
        "cart": "add_to_cart" in actions,
        "buy": "purchase" in actions,
    }


def _clicks_without_detail(raw_steps: Sequence[LoggedStep]) -> tuple[int, int]:
    total = 0
    via_back = 0
    for idx, step in enumerate(raw_steps):
        if step.screen != "feed" or step.action != "click":
            continue
        if _feed_click_reaches_detail(raw_steps, idx):
            continue
        total += 1
        excursion: list[LoggedStep] = []
        for follower in raw_steps[idx + 1 :]:
            if follower.screen == "feed":
                if follower.action == "click":
                    break
                continue
            excursion.append(follower)
        via_back += int(any(f.action == "back" for f in excursion))
    return (total, via_back)


def _session_audit(raw: Mapping[str, Any], session: SessionData) -> dict[str, Any]:
    raw_steps = [_raw_step_to_logged(s) for s in raw["trajectory"]]
    clicks_before = sum(1 for s in raw_steps if s.screen == "feed" and s.action == "click")
    clicks_after = sum(1 for s in session.ground_truth if s.action == "click")
    without_detail, via_back = _clicks_without_detail(raw_steps)
    return {
        "dropped": dict(session.dropped_steps),
        "raw_steps": len(raw_steps),
        "kept_steps": len(session.ground_truth),
        "clicks_before": clicks_before,
        "clicks_after": clicks_after,
        "funnel_before": _funnel_flags(raw_steps),
        "funnel_after": _funnel_flags(session.ground_truth),
        "clicks_without_detail": without_detail,
        "clicks_without_detail_via_back_home": via_back,
        "has_detail_step": any(s.screen == "detail" for s in raw_steps),
    }


def validate_cohort_fields(
    path: Path,
    schemes: Optional[Sequence[str]] = None,
    session_ids: Optional[set[str]] = None,
) -> None:
    from .metrics.l3 import DEFAULT_SCHEMES

    if "category_breadth" not in (schemes or DEFAULT_SCHEMES):
        return
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            visits = list(cross_session_visits(raw)) if "pv_ids" in raw else [raw]
            for visit in visits:
                session = load_bbox_session(visit)
                if any(session.structural_defects.values()):
                    continue
                if session_ids is not None and session.session_id not in session_ids:
                    continue
                if any(
                    "cate" not in item and "category" not in item
                    for item in session.user.click_history
                ):
                    raise ValueError(
                        "L3 category_breadth requires click_history[].cate / category"
                    )


def real_traces(
    path: Path,
    *,
    max_sessions: Optional[int] = None,
    audit: Optional[Dict[str, dict]] = None,
    loader_stats: Optional[Dict[str, int]] = None,
) -> Iterator[RolloutTrace]:
    counts = loader_stats if loader_stats is not None else {}
    seen: set[str] = set()
    yielded = 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            visits = list(cross_session_visits(raw)) if "pv_ids" in raw else [raw]
            for visit in visits:
                session = load_bbox_session(visit)
                if not session.session_id or session.session_id in seen:
                    raise ValueError("Reference session IDs must be nonempty and unique")
                seen.add(session.session_id)
                counts["sessions"] = counts.get("sessions", 0) + 1
                if any(session.structural_defects.values()):
                    counts["dropped_sessions"] = counts.get("dropped_sessions", 0) + 1
                    for reason, num in session.structural_defects.items():
                        if num:
                            counts[reason] = counts.get(reason, 0) + num
                    continue
                if audit is not None:
                    audit[session.session_id] = _session_audit(visit, session)
                yield real_trace(session)
                yielded += 1
                if max_sessions is not None and yielded >= max_sessions:
                    return
