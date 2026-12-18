"""Reconstruct pre-action observations from logged sessions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple

from oneuser.environment import ImageStore, InteractiveEnvironment
from oneuser.environment.actions import DETAIL_SCROLL_ACTIONS, normalize_action
from oneuser.types import Action, ActionSpec, LoggedStep, Observation, SessionData, Transition

REPLAY_DISCARD_REASONS = (
    "action_unavailable",
    "target_unresolved",
    "missing_pre_action_detail_state",
    "comment_target_not_previously_visible",
)


@dataclass(frozen=True)
class ReplayPreAction:
    session_id: str
    step_index: int
    observation: Observation
    action_specs: Tuple[ActionSpec, ...]
    available_actions: Tuple[str, ...]
    visible_item_ids: Tuple[str, ...]
    review_aliases: Tuple[str, ...]
    replay_only: bool
    scroll_source: Optional[str]
    observation_provenance: str
    opening_click_step_index: Optional[int]
    desynced: bool


@dataclass(frozen=True)
class ReplayCommit:
    pre_action: ReplayPreAction
    ground_truth: Optional[Action]
    ground_truth_title: str
    ground_truth_item_id: Optional[str]
    ground_truth_alias: Optional[str]
    result: Optional[Transition]
    post_observation: Observation
    accepted: bool
    replay_only: bool
    discard_reason: str
    scroll_distance: Optional[int]
    scroll_distance_source: Optional[str]
    gui_image: str | tuple[str, ...]
    logged_scroll_y: Optional[float]
    retain_record_on_reject: bool


@dataclass(frozen=True)
class _PendingReplay:
    pre_action: ReplayPreAction
    step: LoggedStep
    logged_feed_state: bool


class ReplayCursor:
    """Expose each pre-action state, then advance with the recorded human action."""

    def __init__(
        self,
        session: SessionData,
        *,
        modality: str = "text",
        max_steps: int = 200,
        enabled_actions: Optional[Sequence[str]] = None,
        image_store: Optional[ImageStore] = None,
        layout_manifest: Any = None,
    ) -> None:
        self.session = session
        self.env = InteractiveEnvironment(
            modality=modality,
            enabled_actions=enabled_actions,
            max_steps=max_steps,
            strict_click=False,
            logged_replay=True,
            image_store=image_store,
            layout_manifest=layout_manifest,
        )
        self._observation = self.env.reset(session)
        self._trajectory = session.ground_truth
        self._index = 0
        self._pending: Optional[_PendingReplay] = None
        self._finished = False
        self._desynced = False
        self._opening_click_step_index: Optional[int] = None
        self._discards: Dict[str, int] = {r: 0 for r in REPLAY_DISCARD_REASONS}

    @property
    def discards(self) -> Dict[str, int]:
        return dict(self._discards)

    @property
    def finished(self) -> bool:
        return self._finished

    def _match_review_alias(self, step: LoggedStep) -> Optional[str]:
        if step.action != "click_review":
            return None
        visible = set(self.env.visible_review_aliases())
        for review in self.env.current_reviews:
            if review.alias in visible and review.review_index == step.review_index:
                return review.alias
        return None

    def _seat_feed(self, step: LoggedStep) -> Optional[str]:
        if self.env.page != "feed":
            return None
        if step.scroll_y is not None:
            self.env.seat_feed_scroll(step.scroll_y)
            scroll_source = "log"
        else:
            scroll_source = "assumed"
        if step.screen == "feed" and step.visible_item_ids:
            self.env.seat_logged_visible_items(step.visible_item_ids)
        self._observation = self.env.observe()
        if step.screen == "feed" and step.action == "click":
            self._opening_click_step_index = self._index
        return scroll_source

    def _build_pre_action(
        self, scroll_source: Optional[str], replay_only: bool
    ) -> ReplayPreAction:
        specs = self.env.available_actions()
        avail = tuple(s.name for s in specs)
        vis_ids = tuple(p.item_id for p in self.env.visible_items)
        aliases = self.env.visible_review_aliases() if self.env.page == "detail" else ()
        if self.env.page == "detail":
            provenance = "logged_current_pre_state"
        elif scroll_source == "log":
            provenance = "logged_feed_offset"
        elif scroll_source == "assumed":
            provenance = "modelled_feed_offset"
        else:
            provenance = "environment_state"
        return ReplayPreAction(
            session_id=self.session.session_id,
            step_index=self._index,
            observation=self._observation,
            action_specs=specs,
            available_actions=avail,
            visible_item_ids=vis_ids,
            review_aliases=aliases,
            replay_only=replay_only,
            scroll_source=scroll_source,
            observation_provenance=provenance,
            opening_click_step_index=(
                self._opening_click_step_index if self.env.page == "detail" else None
            ),
            desynced=self._desynced,
        )

    def next_pre_action(self) -> Optional[ReplayPreAction]:
        if self._pending is not None:
            raise RuntimeError("commit_ground_truth() is required before next_pre_action()")
        while not self._finished and self._index < len(self._trajectory):
            step = self._trajectory[self._index]
            scroll_source = self._seat_feed(step)
            if step.screen == "detail" and step.action not in ("back", "end"):
                if self.env.page != "detail":
                    self._discards["missing_pre_action_detail_state"] += 1
                    self._index += 1
                    continue
                self._observation = self.env.apply_logged_detail_step(step)
            if not step.action:
                pre = self._build_pre_action(scroll_source, replay_only=True)
                self._pending = _PendingReplay(pre, step, False)
                return pre
            logged_feed = self.env.page == "feed" and step.screen == "feed"
            if step.action == "click_review" and self._match_review_alias(step) is None:
                self._discards["comment_target_not_previously_visible"] += 1
                self._index += 1
                continue
            avail_names = {s.name for s in self.env.available_actions()}
            if step.action not in avail_names and not logged_feed:
                self._discards["action_unavailable"] += 1
                self._desynced = True
                self._index += 1
                continue
            pre = self._build_pre_action(scroll_source, replay_only=False)
            self._pending = _PendingReplay(pre, step, logged_feed)
            return pre
        self._finished = True
        return None

    def _step_title(self, step: LoggedStep) -> str:
        if step.target_title:
            return step.target_title
        prod = self.session.get_product(step.target_item_id)
        return prod.title if prod else ""

    def _scroll_label(self, step: LoggedStep) -> Tuple[Optional[int], Optional[str]]:
        if step.action in ("scroll_down", "scroll_up", "detail_scroll_down", "detail_scroll_up"):
            val = step.scroll_distance
            if isinstance(val, (int, float)) and math.isfinite(val) and abs(val) > 0:
                return int(round(abs(val))), "logged_current_action_pixels"
            return None, "distance_unknown"
        return None, None

    def commit_ground_truth(self) -> ReplayCommit:
        if self._pending is None:
            raise RuntimeError("next_pre_action() must return a state before committing")
        pending = self._pending
        self._pending = None
        step = pending.step
        title = self._step_title(step)

        if pending.pre_action.replay_only:
            self._index += 1
            return ReplayCommit(
                pre_action=pending.pre_action,
                ground_truth=None,
                ground_truth_title=title,
                ground_truth_item_id=step.target_item_id,
                ground_truth_alias=None,
                result=None,
                post_observation=self._observation,
                accepted=True,
                replay_only=True,
                discard_reason="",
                scroll_distance=None,
                scroll_distance_source=None,
                gui_image=step.gui_image,
                logged_scroll_y=step.scroll_y,
                retain_record_on_reject=False,
            )

        dist, dist_src = self._scroll_label(step)
        alias = self._match_review_alias(step)
        act_name = normalize_action(step.action)
        args: Dict[str, Any] = {}
        if act_name == "click":
            if step.target_item_id:
                args["item_id"] = step.target_item_id
            elif title:
                args["title"] = title
        elif act_name == "click_review" and alias:
            args["target"] = alias
        elif act_name in ("scroll_down", "scroll_up"):
            assert self.env.layout is not None
            args["distance"] = dist if dist is not None else self.env.layout.scroll_step
        elif act_name in DETAIL_SCROLL_ACTIONS:
            vp = int(pending.pre_action.observation.state.get("viewport_height") or 837)
            args["distance"] = min(vp, dist if dist is not None else vp)

        gt_action = Action(act_name, args)
        result = self.env.step(gt_action)
        accepted = result.reject_reason is None
        discard_reason = ""
        if not accepted:
            discard_reason = "target_unresolved"
            if not pending.logged_feed_state:
                self._discards[discard_reason] += 1
        self._observation = result.observation
        if accepted:
            if self.env.page == "feed":
                self._opening_click_step_index = None
            if result.terminated or result.truncated:
                self._finished = True
        self._index += 1
        return ReplayCommit(
            pre_action=pending.pre_action,
            ground_truth=gt_action,
            ground_truth_title=title,
            ground_truth_item_id=step.target_item_id,
            ground_truth_alias=alias,
            result=result,
            post_observation=self._observation,
            accepted=accepted,
            replay_only=False,
            discard_reason=discard_reason,
            scroll_distance=dist,
            scroll_distance_source=dist_src,
            gui_image=step.gui_image,
            logged_scroll_y=step.scroll_y,
            retain_record_on_reject=pending.logged_feed_state,
        )


LoggedReplayCursor = ReplayCursor
