from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from oneuser.types import (
    Action,
    ActionSpec,
    LoggedStep,
    Observation,
    Product,
    SessionData,
    Transition,
)
from .actions import (
    ACTION_LABELS,
    BENCHMARK_DETAIL_ACTIONS,
    DEFAULT_CATALOG_DETAIL_ACTIONS,
    DETAIL_SCROLL_ACTIONS,
    FEED_SCROLL_ACTIONS,
    ActionRule,
    BuiltinItemRule,
    match_click_target,
    normalize_action,
    normalize_screen,
)
from .layout import (
    BLOCK_REVIEW,
    DETAIL_VIEWPORT_HEIGHT,
    MIN_SCROLL_DISTANCE,
    FeedLayout,
    PageLayout,
    ScreenBox,
    load_layout_manifest,
    with_measured_blocks,
)
from .renderers import (
    SUBPAGE_COMMENT_LIST,
    SUBPAGE_MAIN,
    ImageStore,
    ObservationRenderer,
    ReviewEntry,
    build_reviews,
)


def _normalize_layouts(manifest: Any) -> Dict[str, PageLayout]:
    if manifest is None:
        return {}
    if not isinstance(manifest, Mapping):
        return load_layout_manifest(manifest)
    resolved: Dict[str, PageLayout] = {}
    for item_id, entry in manifest.items():
        if isinstance(entry, PageLayout):
            resolved[str(item_id)] = entry
        elif isinstance(entry, Mapping) and entry.get("total_height"):
            resolved[str(item_id)] = PageLayout.from_measurement(entry)
    return resolved


class InteractiveEnvironment:
    """Track the feed, product detail page, and scroll positions as actions execute."""

    def __init__(
        self,
        modality: str = "text",
        *,
        enabled_actions: Optional[Sequence[str]] = None,
        rules: Sequence[ActionRule] = (),
        max_steps: Optional[int] = None,
        strict_click: bool = True,
        count_invalid_actions: bool = True,
        logged_replay: bool = False,
        evaluation_mode: bool = False,
        image_store: Optional[ImageStore] = None,
        layout_manifest: Any = None,
    ) -> None:
        if modality not in ("text", "gui", "multimodal"):
            raise ValueError("modality must be 'text', 'gui', or 'multimodal'")
        self.modality = modality
        self._explicit_actions: Optional[Tuple[str, ...]] = (
            tuple(normalize_action(a) for a in enabled_actions)
            if enabled_actions is not None
            else None
        )
        self.custom_rules: Tuple[ActionRule, ...] = tuple(rules)
        self.max_steps = max_steps
        self.strict_click = strict_click
        self.count_invalid_actions = count_invalid_actions
        self.logged_replay = logged_replay
        self.evaluation_mode = evaluation_mode
        self.renderer = ObservationRenderer(image_store=image_store)
        self._manifest_layouts = _normalize_layouts(layout_manifest)

        self.session: Optional[SessionData] = None
        self.layout: Optional[FeedLayout] = None
        self.by_id: Dict[str, Product] = {}
        self.done: bool = True

    def reset(self, session: SessionData, *, seed: int = 0) -> Observation:
        del seed
        self.session = session
        self.renderer.bind(session.image_root)
        self.layout = FeedLayout(
            session.feed_layout,
            session.products,
            geometry_meta=session.feed_geometry,
        )
        self.by_id = {p.item_id: p for p in self.layout.products}
        self._detail_layouts: Dict[str, PageLayout] = dict(self._manifest_layouts)
        self._resolved_pixel_layouts: set[str] = set()

        init = dict(session.initial_state or {})
        page = normalize_screen(str(init.get("page", "feed"))) or "feed"
        scroll_y = int(round(float(init.get("scroll_y", 0))))
        current_id = init.get("current_item_id")
        if page not in ("feed", "detail") or not (0 <= scroll_y <= self.layout.max_scroll_y):
            raise ValueError("Invalid initial viewport state")
        if (page == "detail" and str(current_id or "") not in self.by_id) or (
            page == "feed" and current_id is not None
        ):
            raise ValueError("Invalid initial product state")

        self._page: str = page
        self._scroll_y: int = scroll_y
        self._current_item: Optional[Product] = (
            self.by_id[str(current_id)] if current_id is not None else None
        )
        self._step_count: int = 0
        self._history: List[str] = []
        self._logged_visible_items: Optional[List[Product]] = None

        self._liked_items: set[str] = set()
        self._saved_items: set[str] = set()
        self._carted_items: set[str] = set()
        self._purchased_items: set[str] = set()
        self._viewed_detail_items: set[str] = set()
        self._comments: Dict[str, List[str]] = {}
        self._custom_state: Dict[str, Any] = {
            k: deepcopy(v)
            for k, v in init.items()
            if k not in ("page", "scroll_y", "current_item_id")
        }

        self._reset_detail_view()
        self.done = False
        return self.observe()

    def _reset_detail_view(self) -> None:
        self._detail_actions_taken: List[str] = []
        self._detail_scroll_y: int = 0
        self._main_scroll_y: int = 0
        self._hero_index: int = 0
        self._params_open: bool = False
        self._sku_open: bool = False
        self._sku_options: Tuple[Tuple[str, str], ...] = (
            self._current_item.sku_options if self._current_item else ()
        )
        self._subpage: str = SUBPAGE_MAIN
        self._step_gui_image: str | tuple[str, ...] = ""
        self._seen_review_indices: set[int] = set()
        self._seen_hero_indices: set[int] = {0}

    @property
    def page(self) -> str:
        return self._page

    @property
    def scroll_y(self) -> int:
        return self._scroll_y

    @property
    def current_item(self) -> Optional[Product]:
        return self._current_item

    @property
    def custom_state(self) -> Mapping[str, Any]:
        return dict(self._custom_state)

    @property
    def visible_items(self) -> List[Product]:
        if self._page != "feed" or self.layout is None:
            return []
        if self._logged_visible_items is not None:
            return list(self._logged_visible_items)
        return self.layout.visible_products(self._scroll_y)

    @property
    def clickable_items(self) -> List[Product]:
        if self._page != "feed" or self.layout is None:
            return []
        if self._logged_visible_items is not None:
            return list(self._logged_visible_items)
        return self.layout.clickable_products(self._scroll_y)

    @property
    def screen_boxes(self) -> Tuple[ScreenBox, ...]:
        if self._page != "feed" or self.layout is None:
            return ()
        return self.layout.screen_boxes(self._scroll_y, visible_only=True)

    def item_activity(self, item_id: Optional[str] = None) -> Dict[str, Any]:
        key = item_id or (self._current_item.item_id if self._current_item else None)
        if not key:
            return {}
        return {
            "liked": key in self._liked_items,
            "saved": key in self._saved_items,
            "carted": key in self._carted_items,
            "purchased": key in self._purchased_items,
            "viewed_detail": key in self._viewed_detail_items,
            "comments": list(self._comments.get(key, ())),
        }

    def set_feed_layout(self, feed_layout: str) -> Observation:
        """Switch between ``double_column`` and ``single_column`` while preserving position."""
        if self.session is None or self.layout is None:
            raise RuntimeError("Reset before changing layout")
        if feed_layout not in ("double_column", "single_column"):
            raise ValueError(f"Unsupported grid layout: {feed_layout}")
        visible = self.visible_items
        first_idx = (
            next(
                (i for i, p in enumerate(self.layout.products) if p.item_id == visible[0].item_id),
                0,
            )
            if visible
            else 0
        )
        self.layout = FeedLayout(
            feed_layout,
            self.session.products,
            geometry_meta=self.session.feed_geometry,
        )
        self.by_id = {p.item_id: p for p in self.layout.products}
        if self._current_item is not None:
            self._current_item = self.by_id[self._current_item.item_id]
        columns = 2 if feed_layout == "double_column" else 1
        target_scroll = (first_idx // columns) * self.layout.scroll_step
        self._scroll_y = min(self.layout.max_scroll_y, target_scroll)
        return self.observe()

    def seat_feed_scroll(self, scroll_y: float) -> int:
        if self._page != "feed" or self.layout is None:
            raise ValueError("seat_feed_scroll requires Feed page")
        self._scroll_y = max(0, int(round(float(scroll_y))))
        self.layout.max_scroll_y = max(self.layout.max_scroll_y, self._scroll_y)
        return self._scroll_y

    def seat_logged_visible_items(self, item_ids: Sequence[str]) -> None:
        if not self.logged_replay:
            raise ValueError("Logged visible items can only be seated during replay")
        self._logged_visible_items = [
            self.by_id[str(iid)] for iid in item_ids if str(iid) in self.by_id
        ]

    def apply_logged_detail_step(self, step: LoggedStep) -> Observation:
        if self._page != "detail" or self._current_item is None:
            raise ValueError("Logged Detail state requires active Detail screen")
        if step.target_item_id and step.target_item_id != self._current_item.item_id:
            raise ValueError(
                f"Detail step product {step.target_item_id} != current {self._current_item.item_id}"
            )
        ui = dict(step.detail_ui_state or {})
        self._subpage = (
            SUBPAGE_COMMENT_LIST if ui.get("reviewExpanded") is True else SUBPAGE_MAIN
        )
        self._params_open = ui.get("paramsOpen") is True
        self._sku_open = ui.get("skuOpen") is True
        if ui.get("heroIndex") is not None:
            self._hero_index = int(ui["heroIndex"])
        if step.sku_options:
            self._sku_options = step.sku_options
        if step.gui_image:
            self._step_gui_image = step.gui_image
        return self.observe()

    def current_detail_layout(self) -> Optional[PageLayout]:
        item = self._current_item
        if item is None:
            return None
        if item.item_id not in self._resolved_pixel_layouts:
            measured = self.renderer.measure_detail_layout(item)
            if measured is not None:
                seated, _ = with_measured_blocks(
                    measured, self._detail_layouts.get(item.item_id)
                )
                self._detail_layouts[item.item_id] = seated
            self._resolved_pixel_layouts.add(item.item_id)
        return self._detail_layouts.get(item.item_id)

    @property
    def current_reviews(self) -> Tuple[ReviewEntry, ...]:
        if self._current_item is None:
            return ()
        extra = tuple(self._comments.get(self._current_item.item_id, ()))
        return build_reviews(tuple(self._current_item.reviews) + extra)

    def visible_review_aliases(self) -> Tuple[str, ...]:
        reviews = self.current_reviews
        if not reviews:
            return ()
        if self._subpage == SUBPAGE_COMMENT_LIST:
            return tuple(r.alias for r in reviews)
        detail_layout = self.current_detail_layout()
        if (
            self._subpage == SUBPAGE_MAIN
            and detail_layout is not None
            and any(b.kind == BLOCK_REVIEW for b in detail_layout.visible_blocks(self._detail_scroll_y))
        ):
            return (reviews[0].alias,)
        return ()

    def _detail_action_counts(self) -> Tuple[Tuple[str, int], ...]:
        counts: Dict[str, int] = {}
        for act in self._detail_actions_taken:
            if act in ("back", "end"):
                continue
            counts[act] = counts.get(act, 0) + 1
        return tuple(counts.items())

    def observe(self) -> Observation:
        if self.session is None or self.layout is None:
            raise RuntimeError("Reset before observing")
        return self.renderer.render(
            modality=self.modality,
            dataset=self.session.dataset,
            page=self._page,
            step=self._step_count,
            layout=self.layout,
            feed_geometry=self.session.feed_geometry,
            scroll_y=self._scroll_y,
            visible_items=self.visible_items,
            clickable_items=self.clickable_items,
            current_item=self._current_item,
            item_activity=self.item_activity(),
            subpage=self._subpage,
            detail_scroll_y=self._detail_scroll_y,
            detail_layout=self.current_detail_layout() if self._page == "detail" else None,
            hero_index=self._hero_index if self._page == "detail" else None,
            params_open=self._params_open,
            sku_open=self._sku_open,
            sku_options=self._sku_options,
            reviews=self.current_reviews,
            detail_action_counts=self._detail_action_counts(),
            step_gui_image=self._step_gui_image,
        )

    def _active_detail_action_names(self) -> Tuple[str, ...]:
        if self._explicit_actions is not None:
            return self._explicit_actions
        assert self.session is not None
        if self.session.dataset == "bbox_gui":
            return BENCHMARK_DETAIL_ACTIONS
        if self.session.dataset == "multiturn":
            return ("view_detail", "add_to_cart", "purchase", "back", "end")
        return DEFAULT_CATALOG_DETAIL_ACTIONS

    def _rule_state_snapshot(self) -> Dict[str, Any]:
        return {
            "page": self._page,
            "scroll_y": self._scroll_y,
            "current_item_id": self._current_item.item_id if self._current_item else None,
            "subpage": self._subpage,
            "liked_items": set(self._liked_items),
            "saved_items": set(self._saved_items),
            "carted_items": set(self._carted_items),
            "purchased_items": set(self._purchased_items),
            "viewed_detail_items": set(self._viewed_detail_items),
            "comments": deepcopy(self._comments),
            "detail_actions_taken": list(self._detail_actions_taken),
            **deepcopy(self._custom_state),
        }

    def _action_table(self) -> Dict[str, Tuple[ActionSpec, Optional[ActionRule]]]:
        if self.done or self.layout is None or self.session is None:
            return {}
        table: Dict[str, Tuple[ActionSpec, Optional[ActionRule]]] = {}

        if self._page == "feed":
            visible = self.visible_items
            if visible:
                if self.modality == "gui":
                    target_schema: Dict[str, Any] = {
                        "x": "viewport pixel",
                        "y": "viewport pixel",
                    }
                else:
                    target_schema = {
                        "item_id": [p.item_id for p in visible],
                        "title": [p.title for p in visible if p.title],
                    }
                table["click"] = (
                    ActionSpec("click", target_schema, ACTION_LABELS["click"]),
                    None,
                )
            can_down = (
                self.logged_replay and not self.evaluation_mode
            ) or self._scroll_y < self.layout.max_scroll_y
            if can_down:
                dist_param = (
                    {"distance": f"1..{self.layout.max_scroll_distance}"}
                    if self.session.dataset != "catalog"
                    else {}
                )
                table["scroll_down"] = (
                    ActionSpec("scroll_down", dist_param, ACTION_LABELS["scroll_down"]),
                    None,
                )
            if self._scroll_y > 0:
                dist_param = (
                    {"distance": f"1..{self.layout.max_scroll_distance}"}
                    if self.session.dataset != "catalog"
                    else {}
                )
                table["scroll_up"] = (
                    ActionSpec("scroll_up", dist_param, ACTION_LABELS["scroll_up"]),
                    None,
                )
            table["end"] = (ActionSpec("end", {}, ACTION_LABELS["end"]), None)
        else:
            detail_layout = self.current_detail_layout()
            detail_vp = detail_layout.viewport_height if detail_layout else DETAIL_VIEWPORT_HEIGHT
            can_detail_down = (
                True
                if (detail_layout is None or self._subpage != SUBPAGE_MAIN)
                else self._detail_scroll_y < detail_layout.max_scroll_y
            )
            can_detail_up = self._detail_scroll_y > 0
            aliases = self.visible_review_aliases()

            for act in self._active_detail_action_names():
                if act in ("back", "end"):
                    continue
                if act == "detail_scroll_down":
                    if can_detail_down:
                        table[act] = (
                            ActionSpec(act, {"distance": f"1..{detail_vp}"}, ACTION_LABELS[act]),
                            None,
                        )
                elif act == "detail_scroll_up":
                    if can_detail_up:
                        table[act] = (
                            ActionSpec(act, {"distance": f"1..{detail_vp}"}, ACTION_LABELS[act]),
                            None,
                        )
                elif act in ("swipe_image", "view_params"):
                    table[act] = (ActionSpec(act, {}, ACTION_LABELS[act]), None)
                elif act == "click_review":
                    if aliases:
                        table[act] = (
                            ActionSpec(act, {"target": list(aliases)}, ACTION_LABELS[act]),
                            None,
                        )
                elif act in BuiltinItemRule.SUPPORTED:
                    rule = BuiltinItemRule(act)
                    spec = rule.available(self._rule_state_snapshot())
                    if spec is not None:
                        table[spec.name] = (spec, rule)

            table["back"] = (ActionSpec("back", {}, ACTION_LABELS["back"]), None)
            table["end"] = (ActionSpec("end", {}, ACTION_LABELS["end"]), None)

        state_view = self._rule_state_snapshot()
        for custom in self.custom_rules:
            spec = custom.available(deepcopy(state_view))
            if spec is not None:
                if spec.name in table:
                    raise ValueError(f"Conflicting custom action rule: {spec.name}")
                table[spec.name] = (spec, custom)

        return table

    def available_actions(self) -> Tuple[ActionSpec, ...]:
        return tuple(spec for spec, _ in self._action_table().values())

    def _resolve_scroll_distance(self, action_name: str, args: Mapping[str, Any]) -> int:
        assert self.layout is not None
        if not args:
            if action_name in FEED_SCROLL_ACTIONS:
                return self.layout.scroll_step
            detail_layout = self.current_detail_layout()
            return detail_layout.viewport_height if detail_layout else DETAIL_VIEWPORT_HEIGHT
        if set(args) != {"distance"}:
            raise ValueError("Scroll only accepts an optional integer distance")
        dist = args["distance"]
        if type(dist) is not int:
            raise ValueError("Cannot resolve scroll distance: integer required")
        if action_name in FEED_SCROLL_ACTIONS:
            maximum = self.layout.max_scroll_distance
        else:
            detail_layout = self.current_detail_layout()
            maximum = detail_layout.viewport_height if detail_layout else DETAIL_VIEWPORT_HEIGHT
        if not (MIN_SCROLL_DISTANCE <= dist <= maximum):
            if self.logged_replay and not self.evaluation_mode:
                return max(MIN_SCROLL_DISTANCE, dist)
            raise ValueError("Cannot resolve scroll distance: out of viewport range")
        return dist

    def _resolve_click(self, args: Mapping[str, Any]) -> Product:
        assert self.layout is not None
        if self.modality == "gui" and not self.logged_replay:
            if set(args) == {"x", "y"} and all(type(v) is int for v in args.values()):
                hit = self.layout.hit_test(args["x"], args["y"], self._scroll_y, normalized=False)
                if hit is not None:
                    return hit
            elif (
                set(args) == {"coordinate"}
                and isinstance(args["coordinate"], (list, tuple))
                and len(args["coordinate"]) == 2
            ):
                cx, cy = args["coordinate"]
                hit = self.layout.hit_test(cx, cy, self._scroll_y, normalized=True)
                if hit is not None:
                    return hit
            raise ValueError("Cannot resolve click target: coordinates must hit a visible product")

        allowed_keys = {"item_id", "title", "target", "x", "y", "coordinate"}
        if not args or not set(args).issubset(allowed_keys):
            raise ValueError("Cannot resolve click target: invalid click arguments")

        if "x" in args and "y" in args and all(type(args[k]) is int for k in ("x", "y")):
            hit = self.layout.hit_test(args["x"], args["y"], self._scroll_y, normalized=False)
            if hit is not None:
                return hit
            raise ValueError("Cannot resolve click target")

        item_id = args.get("item_id")
        title = args.get("title") if "title" in args else args.get("target")
        candidates = self.clickable_items
        matched_id, _ = match_click_target(
            str(title) if title is not None else None,
            str(item_id) if item_id is not None else None,
            candidates,
        )
        if matched_id and matched_id in self.by_id:
            return self.by_id[matched_id]

        if not self.strict_click:
            if item_id is not None and str(item_id) in self.by_id:
                return self.by_id[str(item_id)]
            if title:
                for p in self.layout.products:
                    if p.title == str(title):
                        return p
        raise ValueError("Cannot resolve click target")

    def _resolve_review(self, args: Mapping[str, Any]) -> ReviewEntry:
        alias = args.get("target") or args.get("alias")
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("Cannot resolve review target")
        visible = set(self.visible_review_aliases())
        for review in self.current_reviews:
            if review.alias == alias.strip() and review.alias in visible:
                return review
        raise ValueError("Cannot resolve review target")

    def _commit_rule_state(self, updated: Mapping[str, Any]) -> None:
        self._liked_items = set(updated.get("liked_items") or ())
        self._saved_items = set(updated.get("saved_items") or ())
        self._carted_items = set(updated.get("carted_items") or ())
        self._purchased_items = set(updated.get("purchased_items") or ())
        self._viewed_detail_items = set(updated.get("viewed_detail_items") or ())
        self._comments = {
            str(k): list(v) for k, v in (updated.get("comments") or {}).items()
        }
        if updated.get("subpage") == SUBPAGE_COMMENT_LIST and self._subpage == SUBPAGE_MAIN:
            self._main_scroll_y = self._detail_scroll_y
            self._subpage = SUBPAGE_COMMENT_LIST
        reserved = {
            "page",
            "scroll_y",
            "current_item_id",
            "subpage",
            "liked_items",
            "saved_items",
            "carted_items",
            "purchased_items",
            "viewed_detail_items",
            "comments",
            "detail_actions_taken",
        }
        for key, val in updated.items():
            if key not in reserved:
                self._custom_state[key] = val

    def step(self, action: Action) -> Transition:
        if self.session is None or self.layout is None or self.done:
            raise RuntimeError("Reset before stepping a new episode")

        canonical_name = normalize_action(action.name)
        normalized_action = Action(canonical_name, dict(action.arguments or {}))
        options = self._action_table()

        try:
            if canonical_name not in options:
                layer = "Feed" if self._page == "feed" else "Detail"
                raise ValueError(f"Action '{canonical_name}' is not available on {layer}")

            _, rule = options[canonical_name]
            if self._page == "feed":
                events, terminated, info = self._step_feed(normalized_action, rule)
            else:
                events, terminated, info = self._step_detail(normalized_action, rule)
        except ValueError as exc:
            reason = str(exc)
            if self.count_invalid_actions:
                self._step_count += 1
            truncated = bool(
                self.max_steps is not None and self._step_count >= self.max_steps
            )
            if truncated:
                self.done = True
            return Transition(
                observation=self.observe(),
                executed=None,
                events=(),
                reject_reason=reason,
                terminated=False,
                truncated=truncated,
                info={
                    "valid": False,
                    "screen_type": self._page,
                    "action": canonical_name,
                    "reason": reason,
                    "step_count": self._step_count,
                },
            )

        self._step_count += 1
        self._history.append(canonical_name)
        truncated = bool(
            self.max_steps is not None
            and self._step_count >= self.max_steps
            and not terminated
        )
        self.done = terminated or truncated
        info["step_count"] = self._step_count
        return Transition(
            observation=self.observe(),
            executed=normalized_action,
            events=tuple(events),
            reject_reason=None,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def _step_feed(
        self, action: Action, rule: Optional[ActionRule]
    ) -> Tuple[Tuple[Dict[str, Any], ...], bool, Dict[str, Any]]:
        assert self.layout is not None
        info: Dict[str, Any] = {
            "valid": True,
            "screen_type": "feed",
            "action": action.name,
        }
        if rule is not None:
            state = self._rule_state_snapshot()
            updated, raw_events = rule.apply(state, action)
            self._commit_rule_state(updated)
            return tuple(dict(e) for e in raw_events), False, info

        if action.name in FEED_SCROLL_ACTIONS:
            dist = self._resolve_scroll_distance(action.name, action.arguments)
            target = (
                min(self._scroll_y + dist, self.layout.max_scroll_y)
                if action.name == "scroll_down"
                else max(0, self._scroll_y - dist)
            )
            if (not self.logged_replay or self.evaluation_mode) and target == self._scroll_y:
                raise ValueError("Action is not available on Feed: scroll has no displacement")
            self._scroll_y = target
            self._logged_visible_items = None
            info["distance"] = dist
            return ({"type": action.name, "distance": dist, "scroll_y": target},), False, info

        if action.name == "click":
            item = self._resolve_click(action.arguments)
            clickable_ids = {p.item_id for p in self.clickable_items}
            if item.item_id not in clickable_ids and item.bbox:
                center = int(
                    float(item.bbox["y"])
                    + float(item.bbox.get("height", self.layout.default_card_height)) / 2
                )
                self._scroll_y = max(
                    0,
                    min(
                        int(center - self.layout.viewport_height // 2),
                        self.layout.max_scroll_y,
                    ),
                )
            self._logged_visible_items = None
            self._page = "detail"
            self._current_item = item
            self._reset_detail_view()
            info["clicked_item_id"] = item.item_id
            return (
                {
                    "type": "click",
                    "item_id": item.item_id,
                    "item_title": item.title,
                    "item_price": item.price,
                },
            ), False, info

        if action.name == "end":
            if action.arguments:
                raise ValueError("End accepts no arguments")
            info["termination_reason"] = "end"
            return ({"type": "end"},), True, info

        raise ValueError(f"Unsupported Feed action: {action.name}")

    def _step_detail(
        self, action: Action, rule: Optional[ActionRule]
    ) -> Tuple[Tuple[Dict[str, Any], ...], bool, Dict[str, Any]]:
        assert self._current_item is not None
        item = self._current_item
        item_id = item.item_id
        info: Dict[str, Any] = {
            "valid": True,
            "screen_type": "detail",
            "action": action.name,
            "current_item_id": item_id,
        }

        if action.name in ("open_reviews", "click_review"):
            self._params_open = False
        elif action.name != "view_params":
            if self._subpage != SUBPAGE_MAIN:
                self._subpage = SUBPAGE_MAIN
                self._detail_scroll_y = self._main_scroll_y
                info["implicit_return"] = True
            if self._params_open:
                self._params_open = False
                info["params_closed"] = True

        first_time = True
        terminated = False
        events: List[Dict[str, Any]] = []

        if rule is not None:
            state = self._rule_state_snapshot()
            updated, raw_events = rule.apply(state, action)
            self._commit_rule_state(updated)
            for ev in raw_events:
                enriched = dict(ev)
                enriched.setdefault("item_id", item_id)
                enriched.setdefault("item_title", item.title)
                if "first_time" in enriched:
                    first_time = bool(enriched["first_time"])
                events.append(enriched)
            if action.name == "add_to_cart":
                info["carted_item_id"] = item_id
            elif action.name == "purchase":
                info["bought_item_id"] = item_id
        elif action.name in DETAIL_SCROLL_ACTIONS:
            dist = self._resolve_scroll_distance(action.name, action.arguments)
            detail_layout = self.current_detail_layout()
            max_y = detail_layout.max_scroll_y if detail_layout else 0
            self._detail_scroll_y = (
                min(self._detail_scroll_y + dist, max_y)
                if action.name == "detail_scroll_down"
                else max(0, self._detail_scroll_y - dist)
            )
            first_time = False
            info["distance"] = dist
            events.append({"type": action.name, "item_id": item_id, "distance": dist})
        elif action.name == "swipe_image":
            if action.arguments:
                raise ValueError("swipe_image takes no arguments")
            self._hero_index += 1
            first_time = self._hero_index not in self._seen_hero_indices
            self._seen_hero_indices.add(self._hero_index)
            info["hero_index"] = self._hero_index
            events.append(
                {
                    "type": "swipe_image",
                    "item_id": item_id,
                    "hero_index": self._hero_index,
                    "first_time": first_time,
                }
            )
        elif action.name == "view_params":
            if action.arguments:
                raise ValueError("view_params takes no arguments")
            if self._subpage != SUBPAGE_MAIN:
                self._subpage = SUBPAGE_MAIN
                self._detail_scroll_y = self._main_scroll_y
                info["implicit_return"] = True
            first_time = not self._params_open
            self._params_open = True
            info["parameter_count"] = len(item.parameters)
            events.append(
                {
                    "type": "view_params",
                    "item_id": item_id,
                    "first_time": first_time,
                }
            )
        elif action.name == "click_review":
            review = self._resolve_review(action.arguments)
            if self._subpage == SUBPAGE_MAIN:
                self._main_scroll_y = self._detail_scroll_y
            self._subpage = SUBPAGE_COMMENT_LIST
            first_time = review.review_index not in self._seen_review_indices
            self._seen_review_indices.add(review.review_index)
            info["review_alias"] = review.alias
            info["review_index"] = review.review_index
            events.append(
                {
                    "type": "click_review",
                    "item_id": item_id,
                    "alias": review.alias,
                    "first_time": first_time,
                }
            )
        elif action.name == "back":
            if action.arguments:
                raise ValueError("back takes no arguments")
            self._page = "feed"
            self._current_item = None
            first_time = False
            events.append({"type": "back", "item_id": item_id, "scroll_y": self._scroll_y})
        elif action.name == "end":
            if action.arguments:
                raise ValueError("end takes no arguments")
            terminated = True
            first_time = False
            info["termination_reason"] = "end"
            events.append({"type": "end", "item_id": item_id})
        else:
            raise ValueError(f"Unsupported Detail action: {action.name}")

        self._detail_actions_taken.append(action.name)
        info["first_time"] = first_time
        info["new_content"] = first_time
        return tuple(events), terminated, info
