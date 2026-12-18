"""OneUser state transitions, with the original policies' page and action types."""
from copy import deepcopy
from types import SimpleNamespace

from oneuser.datasets.bbox_logs import load_bbox_session
from oneuser.environment import InteractiveEnvironment
from oneuser.environment.actions import normalize_action
from oneuser.environment.renderers import ObservationRenderer, SUBPAGE_MAIN
from oneuser.runtime.replay import ReplayCursor
from oneuser.types import Action
from simulator.data import Session as PublicSession

from recagent.actions import ACTION_DEPTH, ACTIONS, ActionPrediction
from recagent.ipv_snapshot import PageSnapshot, ReviewEntry, render_visible_block


_POLICY_NAMES = {normalize_action(name): name for name in ACTIONS}


def item_view(item):
    return SimpleNamespace(**vars(item), biz_id=item.item_id) if item is not None else None


def visible_reviews(observation):
    return observation.review_aliases


def _to_action(prediction):
    args = {}
    if prediction.target_biz_id:
        args["item_id"] = prediction.target_biz_id
    if prediction.target_title:
        args["title"] = prediction.target_title
    if prediction.target_alias:
        args["target"] = prediction.target_alias
    if prediction.distance is not None:
        args["distance"] = prediction.distance
    return Action(normalize_action(prediction.action), args)


class NativeRenderer:
    """Use the same OneUser renderer for geometry and the live GUI."""

    def __init__(self, store, session):
        self.store = store
        self.session = session
        self.renderer = ObservationRenderer(image_store=store)

    def page_layout(self, item_id):
        return self.renderer.measure_detail_layout(self.session.get_item(item_id))

    def render(self, view):
        obs = view.native
        snap = view.snapshot
        return self.renderer.render_logged_image(
            page=obs.page, feed_geometry=self.session.feed_geometry,
            scroll_y=obs.state["feed_scroll_y"],
            current_item=self.session.get_item(obs.state["current_item_id"]),
            subpage=obs.state["subpage"], detail_scroll_y=obs.state["scroll_y"],
            params_open=bool(snap and snap.params_open), sku_open=bool(snap and snap.sku_open),
        )


def _snapshot(env, obs, source_index):
    item = env.current_item
    if item is None:
        return None
    layout = env.current_detail_layout()
    reviews = tuple(ReviewEntry(r.alias, "", "", r.content) for r in env.current_reviews)
    parts = dict(price=item.price, parameters=item.parameters, sku=env._sku_options,
                 hero_index=env._hero_index, reviews=reviews)
    blocks = ()
    if layout and obs.state["subpage"] == SUBPAGE_MAIN:
        blocks = tuple(v for block in layout.visible_blocks(obs.state["scroll_y"])
                       if (v := render_visible_block(block, parts)) is not None)
    activity = env.item_activity()
    return PageSnapshot(
        biz_id=item.item_id, title=item.title, source_step_index=source_index,
        source_action="", screenshot_url=env._step_gui_image,
        price=item.price, category=item.category, subpage=obs.state["subpage"],
        scroll_y=obs.state["scroll_y"], total_height=layout.total_height if layout else 0,
        viewport_height=obs.state["viewport_height"], visible=blocks,
        hero_index=env._hero_index, params_open=env._params_open, parameters=item.parameters,
        sku_open=env._sku_open, sku_options=env._sku_options, reviews=reviews,
        selected_cta="buy" if activity["purchased"] else "cart" if activity["carted"] else "",
        action_history=tuple((_POLICY_NAMES[k], v) for k, v in env._detail_action_counts()),
    )


def observation_view(session, env, obs, source_index=None):
    names = tuple(_POLICY_NAMES[a.name] for a in env.available_actions())
    ids = obs.state["visible_item_ids"]
    snapshot = _snapshot(env, obs, source_index)
    return SimpleNamespace(
        screen_type="feed" if obs.page == "feed" else "ipv", step_number=obs.step,
        available_actions=names, visible_items=[session.get_item(k) for k in ids],
        current_item=session.get_item(obs.state["current_item_id"]),
        scroll_position=obs.state["scroll_y"], max_scroll_y=obs.state["max_scroll_y"],
        scroll_viewport_height=obs.state["viewport_height"],
        review_aliases=env.visible_review_aliases() if obs.page == "detail" else (),
        snapshot=snapshot, public_observation=SimpleNamespace(native=obs, snapshot=snapshot),
    )


def result_view(result, observation=None):
    if result is None:
        return None
    info = dict(result.info)
    for prefix in ("clicked", "current", "bought", "carted"):
        key = prefix + "_item_id"
        if key in info:
            info[prefix + "_biz_id"] = info[key]
    return SimpleNamespace(observation=observation, info=info, terminated=result.terminated,
                           truncated=result.truncated, reward=info.get("reward"))


class Session:
    def __init__(self, raw, store):
        self.raw = raw
        self.public = PublicSession.from_raw(raw)
        self.native = load_bbox_session(raw, image_root=store.root)
        if (self.native.session_id != self.public.session_id
                or len(self.native.ground_truth) != len(self.public.gt_trajectory)):
            raise ValueError("Public frames and OneUser steps are not aligned")
        self.renderer = NativeRenderer(store, self.native)
        self.feed_items = [item_view(i) for i in self.public.feed_items]
        self.gt_trajectory = [SimpleNamespace(**vars(s), biz_id=s.item_id, clicked_biz_id=s.clicked_item_id)
                              for s in self.public.gt_trajectory]
        self.trajectory = self.public.trajectory
        self.bbox_coverage = (sum(i.bbox is not None for i in self.feed_items) / len(self.feed_items)
                              if self.feed_items else 0.0)
        self.simple_rollout_ready = any(i.item_title for i in self.feed_items)
        self.rollout_ready = any(i.bbox and i.item_title for i in self.feed_items)
        self.term_type = "no_click"
        if any(s.action == "click" for s in self.gt_trajectory):
            best = 0
            self.term_type = "click_only"
            for s in self.gt_trajectory:
                depth = ACTION_DEPTH.get(s.action, -1)
                if depth >= 1 and depth >= best:
                    best, self.term_type = depth, s.action

    def __getattr__(self, key):
        return getattr(self.public, key)

    def get_item(self, item_id):
        return item_view(self.public.get_item(item_id))


class RolloutEnvironment:
    def __init__(self, session, *, max_steps, strict_click, **kwargs):
        self.session = session
        self.env = InteractiveEnvironment(
            max_steps=max_steps, strict_click=strict_click, evaluation_mode=True,
            image_store=session.renderer.store, layout_manifest=kwargs.get("layout_manifest"),
            count_invalid_actions=kwargs["count_invalid_actions"],
        )
        self.feed_layout = "bbox"

    def reset(self):
        obs = self.env.reset(self.session.native)
        return observation_view(self.session, self.env, obs), {}

    def step(self, action):
        result = self.env.step(_to_action(action))
        return result_view(result, observation_view(self.session, self.env, result.observation))

    def validate_action(self, action):
        memo = {id(self.env.session): self.env.session,
                id(self.env.renderer): self.env.renderer}
        result = deepcopy(self.env, memo).step(_to_action(action))
        return SimpleNamespace(valid=result.executed is not None,
                               reason=result.reject_reason or "",
                               resolved_biz_id=result.info.get("clicked_item_id"),
                               resolved_alias=next((e["alias"] for e in result.events if "alias" in e), None),
                               resolved_rate_id=None)


class LoggedReplayCursor:
    def __init__(self, session, *, max_steps, layout_manifest=None):
        self.session = session
        self.cursor = ReplayCursor(session.native, max_steps=max_steps,
                                   image_store=session.renderer.store,
                                   layout_manifest=layout_manifest)
        self.source_index = None

    @property
    def discards(self):
        return self.cursor.discards

    def next_pre_action(self):
        pre = self.cursor.next_pre_action()
        if pre is None:
            return None
        if pre.observation.page == "feed":
            self.source_index = None
        elif self.session.native.ground_truth[pre.step_index].gui_image:
            self.source_index = pre.step_index
        obs = observation_view(self.session, self.cursor.env, pre.observation, self.source_index)
        if (tuple(map(normalize_action, obs.available_actions)) != pre.available_actions
                or tuple(x.biz_id for x in obs.visible_items) != pre.visible_item_ids
                or tuple(obs.review_aliases) != pre.review_aliases):
            raise ValueError("Observation differs from OneUser pre-action state")
        return SimpleNamespace(**{**vars(pre), "observation": obs,
                                  "available_actions": obs.available_actions},
                               visible_biz_ids=pre.visible_item_ids,
                               observation_source_step_index=self.source_index)

    def commit_ground_truth(self):
        commit = self.cursor.commit_ground_truth()
        action = commit.ground_truth
        gt = None if action is None else ActionPrediction(
            _POLICY_NAMES[action.name], target_biz_id=action.arguments.get("item_id"),
            target_title=commit.ground_truth_title or None,
            target_alias=commit.ground_truth_alias, distance=action.arguments.get("distance"),
        )
        return SimpleNamespace(**{**vars(commit), "ground_truth": gt, "result": result_view(commit.result)},
                               review_match_method="review_index" if commit.ground_truth_alias else None)
