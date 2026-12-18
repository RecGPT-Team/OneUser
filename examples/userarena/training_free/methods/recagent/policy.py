"""RecAgent policy for Feed and IPV actions."""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime
from typing import Callable, List, Optional, Tuple

from . import actions
from . import feed_geometry
from . import ipv_geometry
from .actions import ACTION_TOKENS, ActionPrediction, parse_prediction
from .backend import LLMBackend
from .data import FeedItem, Session
from .environment import Observation
from .ipv_snapshot import SUBPAGE_COMMENT_DETAIL, SUBPAGE_COMMENT_LIST, render_snapshot
from .memory import Embedder, MemoryConfig, ThreeTierMemory, VectorIndex


BUFFER_SIZE = 10
MAX_CONTEXT_TOKENS = 3500

ACTION_DESCRIPTIONS = {
    "scroll_down": "Scroll down to see more products", "scroll_up": "Scroll up to revisit products",
    "click": "Click a currently visible product", "end": "End this browsing session",
    "ipv_scroll_down": "Scroll down on the product detail page", "ipv_scroll_up": "Scroll up on the product detail page",
    "ipv_swipe_pic": "Swipe through product images", "ipv_click_pic": "Open a product image",
    "ipv_zoom_pic": "Zoom in on a product image", "ipv_click_param": "View product parameters",
    "ipv_enter_comment": "Open the review list", "ipv_click_comment": "View a review",
    "ipv_cart": "Add to cart",
    "ipv_buy": "Buy now", "back_home": "Return to the Feed home page",
}

IPV_SCROLL_ACTIONS = actions.IPV_SCROLL_ACTIONS
FEED_SCROLL_ACTIONS = actions.FEED_SCROLL_ACTIONS


def _top_category(value: object) -> str:
    return str(value or "").split("-")[0]


_IPV_PAGE_LABELS = {
    SUBPAGE_COMMENT_LIST: "IPV review list page",
    SUBPAGE_COMMENT_DETAIL: "IPV review detail page",
}


def _page_label(observation: Observation) -> str:
    if observation.screen_type == "feed":
        return "Feed page"
    subpage = observation.snapshot.subpage if observation.snapshot else None
    return _IPV_PAGE_LABELS.get(subpage, "IPV product detail page")


def map_profile(session: Session) -> dict:
    info = session.user_info
    traits = []
    if info.get("city"):
        traits.append("Lives in {}".format(info["city"]))
    brand = info.get("mobile_brand") or info.get("phone_brand")
    if brand:
        traits.append("Uses {}".format(brand))
    if (info.get("has_vehicle") or info.get("has_car")) not in (None, "N", "n", False):
        traits.append("Has a car")
    if (info.get("has_child") or info.get("has_baby")) not in (None, "N", "n", False):
        traits.append("Has children")

    categories: Counter = Counter()
    for item in session.user_buy_list:
        category = _top_category(item.get("cate") or item.get("item_cate"))
        if category:
            categories[category] += 3
    for item in session.user_click_list:
        category = _top_category(item.get("cate") or item.get("item_cate"))
        if category:
            categories[category] += 1
    interests = ", ".join(category for category, _ in categories.most_common(5)) or "General shopping"
    return {
        "name": "User_{}".format(session.visitor_id[:6]),
        "age": str(info.get("age", "Unknown")),
        "gender": str(info.get("gender", "Unknown")),
        "traits": ", ".join(traits) if traits else "Ordinary user",
        "status": "Browsing recommendations on the Taobao home page",
        "interest": interests,
        "feature": "A user who likes to browse and usually discovers products of interest in the recommendation feed",
        "watched_history": [
            str(item.get("item_title")) for item in session.user_buy_list[-BUFFER_SIZE:]
            if item.get("item_title")
        ],
        "heared_history": [
            str(item.get("item_title")) for item in session.user_click_list[-BUFFER_SIZE:]
            if item.get("item_title")
        ],
    }


class RecAgentPolicy:
    def __init__(
        self,
        backend: LLMBackend,
        memory_config: MemoryConfig,
        embedder_factory: Optional[Callable[[], Embedder]] = None,
        index_factory: Optional[Callable[[Embedder], VectorIndex]] = None,
    ) -> None:
        self.backend = backend
        self.memory_config = memory_config
        self.embedder_factory = embedder_factory
        self.index_factory = index_factory
        self._shared_embedder: Optional[Embedder] = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_llm_calls = 0
        self.last_call_usage = (0, 0, 0)
        self.last_call_latency_ms = 0.0
        self.last_decision_prompt = ""
        self.session: Optional[Session] = None
        self.memory: Optional[ThreeTierMemory] = None

    def _llm(self, prompt: str) -> str:
        result = self.backend.generate(prompt)
        self.total_llm_calls += 1
        self.total_input_tokens += result.input_tokens
        self.total_output_tokens += result.output_tokens
        return result.text

    def reset(self, session: Session) -> None:
        self.session = session
        self.last_decision_prompt = ""
        profile = map_profile(session)
        for key, value in profile.items():
            setattr(self, key, list(value) if isinstance(value, list) else value)
        if self._shared_embedder is None:
            if self.embedder_factory:
                self._shared_embedder = self.embedder_factory()
            else:
                from .memory import SentenceTransformerEmbedder

                self._shared_embedder = SentenceTransformerEmbedder(
                    self.memory_config.embedding_model,
                    **({"device": self.memory_config.embedding_device} if self.memory_config.embedding_device else {})
                )
        index = (
            self.index_factory(self._shared_embedder)
            if self.index_factory else None
        )
        self.memory = ThreeTierMemory(
            self._llm, self.memory_config, self._shared_embedder, index
        )

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return int(len(text) * 1.5)

    def _profile_summary(self, observation: str) -> str:
        result = self._llm(
            "Given the following observation about {0}: '{1}', briefly summarize the information from the user profile most relevant to this observation.\n"
            "User profile:\n"
            "Name: {0}, age: {2}, gender: {3}\n"
            "Traits: {4}\n"
            "Shopping interests: {5}\n"
            "Behavioral traits: {6}\n"
            "Status: {7}\n"
            "Avoid repeating the observation. Summarize in one sentence.\n"
            "Summary:"
            .format(self.name, observation, self.age, self.gender, self.traits,
                    self.interest, self.feature, self.status)
        ).strip()
        return "User: {} ({}, {}) Shopping interests: {}\n{}".format(
            self.name, self.age, self.gender, self.interest, result
        )

    def _generate_reaction(
        self, observation: str, suffix: str, capture_prompt: bool = False
    ) -> str:
        if self.memory is None:
            raise RuntimeError("policy.reset(session) must be called before predict")
        profile = self._profile_summary(observation)
        parts = [
            profile,
            "Current time: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M")),
            "Products {} recently viewed: {}".format(
                self.name, ", ".join(self.heared_history[-5:]) or "None"
            ),
            "Products {} recently purchased: {}".format(
                self.name, ", ".join(self.watched_history[-5:]) or "None"
            ),
        ]
        core = "\n".join(parts + ["Current observation: " + observation, "", suffix])
        budget = MAX_CONTEXT_TOKENS - self._estimate_tokens(core)
        recent = self.memory.recent(5)
        relevant = self.memory.retrieve(observation)
        if recent != "无":
            text = "Recent memories: " + recent
            text_tokens = self._estimate_tokens(text)
            if text_tokens <= budget:
                parts.append(text)
                budget -= text_tokens
            else:
                max_chars = int(budget / 1.5) - 10
                if max_chars > 20:
                    parts.append("Recent memories: " + recent[:max_chars] + "…")
                    budget = 0
        if relevant and budget > 50:
            text = "Relevant experiences: " + relevant
            text_tokens = self._estimate_tokens(text)
            if text_tokens <= budget:
                parts.append(text)
            else:
                max_chars = int(budget / 1.5) - 10
                if max_chars > 20:
                    parts.append("Relevant experiences: " + relevant[:max_chars] + "…")
        prompt = "\n".join(parts + ["Current observation: " + observation, "", suffix])
        if capture_prompt:
            self.last_decision_prompt = prompt
        return self._llm(prompt).strip()

    def predict(self, observation: Observation) -> Tuple[Optional[ActionPrediction], str]:
        before = (self.total_input_tokens, self.total_output_tokens, self.total_llm_calls)
        started = time.monotonic()
        natural_observation = self._format_observation(observation)
        options = []
        for index, action in enumerate(observation.available_actions, 1):
            if action == "click":
                options.append(
                    "({}) Click a product. Write [CLICK]:: Product title".format(index)
                )
            elif action in IPV_SCROLL_ACTIONS:
                viewport = observation.scroll_viewport_height or ipv_geometry.VIEWPORT_HEIGHT
                options.append(
                    "({}) {}. Write [{}]:: Scroll distance in pixels ({}-{}, at most one screen at a time)"
                    .format(
                        index, ACTION_DESCRIPTIONS[action], ACTION_TOKENS[action],
                        ipv_geometry.MIN_SCROLL_DISTANCE, viewport,
                    )
                )
            elif action in FEED_SCROLL_ACTIONS:
                options.append(
                    "({}) {}. Write [{}]:: Scroll distance in pixels ({}-{}, about {} pixels per screen)".format(
                        index, ACTION_DESCRIPTIONS[action], ACTION_TOKENS[action],
                        feed_geometry.MIN_SCROLL_DISTANCE,
                        feed_geometry.MAX_SCROLL_DISTANCE,
                        int(round(feed_geometry.VIEWPORT_HEIGHT)),
                    )
                )
            elif action == "ipv_click_comment":
                options.append(
                    "({}) {}. Write [{}]:: Review number (e.g. C1)".format(
                        index, ACTION_DESCRIPTIONS[action], ACTION_TOKENS[action]
                    )
                )
            else:
                options.append(
                    "({}) {}. Write [{}]".format(
                        index, ACTION_DESCRIPTIONS[action], ACTION_TOKENS[action]
                    )
                )
        visible = ""
        if observation.screen_type == "feed":
            visible = "\nCurrently clickable products:\n" + "\n".join(
                "- 「{}」".format(item.item_title) for item in observation.visible_items
            )
        if observation.screen_type == "feed":
            guidance = (
                "Please note:\n"
                "- If you see a product that interests you, click to take a look. Do not just keep scrolling down.\n"
                "- Refer to recent memories. Do not click the same product repeatedly or keep browsing products you have already seen.\n"
                "- Scroll down to see new products only when none of the current products interest you.\n"
                "- When you have browsed enough, write [END] to end this browsing session."
            )
        else:
            guidance = (
                "Please note:\n"
                "- Choose only from the legal actions above. The options depend on the actual content of the current page.\n"
                "- “What you have already done with this product” in the observation lists your previous actions. Do not repeat actions that have already taken effect (e.g. the product is already in your cart, the parameter drawer is open, or you have already read the review). Repeating them provides no new information.\n"
                "- Do not just keep scrolling through the product detail page. Based on what is visible on the current screen and your interests, choose whether to view parameters, read reviews, add to cart, buy, return to the Feed or end the session.\n"
                "- When viewing a review, write the review number listed in the observation, e.g. [CLICK_COMMENT]:: C1.\n"
                "- If you are not interested in the current product, return to the Feed. If you have browsed enough, write [END] to finish."
            )
        suffix = (
            "Current page: {page}\n"
            "{user} must choose one of the following legal actions:\n"
            "{options}{visible}\n"
            "\n"
            "{guidance}\n"
            "Output only one line in the specified format."
        ).format(
            page=_page_label(observation),
            user=self.name, options="\n".join(options), visible=visible,
            guidance=guidance,
        )
        raw = self._generate_reaction(
            natural_observation, suffix, capture_prompt=True
        )
        prediction = parse_prediction(
            raw,
            observation.available_actions,
            observation.visible_items,
            ipv_viewport_height=(
                observation.scroll_viewport_height or ipv_geometry.VIEWPORT_HEIGHT
            ),
        )
        self.last_call_usage = (
            self.total_input_tokens - before[0],
            self.total_output_tokens - before[1],
            self.total_llm_calls - before[2],
        )
        self.last_call_latency_ms = (time.monotonic() - started) * 1000.0
        return prediction, raw

    def save_executed_action(self, action: ActionPrediction, info: dict) -> None:
        item = self._item_from_info(info)
        if action.action in (
            "scroll_down", "scroll_up", "ipv_scroll_down", "ipv_scroll_up",
        ):
            return
        if action.action == "click" and item:
            self.save_observation(
                "{} clicked to view 「{}」 (¥{}, {})".format(
                    self.name, item.item_title, item.item_price, _top_category(item.item_cate)
                )
            )
            self.update_heared_history([item.item_title])
        elif action.action == "ipv_cart" and item:
            self.save_observation("{} added 「{}」 to the cart".format(self.name, item.item_title))
        elif action.action == "ipv_buy" and item:
            self.save_observation("{} purchased 「{}」".format(self.name, item.item_title))
            self.update_watched_history([item.item_title])
            self.generate_product_feeling(item)
        elif action.action == "back_home" and item:
            self.save_observation(
                "{} went back after browsing and was not interested enough in 「{}」".format(self.name, item.item_title)
            )
        elif action.action == "end":
            self.save_observation("{} ended this browsing session".format(self.name))
        elif item:
            description = ACTION_DESCRIPTIONS.get(action.action, action.action)
            self.save_observation(
                "{} took the following action on 「{}」: {}".format(self.name, item.item_title, description)
            )

    def generate_product_feeling(self, item: FeedItem) -> str:
        observation = "{} just purchased the product 「{}」 (¥{}, {}).".format(
            self.name, item.item_title, item.item_price, _top_category(item.item_cate)
        )
        result = self._generate_reaction(
            observation, "{}, how do you feel about this product? Answer in one sentence in the first person.".format(self.name)
        )
        feeling = result.split("。")[0] + "。" if "。" in result else result
        self.save_observation("{}'s impression: {}".format(self.name, feeling))
        return feeling

    def save_observation(self, text: str) -> None:
        if self.memory is None:
            raise RuntimeError("memory is not initialized")
        self.memory.add_observation(text)

    def update_watched_history(self, items: List[str]) -> None:
        self.watched_history.extend(items)
        self.watched_history = self.watched_history[-BUFFER_SIZE:]

    def update_heared_history(self, items: List[str]) -> None:
        self.heared_history.extend(items)
        self.heared_history = self.heared_history[-BUFFER_SIZE:]

    def _item_from_info(self, info: dict) -> Optional[FeedItem]:
        if self.session is None:
            return None
        return self.session.get_item(
            info.get("clicked_biz_id") or info.get("current_biz_id")
        )

    @staticmethod
    def _format_observation(observation: Observation) -> str:
        if observation.screen_type == "feed":
            lines = [
                "Taobao home page feed (step {}, scroll position {}/{}), currently visible products:".format(
                    observation.step_number, observation.scroll_position,
                    observation.max_scroll_y,
                )
            ]
            for index, item in enumerate(observation.visible_items, 1):
                lines.append(
                    "{}.「{}」¥{} ({})".format(
                        index, item.item_title, item.item_price, _top_category(item.item_cate)
                    )
                )
            return "\n".join(lines)
        if observation.snapshot is not None:
            return render_snapshot(observation.snapshot, observation.step_number)
        item = observation.current_item
        return "IPV product detail page (step {}):\nProduct: 「{}」".format(
            observation.step_number, item.item_title if item else ""
        )

    def memory_snapshot(self) -> dict:
        return self.memory.snapshot() if self.memory else {}
