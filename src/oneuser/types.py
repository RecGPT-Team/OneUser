"""Canonical data structures shared across all layers of OneUser."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

Fields = Mapping[str, Any]
Modality = Literal["text", "gui", "multimodal"]


@dataclass(frozen=True)
class Block:
    kind: Literal["text", "image", "video", "audio"]
    value: str


Blocks = tuple[Block, ...]


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: Blocks


Messages = tuple[Message, ...]


@dataclass(frozen=True)
class UserContext:
    attributes: Fields = field(default_factory=dict)
    click_history: Sequence[Fields] = ()
    purchase_history: Sequence[Fields] = ()
    visitor_id: str = ""
    history_counts: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Item:
    item_id: str
    title: str
    price: Any = ""
    category: str = ""
    description: str = ""
    presentation: Literal["text", "image", "video", "audio"] = "image"
    bbox: Mapping[str, float] | None = None
    parameters: tuple[tuple[str, str], ...] = ()
    sku_options: tuple[tuple[str, str], ...] = ()
    reviews: tuple[str, ...] = ()
    poster: Path | str | None = None
    video: Path | str | None = None
    audio: Path | str | None = None
    detail_views: Mapping[str, Any] = field(default_factory=dict)


Product = Item


@dataclass(frozen=True)
class LoggedStep:
    screen: Literal["feed", "detail"]
    action: str
    target_item_id: str | None = None
    target_title: str = ""
    visible_item_ids: tuple[str, ...] = ()
    review_index: int | None = None
    scroll_y: float | None = None
    scroll_distance: float | None = None
    gui_image: str | tuple[str, ...] = ""
    detail_ui_state: Fields = field(default_factory=dict)
    sku_options: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SessionData:
    session_id: str
    dataset: str = "catalog"
    user: UserContext = field(default_factory=UserContext)
    products: tuple[Item, ...] = ()
    feed_layout: str = "double_column"
    feed_geometry: Fields = field(default_factory=dict)
    initial_state: Fields = field(default_factory=dict)
    ground_truth: tuple[LoggedStep, ...] = ()
    termination_reason: str = ""
    dropped_steps: Mapping[str, int] = field(default_factory=dict)
    structural_defects: Mapping[str, int] = field(default_factory=dict)
    image_root: Path | None = None

    @property
    def items(self) -> tuple[Item, ...]:
        return self.products

    def get_item(self, item_id: str | None) -> Item | None:
        if not item_id:
            return None
        target = str(item_id)
        for item in self.products:
            if item.item_id == target:
                return item
        return None

    get_product = get_item


@dataclass(frozen=True)
class Observation:
    page: Literal["feed", "detail"]
    content: Blocks
    step: int = 0
    state: Fields = field(default_factory=dict)

    def simulator_view(self, modality: str) -> "Observation":
        if modality != "gui":
            return self
        filtered = {
            k: v
            for k, v in self.state.items()
            if k not in ("visible_item_ids", "current_item_id", "clickable_item_ids")
        }
        return replace(self, state=filtered)


@dataclass(frozen=True)
class ActionSpec:
    name: str
    parameters: Fields = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class Action:
    name: str
    arguments: Fields = field(default_factory=dict)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> "Usage":
        payload = payload or {}
        return cls(
            input_tokens=int(payload.get("input_tokens") or 0),
            output_tokens=int(payload.get("output_tokens") or 0),
            llm_calls=int(payload.get("llm_calls") or 0),
            latency_ms=payload.get("latency_ms"),
        )


@dataclass(frozen=True)
class Decision:
    raw_output: str
    action: Action | None
    thought: str = ""
    memory_write: Fields | None = None
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True)
class Transition:
    observation: Observation
    executed: Action | None
    events: tuple[Fields, ...]
    reject_reason: str | None
    terminated: bool
    truncated: bool
    info: Fields = field(default_factory=dict)

    def simulator_view(self, modality: str) -> "Transition":
        if modality != "gui":
            return self
        events = tuple(
            {k: v for k, v in event.items() if k != "item_id"}
            for event in self.events
        )
        info = {
            k: v
            for k, v in self.info.items()
            if not k.endswith("item_id")
        }
        return replace(
            self,
            observation=self.observation.simulator_view(modality),
            events=events,
            info=info,
        )
