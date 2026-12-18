"""RecVerse GUI baseline for OneUser's UserArena task."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from types import SimpleNamespace

from . import Action as RVAction, RecVerseAgent
from . import prompt_builder as prompts

from oneuser.environment.actions import (
    ACTION_LABELS,
    BENCHMARK_ACTIONS,
    BENCHMARK_DETAIL_ACTIONS,
    SCROLL_ACTIONS,
    normalize_action,
)
from oneuser.simulator.modular import ModularSimulator
from oneuser.training.roll_env import _observation
from oneuser.types import Action, Block, Decision, Message

DISPLAY = {"back": "return_to_home"}


class ArenaAction(RVAction):
    """Retain the extra fields of detail scrolls and individual review clicks."""

    @property
    def is_scroll(self):
        return self.type in SCROLL_ACTIONS

    def to_json(self):
        obj = super().to_json()
        if self.type == "click_review" and self.target is not None:
            obj["target"] = self.target
        return obj


def available_actions(specs):
    result = []
    for spec in specs:
        if spec.name not in BENCHMARK_ACTIONS:
            raise ValueError(f"Unsupported UserArena action: {spec.name}")
        if spec.name == "click_review":
            targets = spec.parameters.get("target")
            if not targets or not isinstance(targets, (list, tuple)):
                raise ValueError("Missing visible review aliases")
            result.extend(ArenaAction(spec.name, target=alias) for alias in targets)
        else:
            result.append(ArenaAction(DISPLAY.get(spec.name, spec.name)))
    return result


def _detail_instructions():
    lines = []
    for name in BENCHMARK_DETAIL_ACTIONS:
        if name == "end":
            continue
        payload = {"type": DISPLAY.get(name, name)}
        if name in SCROLL_ACTIONS:
            payload["distance"] = "positive integer in pixels"
        if name == "click_review":
            payload["target"] = "visible review alias, e.g. C1"
        lines.append(f"- {ACTION_LABELS[name]}: {json.dumps(payload)}")
    return "\n".join(lines)


def _pixels(point, size):
    return tuple(round(pos * dim / 1000) for pos, dim in zip(point, size, strict=True))


def _screenshot(observation):
    images = _observation((Message("user", observation.content),))["image"]
    if len(images) != 1:
        raise ValueError("RecVerse requires exactly one current GUI screenshot")
    return images[0]


class RecVerseCodec:
    def __init__(self):
        self.size = None

    def decode(self, raw_output: str):
        parsed = RecVerseAgent.parse(raw_output)
        a = parsed.action
        action = None
        if a is not None:
            name = normalize_action(a.type)
            args = {}
            if name == "click" and a.coordinate is not None:
                if self.size is None:
                    raise RuntimeError("No current screenshot for a coordinate click")
                x, y = _pixels(a.coordinate, self.size)
                args = {"x": x, "y": y}
            elif name in SCROLL_ACTIONS and a.distance is not None:
                args = {"distance": a.distance}
            elif name == "click_review" and a.target is not None:
                args = {"target": a.target}
            action = Action(name, args)
        return Decision(
            raw_output,
            action,
            parsed.mindset or "",
            {
                "episodic_memory": parsed.episodic_memory_write,
                "preference_memory": asdict(parsed.preference_write)
                if parsed.preference_write
                else None,
            },
        )


class RecVerseSimulator(ModularSimulator):
    """Inherit the OneUser generator/usage path. RecVerse owns all prompt and memory state."""

    def __init__(self, generator=None):
        self.generator = generator
        self.codec = RecVerseCodec()
        self.agent = RecVerseAgent(wm_capacity=3, pm_max=10)

    def reset(self, user, *, seed=0):
        self.user = user
        self.agent.reset()
        self.step = 0
        self.item = None
        self.codec.size = None
        if hasattr(self.generator, "reset"):
            self.generator.reset(seed=seed)

    def messages(self, observation, actions):
        screen = _screenshot(observation)
        self.codec.size = screen.size
        parts = prompts.build_user_message(
            turn_idx=self.step + 1,
            user_info=dict(self.user.attributes),
            user_click_list=list(self.user.click_history),
            user_buy_list=list(self.user.purchase_history),
            memory_content=self.agent.get_memory_interleaved(),
            screen_type=observation.page,
            detail_item=self.item if observation.page == "detail" else None,
            available_actions=available_actions(actions),
            obs_screenshot=screen,
            detail_actions=_detail_instructions(),
        )
        blocks = tuple(
            Block("text", x["text"])
            if x["type"] == "text"
            else Block("image", x["image_url"]["url"])
            for x in parts
        )
        return Message("system", (Block("text", prompts.SYSTEM_PROMPT),)), Message(
            "user", blocks
        )

    def act(self, observation, actions):
        if self.generator is None:
            raise RuntimeError("Supply a RecVerse generator for inference")
        return super().act(observation, actions)

    def observe(self, before, decision, result):
        parsed = self.agent.parse(decision.raw_output)
        executed = decision.action
        if executed is None:
            action = RVAction.end()
        else:
            name = executed.name
            action = ArenaAction(
                DISPLAY.get(name, name),
                target=executed.arguments.get("target"),
                distance=executed.arguments.get("distance"),
                coordinate=parsed.action.coordinate if parsed.action else None,
            )
        if result.executed and result.executed.name == "click":
            event = next((e for e in result.events if e["type"] == "click"), None)
            self.item = None
            if event is not None:
                self.item = SimpleNamespace(
                    item_title=event["item_title"], item_price=event["item_price"]
                )
        self.step += 1
        self.agent.update_memories(
            parsed=replace(parsed, action=action),
            action=action,
            step_count=self.step,
            obs_screenshot=_screenshot(before),
        )
        if (
            self.item is not None
            and result.executed
            and (action.is_click or action.is_product_page_intent)
        ):
            entry = self.agent.working_memory.buffer[-1]
            entry.item_title, entry.item_price = (
                self.item.item_title,
                self.item.item_price,
            )
        if result.observation.page == "feed":
            self.item = None
