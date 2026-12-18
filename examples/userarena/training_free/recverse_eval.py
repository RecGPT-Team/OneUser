"""Run RecVerse through the native UserArena Replay and Rollout runners."""
from __future__ import annotations

import base64
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Optional, Sequence

from PIL import Image

from oneuser.environment import FeedLayout
from oneuser.environment.actions import normalize_action
from oneuser.environment.renderers import png_data_url
from oneuser.types import ActionSpec, Block, Decision, Message
from recagent.actions import ActionPrediction

from .checkpoints import atomic
from .inputs import InputCapacityError
from .methods.recverse.simulator import RecVerseSimulator
from .pages import _POLICY_NAMES, _to_action

PIXELS = 200704
CONTEXT, RESERVED = 32768, 512
MAX_IMAGES = 4


def _messages_to_hf_and_images(messages: Sequence[Message]) -> tuple[list[dict], list[Image.Image]]:
    hf_msgs: list[dict] = []
    pil_images: list[Image.Image] = []
    for msg in messages:
        if len(msg.content) == 1 and msg.content[0].kind == "text" and msg.role == "system":
            hf_msgs.append({"role": msg.role, "content": msg.content[0].value})
            continue
        parts: list[dict] = []
        for block in msg.content:
            if block.kind == "text":
                parts.append({"type": "text", "text": block.value})
            elif block.kind == "image":
                if not block.value.startswith("data:image/"):
                    raise InputCapacityError("Expected data:image/* GUI screenshot in RecVerse prompt")
                payload = base64.b64decode(block.value.split(",", 1)[1], validate=True)
                with Image.open(io.BytesIO(payload)) as opened:
                    pil_images.append(opened.convert("RGB"))
                parts.append({"type": "image"})
            else:
                raise InputCapacityError(f"Unsupported RecVerse block kind: {block.kind}")
        hf_msgs.append({"role": msg.role, "content": parts})
    return hf_msgs, pil_images


def _action_specs_from_view(observation) -> list[ActionSpec]:
    specs: list[ActionSpec] = []
    for raw_name in observation.available_actions:
        canon = normalize_action(raw_name)
        params = {}
        if canon == "click_review":
            params["target"] = list(observation.review_aliases)
        specs.append(ActionSpec(canon, params))
    return specs


def action_to_prediction(decision: Decision, feed_layout: FeedLayout, native_obs, raw: str):
    """Map a decoded RecVerse Decision onto training_free's ActionPrediction contract."""
    act = decision.action
    if act is None:
        return None
    name = normalize_action(act.name)
    if name not in _POLICY_NAMES:
        return None
    policy_name = _POLICY_NAMES[name]
    args = act.arguments or {}
    if name == "click":
        x, y = args.get("x"), args.get("y")
        if (
            type(x) is int
            and type(y) is int
            and native_obs.page == "feed"
            and feed_layout is not None
        ):
            hit = feed_layout.hit_test(x, y, native_obs.state["feed_scroll_y"], normalized=False)
            if hit is not None:
                return ActionPrediction(
                    "click",
                    target_biz_id=hit.item_id,
                    target_title=hit.title,
                    raw_output=raw,
                )
        return ActionPrediction("click", raw_output=raw)
    if name == "click_review":
        return ActionPrediction(policy_name, target_alias=args.get("target"), raw_output=raw)
    if args.get("distance") is not None:
        return ActionPrediction(policy_name, distance=args.get("distance"), raw_output=raw)
    return ActionPrediction(policy_name, raw_output=raw)


class RecVersePolicy:
    """Adapter driving RecVerseSimulator through TeacherForcedReplayRunner and RolloutRunner."""

    def __init__(self, backend, phase: str) -> None:
        self.backend = backend
        self.phase = phase
        self.sim = RecVerseSimulator()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_llm_calls = 0
        self.last_call_usage = (0, 0, 0)
        self.last_call_latency_ms = 0.0
        self.session = None
        self.feed_layout: Optional[FeedLayout] = None
        self._last_gui_obs = None
        self._last_decision: Optional[Decision] = None
        self._last_screen_type = "feed"

    def reset(self, session) -> None:
        self.session = session
        native = session.native
        self.feed_layout = FeedLayout(
            native.feed_layout,
            native.products,
            geometry_meta=native.feed_geometry,
        )
        self.sim.reset(native.user, seed=42)
        self._last_gui_obs = None
        self._last_decision = None
        self._last_screen_type = "feed"

    def predict_pre_action(self, pre):
        return self._predict_view(pre.observation)

    def predict(self, observation):
        return self._predict_view(observation)

    def _predict_view(self, observation):
        self.last_call_usage = (0, 0, 0)
        native_obs = observation.public_observation.native
        screen = self.session.renderer.render(observation.public_observation).convert("RGB")
        gui_obs = replace(native_obs, content=(Block("image", png_data_url(screen)),))
        specs = _action_specs_from_view(observation)
        messages = self.sim.messages(gui_obs, specs)

        start = time.monotonic()
        raw, in_tok, out_tok = self.backend.generate_messages(messages)
        self.last_call_latency_ms = (time.monotonic() - start) * 1000.0
        self.last_call_usage = (in_tok, out_tok, 1)
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        self.total_llm_calls += 1

        decision = self.sim.codec.decode(raw)
        self._last_gui_obs = gui_obs
        self._last_decision = decision
        self._last_screen_type = observation.screen_type
        prediction = action_to_prediction(decision, self.feed_layout, native_obs, raw)
        return prediction, raw

    def _commit_to_memory(self, executed_action, decision: Decision, clicked_item_id: Optional[str]) -> None:
        if self._last_gui_obs is None or executed_action is None:
            return
        events = []
        if executed_action.name == "click" and clicked_item_id:
            prod = self.session.native.get_product(str(clicked_item_id))
            events.append(
                {
                    "type": "click",
                    "item_id": str(clicked_item_id),
                    "item_title": prod.title if prod else "",
                    "item_price": prod.price if prod else "",
                }
            )
        if executed_action.name == "back":
            next_page = "feed"
        elif executed_action.name == "click" or self._last_screen_type == "ipv":
            next_page = "detail"
        else:
            next_page = "feed"
        transition_view = SimpleNamespace(
            executed=executed_action,
            events=tuple(events),
            observation=SimpleNamespace(page=next_page),
        )
        self.sim.observe(self._last_gui_obs, decision, transition_view)

    def save_ground_truth(self, commit) -> None:
        gt = commit.ground_truth
        if gt is None:
            return
        native_gt = _to_action(gt)
        clicked_id = gt.target_biz_id
        if native_gt.name == "click" and not clicked_id and commit.result is not None:
            clicked_id = commit.result.info.get("clicked_biz_id")
        self._commit_to_memory(native_gt, Decision(raw_output="", action=native_gt), clicked_id)

    def save_executed_action(self, prediction, info) -> None:
        native_exec = _to_action(prediction)
        decision = self._last_decision
        if decision is None:
            decision = Decision(raw_output=prediction.raw_output or "", action=native_exec)
        else:
            decision = replace(decision, action=native_exec)
        clicked_id = (info or {}).get("clicked_biz_id") or prediction.target_biz_id
        self._commit_to_memory(native_exec, decision, clicked_id)

    def memory_snapshot(self) -> dict:
        wm = getattr(self.sim.agent, "working_memory", None)
        em = getattr(self.sim.agent, "episodic_memory", None)
        pm = getattr(self.sim.agent, "preference_memory", None)
        return {
            "step": self.sim.step,
            "working_memory_len": len(getattr(wm, "buffer", ())),
            "episodic_memory_len": len(getattr(em, "entries", getattr(em, "memories", ()))),
            "preference_memory_len": len(getattr(pm, "preferences", getattr(pm, "entries", ()))),
        }


class RecVerseVLLM:
    def __init__(self, model: Path, phase: str) -> None:
        model = Path(model).resolve(strict=True)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.destination: Optional[Path] = None
        self.processor = AutoProcessor.from_pretrained(
            str(model),
            local_files_only=True,
            min_pixels=PIXELS,
            max_pixels=PIXELS,
            trust_remote_code=False,
        )
        self.llm = LLM(
            model=str(model),
            tensor_parallel_size=1,
            max_model_len=CONTEXT,
            max_num_seqs=1,
            gpu_memory_utilization=0.8,
            trust_remote_code=True,
            limit_mm_per_prompt={"image": MAX_IMAGES},
            mm_processor_kwargs={"min_pixels": PIXELS, "max_pixels": PIXELS},
            **({"seed": 42} if phase == "rollout" else {}),
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.params = (
            SamplingParams(
                temperature=0.0,
                max_tokens=RESERVED,
                top_p=1.0,
                stop=["<|im_end|>", "<|endoftext|>"],
            )
            if phase == "replay"
            else SamplingParams(
                temperature=1.0,
                top_p=0.95,
                max_tokens=RESERVED,
            )
        )
        self.evidence = {
            "phase": phase,
            "requests": 0,
            "max_input_tokens": 0,
            "max_images_seen": 0,
            "context_limit": CONTEXT,
            "max_images_limit": MAX_IMAGES,
            "max_output_tokens": RESERVED,
            "image_pixels": PIXELS,
        }

    def generate_messages(self, messages: Sequence[Message]) -> tuple[str, int, int]:
        hf_msgs, images = _messages_to_hf_and_images(messages)
        if not 1 <= len(images) <= MAX_IMAGES:
            raise InputCapacityError(f"Expected 1..{MAX_IMAGES} RecVerse GUI images, got {len(images)}")
        prompt = self.processor.apply_chat_template(
            hf_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        try:
            encoded = self.processor(
                text=[prompt],
                images=images,
                return_tensors="pt",
                min_pixels=PIXELS,
                max_pixels=PIXELS,
            )
            n = int(encoded.input_ids.shape[-1])
        except Exception as exc:
            raise InputCapacityError("RecVerse input check failed: " + type(exc).__name__) from exc
        if n + RESERVED > CONTEXT:
            raise InputCapacityError("RecVerse context exceeded 32K")

        e = self.evidence
        if not e["requests"]:
            e.update(
                first_image_size=images[0].size,
                first_tokens=n,
            )
        e["requests"] += 1
        e["max_input_tokens"] = max(e["max_input_tokens"], n)
        e["max_images_seen"] = max(e["max_images_seen"], len(images))
        if self.destination is not None:
            atomic(self.destination, json.dumps(e, sort_keys=True).encode())

        request = {"prompt": prompt, "multi_modal_data": {"image": images}}
        output = self.llm.generate([request], self.params, use_tqdm=False)[0]
        actual = len(output.prompt_token_ids)
        produced = len(output.outputs[0].token_ids)
        if actual != n or produced > RESERVED:
            raise InputCapacityError("RecVerse engine and processor disagree on token budget")
        return output.outputs[0].text, actual, produced

    def close(self) -> None:
        shutdown = getattr(self.llm.llm_engine, "shutdown", None)
        if callable(shutdown):
            shutdown()


def policy_for_phase(model: Path, phase: str) -> RecVersePolicy:
    return RecVersePolicy(RecVerseVLLM(model, phase), phase)
