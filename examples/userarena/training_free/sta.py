"""Run STA and OPTD on native pre-action views."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import json
import os
import time

from abagent.images import PublicRenderer
from recagent.ipv_geometry import VIEWPORT_HEIGHT
from recagent.backend import InferenceResult

from .alignuser import AlignUserPolicy
from .checkpoints import atomic
from .inputs import InputCapacityError, input_fingerprints
from .methods.sta.actions import action_to_json, json_to_prediction, parse_response
from .methods.sta.context import (
    build_generation_input, build_prompt, profile_block, render_prompt,
    system_prompt, vllm_output_usage,
)
from .methods.sta.views import action_candidates, observation_text, student_view


PIXELS = 200704
CONTEXT, RESERVED = 32768, 512


def get_current(renderer, observation, feed, index):
    if index is None:
        return renderer.render(observation), "initial_or_interactive"
    ref = (
        feed[index].gui_image
        if observation.screen_type == "feed"
        else observation.snapshot.screenshot_url
    )
    if ref:
        return renderer._get(ref), "logged"
    if observation.screen_type != "feed":
        raise ValueError("Missing current detail screenshot")
    return renderer.render(observation), "native_feed"


class STA(AlignUserPolicy):
    def __init__(self, backend, phase):
        self.backend, self.phase = backend, phase
        self.total_input_tokens = self.total_output_tokens = self.total_llm_calls = 0
        self.last_call_usage = (0, 0, 0)

    def reset(self, session):
        self.profile = profile_block(session.raw)
        self.renderer = PublicRenderer(session)
        self.feed = session.public.gt_trajectory if self.phase == "replay" else None
        self.history = deque(maxlen=10) if self.phase == "replay" else []
        self.ordinal = 0

    def save_ground_truth(self, commit):
        gt = commit.ground_truth
        self.history.append(
            dict(
                ordinal=self.ordinal,
                observation=self.text or "（无文字观测）",
                rationale="",
                image_key=str(self.ordinal),
                action_json=action_to_json(
                    gt.action, gt.target_alias or gt.target_title, distance=commit.scroll_distance
                ),
            )
        )

    def save_executed_action(self, action, info):
        super().save_executed_action(action, info)
        entry = self.history[-1]
        entry.update(
            ordinal=len(self.history), action_json=entry["action"],
            rationale=entry["rationale"] or "（无）", image_key=None,
        )

    def memory_snapshot(self):
        return {"history": list(self.history)}

    def predict_pre_action(self, pre):
        return self._request(pre.observation, pre.step_index)

    def predict(self, observation):
        return self._request(observation, None)

    def _request(self, obs, index):
        replay = self.phase == "replay"
        if replay != (index is not None):
            raise InputCapacityError("STA phase and state differ")
        self.last_call_usage = (0, 0, 0)
        self.ordinal = self.ordinal + 1 if replay else len(self.history) + 1
        obs = student_view(obs)
        self.text = observation_text(obs, None if replay else self.renderer)
        candidates = action_candidates(obs)
        if not candidates:
            raise ValueError("Empty STA action set")
        key = str(self.ordinal)
        prompt, keys, usage = build_prompt(
            self.profile,
            list(self.history),
            self.text,
            candidates,
            key,
            cutoff_len=CONTEXT,
            tokenizer=self.backend.tokenizer,
            history_actions=10,
            history_images=0,
            system_instruction=None if replay else system_prompt(),
        )
        if keys != [key] or prompt.count("<image>") != 1:
            raise InputCapacityError("Expected exactly one current STA image")
        image, source = get_current(self.renderer, obs, self.feed, index)
        if image is None:
            raise ValueError("Current screenshot unavailable")
        image = image.convert("RGB")
        if not replay:
            self.observation = self.text
            self.backend.current = (image, source, usage)
            return super()._predict(obs, prompt)
        inputs = dict(prompt=render_prompt(prompt), multi_modal_data=dict(image=[image]))
        start = time.monotonic()
        raw, n, m = self.backend.generate(inputs, source, usage)
        self.last_call_latency_ms = (time.monotonic() - start) * 1000
        self.last_call_usage = (n, m, 1)
        self.total_input_tokens += n
        self.total_output_tokens += m
        self.total_llm_calls += 1
        _, action = parse_response(raw)
        prediction = json_to_prediction(
            action,
            obs.visible_items,
            ipv_viewport_height=obs.scroll_viewport_height or VIEWPORT_HEIGHT,
        )
        if prediction is not None:
            prediction = replace(prediction, raw_output=raw)
        return prediction, raw


class VLLM:
    def __init__(self, model, phase):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.destination = None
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
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs={"min_pixels": PIXELS, "max_pixels": PIXELS},
            **({"seed": 42} if phase == "rollout" else {}),
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.params = (
            SamplingParams(
                temperature=0.0, max_tokens=RESERVED, top_p=1.0, stop=["<|im_end|>", "<|endoftext|>"]
            )
            if phase == "replay"
            else SamplingParams(temperature=1.0, top_p=0.95, max_tokens=RESERVED)
        )
        self.evidence = dict(
            phase=phase,
            requests=0,
            max_input_tokens=0,
            context_limit=CONTEXT,
            images=1,
            max_output_tokens=RESERVED,
            history_actions=10,
            history_images=0,
            sources={},
            max_dropped=0,
            image_pixels=PIXELS,
        )

    def generate_messages(self, messages):
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise InputCapacityError("Expected the native single user turn")
        image, source, usage = self.current
        request = build_generation_input(messages[0]["content"], [image], self.tokenizer)
        return InferenceResult(*self.generate(request, source, usage))

    def generate(self, request, source, history):
        images = request["multi_modal_data"]["image"]
        prompt = request["prompt"]
        if len(images) != 1 or prompt.count("<|image_pad|>") != 1:
            raise InputCapacityError("Unexpected image count")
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
            raise InputCapacityError("STA input check failed: " + type(exc).__name__) from exc
        if n + RESERVED > CONTEXT:
            raise InputCapacityError("STA context exceeded")
        e = self.evidence
        if not e["requests"]:
            e.update(
                **input_fingerprints(first_prompt=prompt.encode()),
                first_image_size=images[0].size,
                first_tokens=n,
            )
        e["requests"] += 1
        e["sources"][source] = e["sources"].get(source, 0) + 1
        e["max_dropped"] = max(e["max_dropped"], history["history_dropped_for_budget"])
        e["max_input_tokens"] = max(e["max_input_tokens"], n)
        if self.destination is not None:
            atomic(self.destination, json.dumps(e, sort_keys=True).encode())
        output = self.llm.generate([request], self.params, use_tqdm=False)[0]
        actual, produced = vllm_output_usage(output)
        if actual != n or produced > RESERVED:
            raise InputCapacityError("STA engine and processor disagree on token budget")
        return output.outputs[0].text, actual, produced

    def close(self):
        shutdown = getattr(self.llm.llm_engine, "shutdown", None)
        if callable(shutdown):
            shutdown()


def policy_for_phase(model, phase):
    return STA(VLLM(model, phase), phase)
