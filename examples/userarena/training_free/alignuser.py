"""AlignUSER text policy for native UserArena Replay and Rollout."""
from dataclasses import replace
import json
import os
import time
from types import SimpleNamespace

from recagent.backend import InferenceResult, OfflineVLLMBackend
from recagent.ipv_geometry import VIEWPORT_HEIGHT
from recagent.ipv_snapshot import visible_review_aliases

from .checkpoints import atomic
from .inputs import InputCapacityError
from .methods.sta.actions import action_to_json, json_to_prediction, parse_response
from .methods.sta.context import (
    build_action_candidates, build_prompt, build_system_prompt, evaluation_prompt, profile_block,
)
from .methods.sta.views import _format_observation, student_view


class AlignUserPolicy:
    def __init__(self, backend):
        self.backend = backend
        self.total_input_tokens = self.total_output_tokens = self.total_llm_calls = 0
        self.last_call_usage = (0, 0, 0)
        self.history = []

    def reset(self, session):
        self.history = []
        self.user_profile = profile_block({
            "user_info": session.user_info or {},
            "user_click_list": session.user_click_list or [],
            "user_buy_list": session.user_buy_list or [],
        })

    def _context(self, observation, titles, history):
        view = student_view(observation)
        self.observation = _format_observation(view)
        candidates = build_action_candidates(dict(
            screen_type=view.screen_type,
            scroll_viewport_height=view.scroll_viewport_height,
            available_actions=view.available_actions,
            click_targets=titles,
            comment_aliases=list(visible_review_aliases(view.snapshot)),
        ))
        prompt, images, _ = build_prompt(
            self.user_profile, history, self.observation, candidates, None,
            history_actions=10, history_images=0, allow_missing_images=True,
            system_instruction=build_system_prompt(False), describe_missing_image=False,
        )
        return prompt, images, candidates

    def predict(self, observation):
        if not self.user_profile:
            raise ValueError("AlignUSER requires a pre-session profile block")
        entries = [
            dict(ordinal=index, observation=entry["observation"], rationale=entry.get("rationale") or "（无）",
                 action_json=entry.get("action_json", entry.get("action")), image_key=None)
            for index, entry in enumerate(self.history, 1)
        ]
        titles = [item.item_title for item in observation.visible_items]
        prompt, images, _ = self._context(observation, titles, entries)
        if images or "<image>" in prompt:
            raise ValueError("Expected a text-only Rollout prompt")
        return self._predict(observation, prompt)

    def _predict(self, observation, prompt):
        started = time.monotonic()
        result = self.backend.generate_messages([{"role": "user", "content": prompt}])
        self.last_call_latency_ms = (time.monotonic() - started) * 1000
        self.last_call_usage = (result.input_tokens, result.output_tokens, 1)
        self.total_input_tokens += result.input_tokens
        self.total_output_tokens += result.output_tokens
        self.total_llm_calls += 1
        self.rationale, action = parse_response(result.text)
        prediction = json_to_prediction(action, observation.visible_items,
                                         ipv_viewport_height=observation.scroll_viewport_height or VIEWPORT_HEIGHT)
        if prediction is not None:
            prediction = replace(prediction, raw_output=result.text)
        return prediction, result.text

    def save_executed_action(self, action, info):
        payload = action_to_json(action.action, action.target_alias or action.target_title)
        if action.action in ("scroll_down", "scroll_up", "ipv_scroll_down", "ipv_scroll_up"):
            _, original = parse_response(action.raw_output or '')
            if original and 'distance' in original:
                payload['distance'] = original['distance']
        self.history.append(dict(observation=self.observation, action=payload, rationale=self.rationale or ''))

    def memory_snapshot(self):
        return {'history': self.history}


class AlignUserReplay(AlignUserPolicy):
    def predict(self, observation):
        titles = list(dict.fromkeys(item.item_title for item in observation.visible_items if item.item_title))
        prompt, images, candidates = self._context(observation, titles, self.history)
        if images or not candidates:
            raise ValueError("Invalid text replay input")
        return self._predict(observation, evaluation_prompt(prompt))

    def save_ground_truth(self, commit):
        gt = commit.ground_truth
        action = action_to_json(gt.action, gt.target_alias or gt.target_title,
                                distance=commit.scroll_distance)
        self.history.append(dict(ordinal=len(self.history) + 1,
                                 observation=self.observation or "（无文字观测）",
                                 action_json=action, rationale="", image_key=None))


class Backend:
    def __init__(self, args):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=args.model_path, max_model_len=args.max_model_len,
                       gpu_memory_utilization=args.gpu_memory_utilization,
                       tensor_parallel_size=1, trust_remote_code=True, seed=args.seed,
                       limit_mm_per_prompt={"image": 0, "video": 0})
        self.params = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)

    def generate_messages(self, messages):
        result = self.llm.chat(messages, sampling_params=self.params, use_tqdm=False,
                               chat_template_kwargs={"enable_thinking": False})[0]
        return InferenceResult(result.outputs[0].text, len(result.prompt_token_ids), len(result.outputs[0].token_ids))

    def close(self):
        OfflineVLLMBackend.close(self)


def sampling_for(phase):
    return {"replay": (0, 1.0), "rollout": (1, 0.95)}[phase]


def policy_for_phase(model, phase):
    if not model.is_dir():
        raise ValueError("Provide an existing AlignUSER checkpoint directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    temperature, top_p = sampling_for(phase)
    backend = Backend(SimpleNamespace(model_path=str(model), temperature=temperature,
                      top_p=top_p, max_model_len=32768, gpu_memory_utilization=.8,
                      max_tokens=512, seed=42))
    return (AlignUserReplay if phase == "replay" else AlignUserPolicy)(backend)


def encode_request(tokenizer, messages):
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise InputCapacityError("Expected one user turn")
    text = messages[0]["content"]
    if not isinstance(text, str) or "<image>" in text or "<|image_pad|>" in text:
        raise InputCapacityError("Expected text only")
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    count = len(tokenizer.encode(prompt, add_special_tokens=False))
    if count + 512 > 32768:
        raise InputCapacityError("Input and generation budget exceed 32K")
    return prompt, count


def verify_inputs(backend, model, destination, phase):
    from transformers import AutoTokenizer
    params = backend.params
    if (params.temperature, params.top_p) != sampling_for(phase) or params.max_tokens != 512:
        raise InputCapacityError("Unexpected native sampling parameters")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    generate = backend.generate_messages
    evidence = dict(context_limit=32768, max_output_tokens=512, images=0,
                    requests=0, max_input_tokens=0)

    def checked(messages):
        _, count = encode_request(tokenizer, messages)
        result = generate(messages)
        if result.input_tokens != count:
            raise InputCapacityError("Native vLLM and template token counts disagree")
        evidence["requests"] += 1
        evidence["max_input_tokens"] = max(count, evidence["max_input_tokens"])
        atomic(destination, json.dumps(evidence, sort_keys=True).encode())
        return result

    backend.generate_messages = checked
