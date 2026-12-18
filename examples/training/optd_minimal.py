"""Minimal single-process OPTD training on paired real states (paper configuration)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from PIL import Image

from oneuser.training.opd.adapter import (
    OPDTrainerAdapter,
    PreparedInput,
    TorchBackend,
    TrainingState,
)
from oneuser.training.opd.objectives import TrustRegionOPD, action_class_weights

VISION_PREFIX = "model.visual"
ANCHOR_TYPES = (
    "preference",
    "concern",
    "information_need",
    "comparison_criterion",
    "rejection_signal",
    "decision_state",
    "commitment_signal",
)
INTENT_HEADER = "# 用户意图提示（仅供教师参考，不是当前动作答案）\n"
TURN_TRANSITION = "以下是学生当前实际观测与历史；请依据用户意图评估学生的当前续写。"
_IGNORED_PROCESSOR_KEYS = {"input_ids", "attention_mask", "position_ids", "prompt", "rope_deltas", "token_type_ids"}


def load_json_records(path):
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        records = json.loads(stripped)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not records:
        raise ValueError("data file must contain at least one record")
    return records


def reservoir(records, rng, limit=8):
    pools, seen = {}, {}
    for row in records:
        sid = str(row.get("session_id", ""))
        if not sid:
            raise ValueError("record requires a session_id")
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str):
            raise ValueError("record requires paired prompt/response text")
        label = json.loads(row["response"])
        if not isinstance(label, dict) or "action" not in label:
            raise ValueError("response must preserve the SFT action schema")
        if not isinstance(row.get("image"), list) or row["prompt"].count("<image>") != len(row["image"]):
            raise ValueError("image order/count does not match prompt")
        if len(row["image"]) > 6:
            raise ValueError("record exceeds the six-image budget")
        pool = pools.setdefault(sid, [])
        seen[sid] = seen.get(sid, 0) + 1
        if limit is None or len(pool) < limit:
            pool.append(row)
        else:
            slot = rng.randrange(seen[sid])
            if slot < limit:
                pool[slot] = row
    if not pools:
        raise ValueError("empty training source")
    return pools


def action_type(row):
    action = json.loads(row["response"]).get("action")
    if not isinstance(action, dict) or not isinstance(action.get("type"), str) or not action["type"].strip():
        raise ValueError("class-balanced GT requires a typed action label")
    return action["type"].strip().lower()


def sampling_class_frequencies(pools):
    frequencies = {}
    for pool in pools.values():
        for row in pool:
            label = action_type(row)
            frequencies[label] = frequencies.get(label, 0.0) + 1.0 / (len(pools) * len(pool))
    return frequencies


def load_anchor_hints(path):
    hints = {}
    for record in load_json_records(path):
        if not isinstance(record, dict) or set(record) != {"schema_version", "session_id", "intent_anchors"}:
            raise ValueError("anchor record must contain only schema_version, session_id, intent_anchors")
        if record["schema_version"] != 2:
            raise ValueError(f"unsupported anchor schema version: {record['schema_version']!r}")
        sid = record["session_id"]
        if not isinstance(sid, str) or not sid or sid != sid.strip():
            raise ValueError("anchor session_id must be a non-empty stripped string")
        entries = record["intent_anchors"]
        if not isinstance(entries, list) or not 3 <= len(entries) <= 8:
            raise ValueError("anchors must contain between 3 and 8 entries")
        hint = []
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"type", "content", "confidence", "evidence_steps"}:
                raise ValueError("anchor fields do not match schema")
            if entry["type"] not in ANCHOR_TYPES:
                raise ValueError("anchor type is not in the allowed taxonomy")
            content = entry["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("anchor content must be non-empty text")
            content = " ".join(content.split())
            if not any(character.isalnum() for character in content):
                raise ValueError("anchor content contains no meaningful text")
            confidence = entry["confidence"]
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise ValueError("anchor confidence must be a number")
            confidence = float(confidence)
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("anchor confidence must be finite and in [0, 1]")
            steps = entry["evidence_steps"]
            if (
                not isinstance(steps, list)
                or not steps
                or any(isinstance(step, bool) or not isinstance(step, int) or step < 1 for step in steps)
                or len(set(steps)) != len(steps)
                or steps != sorted(steps)
            ):
                raise ValueError("evidence_steps must be unique ascending positive integers")
            hint.append({"type": entry["type"], "content": content, "confidence": confidence})
        if sid in hints:
            raise ValueError(f"duplicate anchor session_id: {sid}")
        hints[sid] = hint
    return hints


def multimodal_content(text):
    content = []
    parts = text.split("<image>")
    for index, part in enumerate(parts):
        if index:
            content.append({"type": "image"})
        if part:
            content.append({"type": "text", "text": part})
    return content, len(parts) - 1


def load_images(paths, image_root):
    images = []
    for path in paths:
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = Path(image_root) / resolved
        with Image.open(resolved) as image:
            images.append(image.convert("RGB"))
    return images


def _processor_context(processor, text, images):
    kwargs = {"text": text, "return_tensors": "pt"}
    if images:
        kwargs["images"] = images
    encoded = processor(**kwargs)
    input_ids = torch.as_tensor(encoded["input_ids"])
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("processor input_ids must have shape [1, T]")
    if "attention_mask" in encoded:
        attention_mask = torch.as_tensor(encoded["attention_mask"])
        prompt_ids = input_ids[0, attention_mask[0].bool()]
    else:
        prompt_ids = input_ids[0]
    context = {"input_ids": prompt_ids}
    context.update({key: value for key, value in encoded.items() if key not in _IGNORED_PROCESSOR_KEYS})
    return context


def encode_row(row, processor, image_root, sequence_length, max_new_tokens):
    content, count = multimodal_content(row["prompt"])
    if count != len(row["image"]):
        raise ValueError("image alignment mismatch")
    images = load_images(row["image"], image_root)
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    context = _processor_context(processor, text, images)
    tokenizer = getattr(processor, "tokenizer", processor)
    response = tokenizer.encode(row["response"], add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is not None and (not response or response[-1] != eos):
        response.append(eos)
    if (
        not response
        or len(response) > max_new_tokens
        or len(context["input_ids"]) + len(response) > sequence_length
    ):
        return None
    return context, torch.tensor(response, dtype=torch.long)


def privileged_context(row, hint, processor, image_root):
    text = "\n\n".join(
        (INTENT_HEADER + json.dumps(hint, ensure_ascii=False), TURN_TRANSITION, row["prompt"])
    )
    content, count = multimodal_content(text)
    images = load_images(row["image"], image_root)
    if count != len(images):
        raise ValueError("teacher image alignment mismatch")
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    return _processor_context(processor, text, images)


def sample_states(pools, sessions, hints, rng, processor, image_root, count, sequence_length, max_new_tokens):
    states, rejected = [], 0
    while len(states) < count:
        if rejected > max(100, count * 10):
            raise ValueError("too many states exceed generation/GT budgets")
        row = rng.choice(pools[rng.choice(sessions)])
        encoded = encode_row(row, processor, image_root, sequence_length, max_new_tokens)
        if encoded is None or len(encoded[0]["input_ids"]) + max_new_tokens > sequence_length:
            rejected += 1
            continue
        privileged = privileged_context(row, hints[str(row["session_id"])], processor, image_root)
        states.append((row, encoded[0], privileged, encoded[1]))
    return states


def prepare_multimodal(context, response=None):
    ids = context["input_ids"]
    if response is not None:
        ids = torch.cat((ids, response.to(ids.device)))
    inputs = {"input_ids": ids.unsqueeze(0), "attention_mask": torch.ones_like(ids).unsqueeze(0)}
    for key, value in context.items():
        if key != "input_ids":
            inputs[key] = value
    return PreparedInput(inputs, len(context["input_ids"]))


class ClippedOptimizer:
    def __init__(self, optimizer, parameters, max_norm):
        self.optimizer = optimizer
        self.parameters = list(parameters)
        self.max_norm = max_norm

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        torch.nn.utils.clip_grad_norm_(self.parameters, self.max_norm)
        self.optimizer.step()


def load_model(name, dtype, device):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=dtype)
    except (KeyError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    return model.to(device)


def freeze_vision_tower(model, prefix=VISION_PREFIX):
    prefix = prefix.rstrip(".")
    parameters = [p for name, p in model.named_parameters()
                  if name == prefix or name.startswith(prefix + ".")]
    if not parameters:
        raise ValueError(f"No vision parameters matched {prefix!r}. Check --freeze-prefix.")
    for parameter in parameters:
        parameter.requires_grad_(False)


def training_rounds(max_steps, save_steps, seed):
    for step in range(max_steps):
        save = step > 0 and (step % save_steps == 0 or step == max_steps - 1)
        yield step, random.Random(seed + step * 1000003), save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--states-per-round", type=int, default=16)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-8)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--trust-region-kl", type=float, default=0.02)
    parser.add_argument("--gold-coefficient", type=float, default=0.1)
    parser.add_argument("--class-power", type=float, default=0.5)
    parser.add_argument("--class-cap", type=float, default=2.0)
    parser.add_argument("--reservoir-limit", type=int, default=8)
    parser.add_argument("--freeze-prefix", default=VISION_PREFIX)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    from transformers import AutoProcessor, get_linear_schedule_with_warmup

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    pools = reservoir(load_json_records(args.data), random.Random(args.seed), args.reservoir_limit)
    sessions = sorted(pools)
    frequencies = sampling_class_frequencies(pools)
    hints = load_anchor_hints(args.anchors)
    for sid in sessions:
        if sid not in hints:
            raise ValueError(f"no anchors found for session_id {sid!r}")

    student = load_model(args.model, dtype, device)
    freeze_vision_tower(student, args.freeze_prefix)
    teacher = load_model(args.model, dtype, device)
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
    parameters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    clipped = ClippedOptimizer(optimizer, parameters, args.max_grad_norm)
    generation_kwargs = {
        "do_sample": True,
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 0,
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }
    adapter = OPDTrainerAdapter(
        TorchBackend(student, prepare=prepare_multimodal, generation_kwargs=generation_kwargs),
        TorchBackend(teacher, prepare=prepare_multimodal),
        objective=TrustRegionOPD(
            beta=args.beta, trust_region_kl=args.trust_region_kl, gold_coefficient=args.gold_coefficient
        ),
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for step, rng, save in training_rounds(args.max_steps, args.save_steps, args.seed):
        states = sample_states(
            pools, sessions, hints, rng, processor, args.image_root,
            args.states_per_round, args.sequence_length, args.max_new_tokens,
        )
        weights = action_class_weights(
            [action_type(row) for row, *_ in states], frequencies, args.class_power, args.class_cap
        )
        training_states = [
            TrainingState(
                str(row["session_id"]), context, privileged, gold,
                teacher_response_budget=args.sequence_length - len(privileged["input_ids"]),
            )
            for row, context, privileged, gold in states
        ]
        result = adapter.step(training_states, clipped, gold_weights=weights)
        scheduler.step()
        print(
            json.dumps(
                {
                    "step": step,
                    "loss": result.loss,
                    "distillation": result.distillation,
                    "supervised": result.supervised,
                    "guidance_kl_mean": result.guidance_kl_mean,
                    "lr": scheduler.get_last_lr()[0],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if save:
            checkpoint = output / f"checkpoint-{step}"
            student.save_pretrained(checkpoint)
            processor.save_pretrained(checkpoint)


if __name__ == "__main__":
    main()
