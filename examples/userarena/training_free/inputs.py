"""Measure the first live requests at the native backend boundary."""
import base64
from hashlib import sha256
from io import BytesIO
import json

from .checkpoints import atomic


class InputCapacityError(SystemExit):
    """Stop the job before a model call whose context budget cannot be verified."""


def input_fingerprints(**parts):
    fingerprints = {}
    for name, content in parts.items():
        digest = sha256(content)
        fingerprints[f"{name}_{digest.name}"] = digest.hexdigest()
    return fingerprints


def observe_inputs(policy, method, model, destination, limit):
    backend = policy.backend
    evidence = {}
    if method == "abagent":
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        original = backend.generate_messages

        def generate_messages(messages):
            from PIL import Image
            images = []
            for message in messages:
                content = message.get("content")
                if isinstance(content, list):
                    images.extend(part["image_url"]["url"] for part in content if part.get("type") == "image_url")
            kind = "multimodal" if images else "text"
            if kind not in evidence:
                from copy import deepcopy
                prompt = processor.apply_chat_template(deepcopy(messages), tokenize=False,
                                add_generation_prompt=True, enable_thinking=backend.enable_thinking)
                pixels = []
                for url in images:
                    header, sep, payload = url.partition(",")
                    if not sep or header != "data:image/jpeg;base64":
                        raise InputCapacityError("Expected a JPEG public screenshot")
                    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
                        pixels.append(image.convert("RGB"))
                encoded = processor(text=[prompt], images=pixels or None, return_tensors="pt")
                record(kind, prompt, encoded.input_ids.shape[-1], len(images))
            return original(messages)
        backend.generate_messages = generate_messages
    else:
        original = backend.generate

        def generate(prompt):
            kind = "decision" if prompt == policy.last_decision_prompt else "memory"
            if kind not in evidence:
                chat = backend._chat_prompt(prompt)
                token_ids = backend.tokenizer.encode(chat)
                record(kind, chat, len(token_ids), 0)
            return original(prompt)
        backend.generate = generate

    def record(kind, text, count, image_count):
        evidence[kind] = {**input_fingerprints(prompt=text.encode()),
                          "input_tokens": int(count), "images": image_count,
                          "max_output_tokens": int(backend.params.max_tokens), "context_limit": limit}
        atomic(destination, (json.dumps(evidence, indent=2) + "\n").encode())
        if count + backend.params.max_tokens > limit:
            raise InputCapacityError("Actual input and reserved output exceed the native context limit")
