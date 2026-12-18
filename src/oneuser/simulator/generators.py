from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

import certifi

from oneuser.types import Block, Message
from .codecs import ACTIONS_HEADER, MEMORY_HEADER, OBSERVATION_HEADER


def _media_to_url(value: str, default_mime: str = "image/png") -> str:
    if value.startswith(("data:", "http://", "https://")):
        return value
    path = Path(value)
    mime = mimetypes.guess_type(path.name)[0] or default_mime
    if path.suffix.lower() == ".webm":
        mime = "video/webm"
    elif path.suffix.lower() == ".wav":
        mime = "audio/wav"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _audio_to_openai_part(value: str) -> Dict[str, Any]:
    if value.startswith(("http://", "https://")):
        return {"type": "audio_url", "audio_url": {"url": value}}
    if value.startswith("data:audio/"):
        header, encoded = value.split(",", 1)
        mime_part = header.split(";")[0].removeprefix("data:audio/")
        fmt = {"mpeg": "mp3", "x-wav": "wav"}.get(mime_part, mime_part or "wav")
        return {"type": "input_audio", "input_audio": {"data": encoded, "format": fmt}}
    path = Path(value)
    fmt = path.suffix.lower().lstrip(".") or "wav"
    if fmt == "mpeg":
        fmt = "mp3"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": encoded, "format": fmt}}


def encode_openai_messages(messages: Sequence[Message]) -> List[Dict[str, Any]]:
    """Convert OneUser interleaved text/image/video/audio Messages into OpenAI multimodal format."""
    formatted: List[Dict[str, Any]] = []
    for msg in messages:
        has_media = any(b.kind != "text" for b in msg.content)
        if not has_media:
            text = "\n\n".join(b.value for b in msg.content if b.kind == "text")
            formatted.append({"role": msg.role, "content": text})
            continue
        parts: List[Dict[str, Any]] = []
        for block in msg.content:
            if block.kind == "text":
                parts.append({"type": "text", "text": block.value})
            elif block.kind == "image":
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _media_to_url(block.value, "image/png")},
                    }
                )
            elif block.kind == "video":
                parts.append(
                    {
                        "type": "video_url",
                        "video_url": {"url": _media_to_url(block.value, "video/webm")},
                    }
                )
            elif block.kind == "audio":
                parts.append(_audio_to_openai_part(block.value))
        formatted.append({"role": msg.role, "content": parts})
    return formatted


def _default_post_json(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> Dict[str, Any]:
    body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **dict(headers)},
        method="POST",
    )
    ctx = ssl.create_default_context(cafile=certifi.where()) if url.startswith("https://") else None
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OpenAIGenerator:
    """Send multimodal chat requests to an OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        timeout: float = 60.0,
        json_mode: bool = False,
        transport: Optional[Callable[[str, Mapping[str, Any], Mapping[str, str], float], Mapping[str, Any]]] = None,
    ) -> None:
        self.model = model or os.environ.get("ONEUSER_LLM_MODEL") or "gpt-4o-mini"
        raw_base = (
            base_url
            or os.environ.get("ONEUSER_OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.endpoint = (
            raw_base
            if raw_base.endswith("/chat/completions")
            else f"{raw_base}/chat/completions"
        )
        self.api_key = (
            api_key
            or os.environ.get("ONEUSER_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.json_mode = bool(json_mode)
        self._transport = transport or _default_post_json

    def __call__(self, messages: Sequence[Message]) -> Tuple[str, int, int, float]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": encode_openai_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"}

        start = time.perf_counter()
        response = self._transport(self.endpoint, payload, headers, self.timeout)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        choices = response.get("choices") or ()
        if not choices:
            raise ValueError("OpenAI-compatible endpoint returned no choices")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            text = "".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping)
            )
        else:
            text = str(content or "")

        usage = response.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        return (text, in_tok, out_tok, latency_ms)


def _section_texts(blocks: Sequence[Block], start_header: str, end_header: str) -> list[str]:
    collecting = False
    out: list[str] = []
    for block in blocks:
        if block.kind == "text" and block.value == start_header:
            collecting = True
            continue
        if block.kind == "text" and block.value == end_header:
            break
        if collecting and block.kind == "text":
            out.append(block.value)
    return out


def _has_recorded_action(memory_lines: Sequence[str], action_name: str) -> bool:
    pattern = re.compile(rf"\b{re.escape(action_name)}\b")
    if action_name == "back":
        return any(
            pattern.search(line) or "returned to the recommendation feed" in line
            for line in memory_lines
            if line != "None"
        )
    if action_name == "add_to_cart":
        return any(
            pattern.search(line) or "to the cart" in line
            for line in memory_lines
            if line != "None"
        )
    if action_name == "save":
        return any(
            pattern.search(line) or "saved " in line
            for line in memory_lines
            if line != "None"
        )
    return any(pattern.search(line) for line in memory_lines if line != "None")


class DemoGenerator:
    """Choose actions offline from the memory and available actions in the prompt."""

    def __call__(self, messages: Sequence[Message]) -> str:
        blocks = messages[-1].content
        memory_lines = _section_texts(blocks, MEMORY_HEADER, OBSERVATION_HEADER)
        action_texts = _section_texts(blocks, ACTIONS_HEADER, "__END__")
        options = {
            row["name"]: row.get("parameters", {})
            for row in json.loads(action_texts[-1])
        }

        args = {}
        if "click" in options:
            if _has_recorded_action(memory_lines, "back"):
                name = "end"
            else:
                name = "click"
                ids = options["click"].get("item_id")
                args = {"item_id": ids[0]} if ids else {"x": 130, "y": 140}
        elif "save" in options and not _has_recorded_action(memory_lines, "save"):
            name = "save"
        elif "add_to_cart" in options and not _has_recorded_action(
            memory_lines, "add_to_cart"
        ):
            name = "add_to_cart"
        else:
            name = "back"

        return json.dumps(
            {
                "thought": f"I decide to {name}.",
                "action": {"name": name, "arguments": args},
                "memory_write": {
                    "summary": name,
                    "episodic_summary": f"Completed {name}",
                    "trigger": "demo_decision",
                },
            },
            ensure_ascii=False,
        )
