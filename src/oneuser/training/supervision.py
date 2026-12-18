"""Replay teacher responses and export SFT examples."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterator, Optional, Sequence

from oneuser.datasets import load_logged_sessions
from oneuser.environment import InteractiveEnvironment
from oneuser.simulator import (
    ActionCodec,
    AttributeProfile,
    HierarchicalMemory,
    ModularSimulator,
)
from oneuser.simulator.api import UserSimulator
from oneuser.simulator.generators import _audio_to_openai_part, _media_to_url
from oneuser.types import Block, Message, SessionData
from .api import SFTExample


def serialize_message_block(block: Block) -> Dict[str, Any]:
    if block.kind == "text":
        return {"type": "text", "text": block.value}
    if block.kind == "image":
        return {"type": "image_url", "image_url": {"url": _media_to_url(block.value, "image/png")}}
    if block.kind == "video":
        return {"type": "video_url", "video_url": {"url": _media_to_url(block.value, "video/webm")}}
    if block.kind == "audio":
        return _audio_to_openai_part(block.value)
    raise ValueError(f"Unsupported Block kind: {block.kind!r}")


def iter_teacher_examples(
    session: SessionData,
    responses: Sequence[str],
    *,
    simulator: Optional[UserSimulator] = None,
    env: Optional[InteractiveEnvironment] = None,
    dataset: str = "oneuser",
    revision: str = "1",
) -> Iterator[SFTExample]:
    """Yield accepted turns until the first invalid response or the end of the episode."""
    sim = simulator or ModularSimulator(
        profile=AttributeProfile(),
        memory=HierarchicalMemory(wm_capacity=3, wm_mode="sliding_window", wm_text_only=False),
        codec=ActionCodec(),
        generator=lambda _: "",
    )
    environment = env or InteractiveEnvironment(
        modality="multimodal", max_steps=max(20, len(responses))
    )

    sim.reset(session.user, seed=0)
    obs = environment.reset(session, seed=0)

    for turn, raw_response in enumerate(responses, 1):
        if environment.done:
            break
        actions = environment.available_actions()
        sim_obs = obs.simulator_view(environment.modality)
        prompt_messages = sim.messages(sim_obs, actions)
        codec = getattr(sim, "codec", None) or getattr(sim, "policy", None)
        if codec is None:
            raise ValueError("Teacher supervision requires a codec-backed simulator")
        decision = codec.decode(raw_response)
        if decision.action is None:
            break
        result = environment.step(decision.action)
        if result.reject_reason is not None:
            break
        yield SFTExample(
            session_key=(dataset, revision, session.session_id),
            step=turn,
            messages=prompt_messages,
            response=raw_response,
        )
        sim.observe(sim_obs, decision, result.simulator_view(environment.modality))
        obs = result.observation
        if result.terminated or result.truncated:
            break


def export_teacher_examples(config_file: Path | str, output: Path | str) -> Path:
    config_file = Path(config_file).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    source = (config_file.parent / cfg["data"]).resolve()
    image_root = (
        (config_file.parent / cfg["image_root"]).resolve()
        if cfg.get("image_root")
        else source.parent
    )
    sessions = load_logged_sessions(
        source,
        schema=str(cfg.get("schema") or "auto"),
        image_root=image_root,
    )
    indexed = {s.session_id: s for s in sessions}

    teachers = [
        json.loads((config_file.parent / p).read_text(encoding="utf-8"))
        for p in cfg.get("teacher_files", ())
    ]
    teachers.extend(cfg.get("teachers", ()))
    if not teachers:
        raise ValueError("Supply teacher_files or teachers in export config")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "examples.jsonl"
        with stage.open("x", encoding="utf-8") as handle:
            for group in teachers:
                sid = str(group["session_id"])
                session = indexed[sid]
                responses = [
                    r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)
                    for r in group["responses"]
                ]
                for example in iter_teacher_examples(session, responses):
                    serializable_msgs = [
                        {
                            "role": m.role,
                            "content": [serialize_message_block(b) for b in m.content],
                        }
                        for m in example.messages
                    ]
                    row = {
                        "session_id": example.session_key[-1],
                        "step": example.step,
                        "messages": serializable_msgs,
                        "response": example.response,
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.hardlink_to(stage)
    return output


def read_teacher_examples(
    path: Path | str, *, dataset: str = "oneuser", revision: str = "1"
) -> Iterator[SFTExample]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = []
            for msg in row["messages"]:
                content = msg["content"]
                if isinstance(content, str):
                    blocks = [Block("text", content)]
                else:
                    blocks = []
                    for part in content:
                        ptype = part["type"]
                        if ptype == "text":
                            blocks.append(Block("text", part["text"]))
                        elif ptype == "image_url":
                            url = part["image_url"]["url"]
                            if not url.startswith("data:image/"):
                                raise ValueError("Expected base64 data:image URL in teacher example")
                            blocks.append(Block("image", url))
                        elif ptype == "video_url":
                            url = part["video_url"]["url"]
                            if not url.startswith("data:video/"):
                                raise ValueError("Expected base64 data:video URL in teacher example")
                            blocks.append(Block("video", url))
                        elif ptype == "audio_url":
                            url = part["audio_url"]["url"]
                            if not url.startswith("data:audio/"):
                                raise ValueError("Expected base64 data:audio URL in teacher example")
                            blocks.append(Block("audio", url))
                        elif ptype == "input_audio":
                            audio_obj = part["input_audio"]
                            fmt = str(audio_obj.get("format") or "wav")
                            b64 = str(audio_obj["data"])
                            blocks.append(Block("audio", f"data:audio/{fmt};base64,{b64}"))
                        else:
                            raise ValueError(f"Unsupported message part: {ptype}")
                messages.append(Message(msg["role"], tuple(blocks)))
            yield SFTExample(
                session_key=(dataset, revision, str(row["session_id"])),
                step=int(row["step"]),
                messages=tuple(messages),
                response=str(row["response"]),
            )
