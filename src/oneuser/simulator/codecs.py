from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

from oneuser.environment.actions import normalize_action
from oneuser.types import Action, ActionSpec, Block, Blocks, Decision, Fields, Message, Messages, Observation

PROFILE_HEADER = "## User Profile"
MEMORY_HEADER = "## Interaction Memory"
OBSERVATION_HEADER = "## Current Observation"
ACTIONS_HEADER = "## Executable Actions"

DEFAULT_SYSTEM_PROMPT = (
    "Simulate a human user interacting with a feed and detail interface. "
    "Inspect your user profile, interaction memory, current observation, and executable actions."
)


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def _normalize_legacy_action_dict(action_obj: Mapping[str, Any]) -> Optional[Action]:
    raw_name = action_obj.get("name") or action_obj.get("type")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    name = normalize_action(raw_name)
    if "arguments" in action_obj:
        args = action_obj["arguments"]
        if not isinstance(args, Mapping):
            return None
        return Action(name, dict(args))

    args_out: Dict[str, Any] = {}
    if action_obj.get("target_item_id") is not None:
        if not isinstance(action_obj["target_item_id"], str):
            return None
        args_out["item_id"] = action_obj["target_item_id"]
    if action_obj.get("target") is not None:
        if not isinstance(action_obj["target"], str):
            return None
        if name == "click_review":
            args_out["target"] = action_obj["target"]
        else:
            args_out["title"] = action_obj["target"]
    if action_obj.get("distance") is not None:
        args_out["distance"] = action_obj["distance"]
    if action_obj.get("coordinate") is not None:
        args_out["coordinate"] = action_obj["coordinate"]
    if action_obj.get("text") is not None:
        args_out["text"] = action_obj["text"]
    return Action(name, args_out)


class ActionCodec:
    """Build multimodal prompts and decode JSON actions and memory updates."""

    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> None:
        self.system_prompt = system_prompt.strip()

    def messages(
        self,
        profile: Blocks,
        memory: Blocks,
        observation: Observation,
        actions: Sequence[ActionSpec],
        *,
        memory_schema: Optional[Fields] = None,
    ) -> Messages:
        schema_dict: Dict[str, Any] = {
            "thought": "<concise first-person rationale>",
            "action": {"name": "<action name>", "arguments": {}},
        }
        if memory_schema:
            schema_dict["memory_write"] = dict(memory_schema)

        instruction = (
            f"{self.system_prompt} "
            "Respond with a single JSON object matching this schema:\n"
            + json.dumps(schema_dict, ensure_ascii=False)
        )

        user_blocks: List[Block] = [Block("text", PROFILE_HEADER)]
        if profile:
            user_blocks.extend(profile)
        else:
            user_blocks.append(Block("text", "None"))

        user_blocks.append(Block("text", MEMORY_HEADER))
        if memory:
            user_blocks.extend(memory)
        else:
            user_blocks.append(Block("text", "None"))

        user_blocks.append(Block("text", OBSERVATION_HEADER))
        user_blocks.extend(observation.content)

        constraints = json.dumps([asdict(a) for a in actions], ensure_ascii=False)
        user_blocks.append(Block("text", ACTIONS_HEADER))
        user_blocks.append(Block("text", constraints))

        return (
            Message("system", (Block("text", instruction),)),
            Message("user", tuple(user_blocks)),
        )

    def decode(self, raw_output: str) -> Decision:
        if not isinstance(raw_output, str) or not raw_output.strip():
            return Decision(str(raw_output or ""), None)
        try:
            payload = json.loads(_strip_fences(raw_output))
        except (ValueError, TypeError):
            return Decision(raw_output, None)
        if not isinstance(payload, Mapping):
            return Decision(raw_output, None)

        thought_val = (
            payload.get("thought")
            if payload.get("thought") is not None
            else payload.get("rationale")
            if payload.get("rationale") is not None
            else payload.get("mindset", "")
        )
        if not isinstance(thought_val, str):
            return Decision(raw_output, None)

        if "action" in payload and isinstance(payload["action"], Mapping):
            action = _normalize_legacy_action_dict(payload["action"])
        elif "name" in payload:
            action = _normalize_legacy_action_dict(payload)
        else:
            return Decision(raw_output, None)

        if action is None:
            return Decision(raw_output, None)

        mem_write: Optional[Dict[str, Any]] = None
        if payload.get("memory_write") is not None:
            if not isinstance(payload["memory_write"], Mapping):
                return Decision(raw_output, None)
            mem_write = dict(payload["memory_write"])
        else:
            extracted: Dict[str, Any] = {}
            if isinstance(payload.get("episodic_memory"), str) and payload["episodic_memory"].strip():
                extracted["episodic_summary"] = payload["episodic_memory"].strip()
            if payload.get("preference_memory") is not None:
                extracted["preference"] = payload["preference_memory"]
            if extracted:
                mem_write = extracted

        return Decision(
            raw_output=raw_output,
            action=action,
            thought=thought_val.strip(),
            memory_write=mem_write,
        )
