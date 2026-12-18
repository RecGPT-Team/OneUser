from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

from recagent.actions import ActionPrediction
from recagent.data import Session
from recagent.environment import Observation

from .actions import build_action_catalog, translate_action
from .observation import serialize_observation
from .source import load_abagent_source
from .history import SEARCH_SCHEMA, ShoppingHistory, preference_summary, history_rows
from .opera import agent_class


class ABAgentBackendError(RuntimeError):
    pass


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int

    def model_dump(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass
class _FunctionCall:
    name: str
    arguments: str

    def model_dump(self) -> dict:
        return {"name": self.name, "arguments": self.arguments}


@dataclass
class _ToolCall:
    id: str
    function: _FunctionCall
    type: str = "function"

    def model_dump(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(),
        }


@dataclass
class _Message:
    content: Optional[str]
    tool_calls: Optional[list[_ToolCall]] = None
    role: str = "assistant"

    def model_dump(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": (
                [call.model_dump() for call in self.tool_calls]
                if self.tool_calls else None
            ),
        }


class _Completion:
    def __init__(self, message: _Message, usage: _Usage):
        self.choices = [SimpleNamespace(message=message)]
        self.usage = usage


class _BackendChatProxy:
    def __init__(self, backend, usage_callback):
        self.backend = backend
        self.usage_callback = usage_callback
        self.last_decision_prompt = ""
        self._tool_call_index = 0

    @staticmethod
    def _json_object(text: str) -> dict:
        cleaned = (text or "").strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        candidate = fenced.group(1) if fenced else cleaned
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match is None:
                raise ValueError("tool response is not a JSON object")
            payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise ValueError("tool response is not a JSON object")
        if isinstance(payload.get("arguments"), dict):
            return payload["arguments"]
        return payload

    @staticmethod
    def _render_messages(messages) -> str:
        rendered = []
        for message in messages:
            if isinstance(message, dict):
                role = message.get("role", "user")
                content = message.get("content")
                tool_calls = message.get("tool_calls")
            else:
                role = getattr(message, "role", "user")
                content = getattr(message, "content", None)
                tool_calls = getattr(message, "tool_calls", None)
            if isinstance(content, list):
                content = "\n".join(part.get("text", "[screenshot]") for part in content)
            if content:
                rendered.append("{}:\n{}".format(role, content))
            elif tool_calls:
                rendered.append("{}: [tool call]".format(role))
        return "\n\n".join(rendered)

    def _generate(self, prompt: str, messages=None):
        try:
            if messages is not None and not hasattr(self.backend, "generate_messages"):
                if any(isinstance(m.get("content"), list) and
                       any(p.get("type") == "image_url" for p in m["content"]) for m in messages):
                    raise TypeError("backend must support multimodal messages")
            result = (self.backend.generate_messages(messages)
                      if messages is not None and hasattr(self.backend, "generate_messages")
                      else self.backend.generate(prompt))
        except Exception as exc:
            raise ABAgentBackendError("abagent_backend_generation_failed") from exc
        self.usage_callback(result.input_tokens, result.output_tokens)
        return result

    def create(self, messages, tools=None, tool_choice=None):
        conversation = self._render_messages(messages)
        if tool_choice:
            function = tool_choice.get("function", {}) if isinstance(tool_choice, dict) else {}
            name = str(function.get("name") or "")
            schema = {}
            for tool in tools or []:
                candidate = tool.get("function", {})
                if candidate.get("name") == name:
                    schema = candidate.get("parameters") or {}
                    break
            prompt = (
                conversation
                + "\n\nYou must call tool {!r}. Return only the JSON object for its arguments."
                .format(name)
                + "\nArgument schema: "
                + json.dumps(schema, ensure_ascii=False)
            )
            instruction = prompt[len(conversation):]
            result = self._generate(prompt, list(messages) + [{"role": "user", "content": instruction}])
            if not (schema.get("properties") or schema.get("required")):
                arguments = {}
            else:
                arguments = self._json_object(result.text)
                properties = schema.get("properties")
                wrapped = arguments.get("properties")
                required = set(schema.get("required") or ())
                if (
                    isinstance(wrapped, dict)
                    and required.issubset(wrapped)
                    and wrapped != properties
                ):
                    arguments = wrapped
                if isinstance(properties, dict):
                    arguments = {
                        key: value for key, value in arguments.items()
                        if key in properties
                    }
            self._tool_call_index += 1
            message = _Message(
                content=None,
                tool_calls=[_ToolCall(
                    id="abagent-tool-{}".format(self._tool_call_index),
                    function=_FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
                )],
            )
        else:
            prompt = conversation
            self.last_decision_prompt = prompt
            result = self._generate(prompt, messages)
            message = _Message(content=result.text, tool_calls=None)
        return _Completion(
            message,
            _Usage(result.input_tokens, result.output_tokens),
        )


class ABAgentPolicy:
    def __init__(
        self,
        backend,
        source_root=None,
        max_fatigue: float = 25.0,
        max_memories: int = 100,
        screenshots=None,
        embedder=None,
        profile_cache=None,
        profile_namespace="",
        activity_limits=None,
    ) -> None:
        self.backend = backend
        self.screenshots = screenshots
        self.history_search = ShoppingHistory(embedder) if embedder is not None else None
        self.profile_cache = profile_cache
        self.profile_namespace = profile_namespace
        self.activity_limits = activity_limits or {}
        self.image_observations = 0
        self.text_only_observations = 0
        self.source = load_abagent_source(source_root)
        self.max_fatigue = float(max_fatigue)
        self.max_memories = int(max_memories)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_llm_calls = 0
        self.profile_usage = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}
        self.last_call_usage = (0, 0, 0)
        self.last_call_latency_ms = 0.0
        self.last_decision_prompt = ""
        self.agent = None
        self._last_prediction: Optional[ActionPrediction] = None
        self._profile = ""
        self._history = ""

    def _record_usage(self, input_tokens: int, output_tokens: int) -> None:
        self.total_input_tokens += int(input_tokens or 0)
        self.total_output_tokens += int(output_tokens or 0)
        self.total_llm_calls += 1

    def _summarize_preference(self, prompt):
        result = self.backend.generate(prompt)
        self.profile_usage["input_tokens"] += int(result.input_tokens or 0)
        self.profile_usage["output_tokens"] += int(result.output_tokens or 0)
        self.profile_usage["llm_calls"] += 1
        return result

    @staticmethod
    def _profile_text(session: Session) -> str:
        facts = [
            "visitor_id={}".format(session.visitor_id),
            "user_info={}".format(json.dumps(session.user_info, ensure_ascii=False, sort_keys=True)),
        ]
        return "\n".join(facts)

    def reset(self, session: Session) -> None:
        self._profile = self._profile_text(session)
        self._history = "\n".join(history_rows(session)) or "No pre-episode shopping history."
        if self.screenshots is not None:
            self.screenshots.bind(session)
        if self.history_search is not None:
            self.history_search.bind(session)
        self._turn = 0
        self._page = ""
        source = self.source
        proxy = _BackendChatProxy(self.backend, self._record_usage)
        preference = (preference_summary(session, self._summarize_preference, self.profile_cache,
                                         self.profile_namespace)
                      if self.history_search is not None else self._history)
        history_tool = source.Tool(
            name="retrieve_shopping_history",
            description="Retrieve this shopper's pre-episode click and purchase history.",
            parameters=SEARCH_SCHEMA if self.history_search is not None else {"type": "object", "properties": {}},
            function=self.history_search.search if self.history_search is not None else lambda: self._history,
        )
        system_prompt = (
            "You are role-playing as a user browsing UserArena for shopping.\n"
            "# User Profile\n{}\n# Your Shopping Preferences\n{}\n"
            "# Context\nYour context includes a screenshot (when available) and a simplified "
            "description of the current page. Use the listed element identifiers to interact.\n"
            "# Response\nDescribe your thought process concisely, then choose one action "
            "in the provided fenced JSON format. Avoid repetitive behavior; keep track of "
            "recent actions and adjust your behavior accordingly."
        ).format(self._profile, preference)
        long_term_memory = source.LongTermMemory(
            llm_configs={"model": "userarena-adapter"},
            system_prompt=(
                "Retrieve only the supplied pre-episode shopping history relevant to the "
                "current page. Always call retrieve_shopping_history."
            ),
            tools=[history_tool],
        )
        working_memory = source.WorkingMemory(
            llm_configs={"model": "userarena-adapter"},
            system_prompt=system_prompt,
            max_memories=self.max_memories,
            max_fatigue=self.activity_limits.get(session.visitor_id or session.session_id, self.max_fatigue),
        )
        agent = agent_class(source)(
            name="Shopper",
            llm_configs={"model": "userarena-adapter"},
            system_prompt=system_prompt,
            long_term_memory=long_term_memory,
            working_memory=working_memory,
            actions=build_action_catalog(source.Action),
        )
        long_term_memory.llm = proxy
        working_memory.llm = proxy
        agent.llm = proxy
        self.agent = agent
        self._last_prediction = None
        self.last_decision_prompt = ""

    @staticmethod
    def _last_assistant_content(agent) -> str:
        for message in reversed(agent.chat_messages):
            if message.get("role") == "assistant" and message.get("content"):
                return str(message["content"])
        return ""

    def predict_pre_action(self, pre_action):
        return self.predict(pre_action.observation, replay_index=pre_action.step_index)

    def predict(self, observation: Observation, replay_index=None):
        if self.agent is None:
            raise RuntimeError("policy.reset(session) must be called before predict")
        before = (
            self.total_input_tokens,
            self.total_output_tokens,
            self.total_llm_calls,
        )
        started = time.monotonic()
        content, elements = serialize_observation(observation)
        self._page = observation.screen_type
        self._turn += 1
        if self.screenshots is not None:
            parts, note = self.screenshots.content(observation, replay_index)
            self.image_observations += bool(parts)
            self.text_only_observations += not bool(parts)
            content = parts + [{"type": "text", "text": content + "\n" + note}]
        raw = ""
        try:
            self.agent.receive(content)
            messages, action = self.agent.generate_reply(
                page=self._turn,
                page_name=observation.screen_type,
            )
            raw = self._last_assistant_content(self.agent)
            prediction = translate_action(action, observation, elements)
            prediction = ActionPrediction(
                prediction.action,
                target_biz_id=prediction.target_biz_id,
                target_title=prediction.target_title,
                distance=prediction.distance,
                target_alias=prediction.target_alias,
                raw_output=raw,
                is_format_error=prediction.is_format_error,
                used_fallback=prediction.used_fallback,
            )
            self._last_prediction = prediction
            self.last_decision_prompt = self.agent.llm.last_decision_prompt
            return prediction, raw
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raw = raw or self._last_assistant_content(self.agent)
            self._last_prediction = None
            if raw:
                return None, raw
            raise ABAgentBackendError("abagent_generation_failed") from exc
        finally:
            self.agent.clear_chat_messages()
            self.last_call_usage = (
                self.total_input_tokens - before[0],
                self.total_output_tokens - before[1],
                self.total_llm_calls - before[2],
            )
            self.last_call_latency_ms = (time.monotonic() - started) * 1000.0

    def save_executed_action(self, action: ActionPrediction, info: dict) -> None:
        target = action.target_title or action.target_biz_id or action.target_alias or ""
        self.agent.working_memory.write_func(
            match_score=3, memory_content=f"Location: {self._page} | Action: {action.action} {target}".strip(),
        )

    def agent_stop_reason(self) -> str:
        if self.agent is None or self._last_prediction is None:
            return ""
        memory = self.agent.working_memory
        if self._last_prediction.action == "end":
            return "end"
        if memory.fatigue_module.cumulative_fatigue >= memory.fatigue_module.max_fatigue:
            return "fatigue_limit"
        if memory.memory_length >= 15:
            return "memory_limit"
        return ""

    def memory_snapshot(self) -> dict:
        if self.agent is None:
            return {}
        memory = self.agent.working_memory
        return {
            "image_observations": self.image_observations,
            "text_only_observations": self.text_only_observations,
            "memory_count": memory.memory_length,
            "average_match_score": (
                memory.average_match_score if memory.memory_length else None
            ),
            "cumulative_fatigue": memory.fatigue_module.cumulative_fatigue,
            "max_fatigue": memory.fatigue_module.max_fatigue,
            "long_term_cache_entries": len(self.agent.long_term_memory.cached_memory),
        }

    def rank_visible_items(self, pre_action, rank_k: int) -> dict:
        items = [
            item for item in pre_action.observation.visible_items
            if item.biz_id and item.item_title
        ]
        blank = {
            "ranked_candidates": [],
            "candidate_scores": {},
            "scorer": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_calls": 0,
            "error": "",
        }
        if not items:
            return blank
        prompt = (
            "Based only on this shopper profile and the currently visible products, rank "
            "up to {} products by click preference. Return one exact biz_id per line.\n"
            "Profile:\n{}\nProducts:\n{}"
        ).format(
            rank_k,
            self._profile,
            "\n".join("{} | {}".format(item.biz_id, item.item_title) for item in items),
        )
        try:
            result = self.backend.generate(prompt)
        except Exception:
            blank["llm_calls"] = 1
            blank["error"] = "abagent_ranking_failed"
            return blank
        visible = {str(item.biz_id) for item in items}
        ranked = []
        for line in result.text.splitlines():
            candidate = re.sub(r"^\s*(?:\d+[.)、]|[-*•])\s*", "", line).strip()
            candidate = candidate.strip("`\\\"'“”")
            if candidate in visible and candidate not in ranked:
                ranked.append(candidate)
            if len(ranked) >= rank_k:
                break
        return {
            "ranked_candidates": ranked,
            "candidate_scores": {
                biz_id: 1.0 / position for position, biz_id in enumerate(ranked, 1)
            },
            "scorer": "top_k",
            "input_tokens": int(result.input_tokens or 0),
            "output_tokens": int(result.output_tokens or 0),
            "llm_calls": 1,
            "error": "",
        }
