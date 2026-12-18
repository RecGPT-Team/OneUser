"""Structured JSON/XML output parsing with complete outer-object recovery."""
from __future__ import annotations

import json as _json
import re
from dataclasses import dataclass

from .action import Action, ALL_ACTION_TYPES


@dataclass
class PreferenceOperation:
    operation: str
    memory: str | None = None
    target_memory_id: str | None = None
    updated_memory: str | None = None


@dataclass
class ParsedOutput:
    action: Action | None
    mindset: str | None
    episodic_memory_write: str | None
    preference_write: PreferenceOperation | None
    has_memory_decision: bool
    raw: str


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_RE = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}", re.DOTALL)

_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
_MINDSET_RE = re.compile(r"<mindset>(.*?)</mindset>", re.DOTALL)
_PREFMEM_RE = re.compile(r"<preference_memory>(.*?)</preference_memory>", re.DOTALL)
_NO_MEM_RE = re.compile(r"<no_preference_memory>")

_EPISODIC_RE = re.compile(r"<episodic_memory>(.*?)</episodic_memory>", re.DOTALL)

_STRIP_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


def _parse_base_output(
    text: str, strip_tokens: tuple[str, ...] = _STRIP_TOKENS
) -> ParsedOutput:
    """Extract structured fields from VLM output, trying JSON before XML fallback."""
    cleaned = text
    for tok in strip_tokens:
        cleaned = cleaned.replace(tok, "")
    cleaned = _THINK_RE.sub("", cleaned).strip()

    m = _JSON_RE.search(cleaned)
    if m:
        try:
            obj = _json.loads(m.group())
            action = _parse_action_field(obj.get("action"))
            mindset = obj.get("mindset")
            if mindset is not None:
                mindset = str(mindset).strip()
            episodic_mem = obj.get("episodic_memory")
            if episodic_mem is not None:
                episodic_mem = str(episodic_mem).strip() or None
            pref = _parse_preference_field(obj.get("preference_memory"))
            return ParsedOutput(
                action=action,
                mindset=mindset,
                episodic_memory_write=episodic_mem,
                preference_write=pref,
                has_memory_decision="preference_memory" in obj,
                raw=text,
            )
        except (_json.JSONDecodeError, ValueError):
            pass

    action_str = _extract(_ACTION_RE, cleaned)
    action: Action | None = None
    if action_str is not None:
        action_str = action_str.strip()
        action = Action.from_env_string(action_str)

    mindset = _extract(_MINDSET_RE, cleaned)
    if mindset is not None:
        mindset = mindset.strip()

    episodic_content = _extract(_EPISODIC_RE, cleaned)
    if episodic_content is not None:
        episodic_content = episodic_content.strip() or None

    pref_content = _extract(_PREFMEM_RE, cleaned)
    pref_op: PreferenceOperation | None = None
    if pref_content is not None:
        pref_content = pref_content.strip()
        if pref_content:
            pref_op = PreferenceOperation(operation="append", memory=pref_content)

    has_no_mem = bool(_NO_MEM_RE.search(cleaned))
    has_memory_decision = pref_op is not None or has_no_mem

    return ParsedOutput(
        action=action,
        mindset=mindset,
        episodic_memory_write=episodic_content,
        preference_write=pref_op,
        has_memory_decision=has_memory_decision,
        raw=text,
    )


def _parse_preference_field(pref_val) -> PreferenceOperation | None:
    if pref_val is None:
        return None
    if isinstance(pref_val, dict):
        op = str(pref_val.get("operation", "append")).strip()
        if op == "update":
            tid = pref_val.get("target_memory_id")
            if tid is not None:
                tid = str(tid).strip()
            updated = pref_val.get("updated_memory")
            if isinstance(updated, dict):
                updated = str(updated.get("content", "")).strip()
            elif updated is not None:
                updated = str(updated).strip()
            return PreferenceOperation(
                operation="update",
                target_memory_id=tid,
                updated_memory=updated,
            )
        mem = pref_val.get("memory")
        if isinstance(mem, dict):
            mem = str(mem.get("content", "")).strip()
        elif mem is not None:
            mem = str(mem).strip()
        return PreferenceOperation(operation="append", memory=mem)
    s = str(pref_val).strip()
    if not s:
        return None
    return PreferenceOperation(operation="append", memory=s)


def _parse_action_field(action_val) -> Action | None:
    if isinstance(action_val, dict):
        return Action.from_json(action_val)
    if isinstance(action_val, str):
        s = action_val.strip()
        if not s:
            return None
        return Action.from_env_string(s)
    return None


def _extract(pattern: re.Pattern, text: str) -> str | None:
    m = pattern.search(text)
    return m.group(1) if m else None


def parse_vlm_output(text, strip_tokens=_STRIP_TOKENS):
    parsed = _parse_base_output(text, strip_tokens)
    if parsed.action is not None:
        return parsed
    cleaned = text
    for token in strip_tokens:
        cleaned = cleaned.replace(token, "")
    cleaned = _THINK_RE.sub("", cleaned).strip()
    start = cleaned.find("{")
    if start < 0:
        return parsed
    try:
        obj, _ = _json.JSONDecoder().raw_decode(cleaned, start)
        if not isinstance(obj, dict):
            return parsed
        action = _parse_action_field(obj.get("action"))
        if action is None or action.type not in ALL_ACTION_TYPES:
            return parsed
        mindset = obj.get("mindset")
        episodic = obj.get("episodic_memory")
        return ParsedOutput(
            action=action,
            mindset=str(mindset).strip() if mindset is not None else None,
            episodic_memory_write=(str(episodic).strip() or None) if episodic is not None else None,
            preference_write=_parse_preference_field(obj.get("preference_memory")),
            has_memory_decision="preference_memory" in obj,
            raw=text,
        )
    except (ValueError, TypeError, OverflowError):
        return parsed
