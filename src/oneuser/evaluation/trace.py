"""Canonical ReplayTrace and RolloutTrace schemas and episode feature extraction."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

from oneuser.environment.actions import (
    ALL_ACTIONS,
    BROWSE_ACTIONS,
    INFO_ACQUISITION_ACTIONS,
    INFO_CHANNELS,
    info_channel,
    layer_of,
    normalize_action,
    normalize_screen,
)
from oneuser.types import Usage


def parse_price(value: object) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    digits: List[str] = []
    seen_dot = False
    for char in text:
        if char.isdigit():
            digits.append(char)
        elif char == "." and digits and not seen_dot:
            seen_dot = True
            digits.append(char)
        elif digits:
            break
    if not digits:
        return None
    try:
        return float("".join(digits).rstrip("."))
    except ValueError:
        return None


@dataclass
class UserProfile:
    visitor_id: str = ""
    click_history: int = 0
    buy_history: int = 0
    history_price_mean: Optional[float] = None
    history_categories: List[str] = field(default_factory=list)
    attributes: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Optional[Mapping[str, Any]]) -> "UserProfile":
        payload = payload or {}
        return cls(
            visitor_id=str(payload.get("visitor_id") or ""),
            click_history=int(payload.get("click_history") or 0),
            buy_history=int(payload.get("buy_history") or 0),
            history_price_mean=payload.get("history_price_mean"),
            history_categories=list(payload.get("history_categories") or []),
            attributes=dict(payload.get("attributes") or {}),
        )


@dataclass
class RolloutStep:
    index: int
    layer: str
    action: str
    executed: bool = True
    parse_ok: bool = True
    legal: bool = True
    target_resolved: bool = True
    reject_reason: str = ""
    target_item_id: Optional[str] = None
    target_title: Optional[str] = None
    target_alias: Optional[str] = None
    item_price: Optional[float] = None
    item_cate: str = ""
    available_actions: List[str] = field(default_factory=list)
    visible_item_ids: List[str] = field(default_factory=list)
    environment_state: Dict[str, object] = field(default_factory=dict)
    raw_output: str = ""
    thought: str = ""
    events: List[Dict[str, object]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    @property
    def executable(self) -> bool:
        return bool(
            self.action in ALL_ACTIONS
            and self.parse_ok
            and self.legal
            and self.target_resolved
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["usage"] = self.usage.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RolloutStep":
        action = normalize_action(payload.get("action"))
        avail = [normalize_action(a) for a in (payload.get("available_actions") or ())]
        return cls(
            index=int(payload.get("index") or 0),
            layer=normalize_screen(payload.get("layer")) or layer_of(action),
            action=action,
            executed=bool(payload.get("executed", True)),
            parse_ok=bool(payload.get("parse_ok", True)),
            legal=bool(payload.get("legal", True)),
            target_resolved=bool(payload.get("target_resolved", True)),
            reject_reason=str(payload.get("reject_reason") or ""),
            target_item_id=payload.get("target_item_id"),
            target_title=payload.get("target_title"),
            target_alias=payload.get("target_alias"),
            item_price=payload.get("item_price"),
            item_cate=str(payload.get("item_cate") or ""),
            available_actions=avail,
            visible_item_ids=[str(v) for v in (payload.get("visible_item_ids") or ())],
            environment_state=dict(payload.get("environment_state") or {}),
            raw_output=str(payload.get("raw_output") or ""),
            thought=str(payload.get("thought") or ""),
            events=[dict(e) for e in (payload.get("events") or ())],
            usage=Usage.from_dict(payload.get("usage")),
        )


@dataclass
class RolloutTrace:
    session_id: str
    source: str = "sim"
    rollout_index: int = 0
    visitor_id: str = ""
    profile: UserProfile = field(default_factory=UserProfile)
    steps: List[RolloutStep] = field(default_factory=list)
    terminated: bool = False
    truncated: bool = False
    termination_reason: str = ""
    max_steps: Optional[int] = None
    model: str = ""
    error: str = ""

    @property
    def executed_steps(self) -> List[RolloutStep]:
        return [s for s in self.steps if s.executed and s.executable]

    @property
    def policy_steps(self) -> List[RolloutStep]:
        return [s for s in self.executed_steps if s.action in ALL_ACTIONS]

    @property
    def length(self) -> int:
        return len(self.executed_steps)

    def actions(self) -> List[str]:
        return [s.action for s in self.executed_steps]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "rollout",
            "session_id": self.session_id,
            "source": self.source,
            "rollout_index": self.rollout_index,
            "visitor_id": self.visitor_id,
            "profile": self.profile.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "terminated": self.terminated,
            "truncated": self.truncated,
            "termination_reason": self.termination_reason,
            "max_steps": self.max_steps,
            "model": self.model,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RolloutTrace":
        return cls(
            session_id=str(payload.get("session_id") or ""),
            source=str(payload.get("source") or "sim"),
            rollout_index=int(payload.get("rollout_index") or 0),
            visitor_id=str(payload.get("visitor_id") or ""),
            profile=UserProfile.from_dict(payload.get("profile")),
            steps=[RolloutStep.from_dict(item) for item in (payload.get("steps") or ())],
            terminated=bool(payload.get("terminated")),
            truncated=bool(payload.get("truncated")),
            termination_reason=str(payload.get("termination_reason") or ""),
            max_steps=payload.get("max_steps"),
            model=str(payload.get("model") or ""),
            error=str(payload.get("error") or ""),
        )


@dataclass
class ReplayStep:
    session_id: str
    step_index: int
    layer: str
    gt_action: str
    pred_action: Optional[str] = None
    gt_target_item_id: Optional[str] = None
    gt_target_title: Optional[str] = None
    pred_target_item_id: Optional[str] = None
    pred_target_title: Optional[str] = None
    gt_target_alias: Optional[str] = None
    pred_target_alias: Optional[str] = None
    parse_ok: bool = True
    legal: bool = True
    target_resolved: bool = True
    reject_reason: str = ""
    available_actions: List[str] = field(default_factory=list)
    candidates: List[str] = field(default_factory=list)
    ranked_candidates: List[str] = field(default_factory=list)
    candidate_scores: Dict[str, float] = field(default_factory=dict)
    scorer: str = ""
    raw_output: str = ""
    observation_source_step_index: Optional[int] = None
    observation_provenance: str = ""
    prediction_present: bool = True
    usage: Usage = field(default_factory=Usage)

    @property
    def executable(self) -> bool:
        return bool(
            self.pred_action in ALL_ACTIONS
            and self.parse_ok
            and self.legal
            and self.target_resolved
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["usage"] = self.usage.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReplayStep":
        gt_action = normalize_action(payload.get("gt_action"))
        if gt_action not in ALL_ACTIONS:
            raise ValueError(f"Unknown replay ground-truth action: {gt_action!r}")
        raw_pred = payload.get("pred_action")
        pred_action = normalize_action(raw_pred) if raw_pred is not None else None
        return cls(
            session_id=str(payload.get("session_id") or ""),
            step_index=int(payload.get("step_index") or 0),
            layer=normalize_screen(payload.get("layer")) or layer_of(gt_action),
            gt_action=gt_action,
            pred_action=pred_action or None,
            gt_target_item_id=payload.get("gt_target_item_id"),
            gt_target_title=payload.get("gt_target_title"),
            pred_target_item_id=payload.get("pred_target_item_id"),
            pred_target_title=payload.get("pred_target_title"),
            gt_target_alias=payload.get("gt_target_alias"),
            pred_target_alias=payload.get("pred_target_alias"),
            parse_ok=bool(payload.get("parse_ok", True)),
            legal=bool(payload.get("legal", True)),
            target_resolved=bool(payload.get("target_resolved", True)),
            reject_reason=str(payload.get("reject_reason") or ""),
            available_actions=[
                normalize_action(a) for a in (payload.get("available_actions") or ())
            ],
            candidates=[str(v) for v in (payload.get("candidates") or ())],
            ranked_candidates=[str(v) for v in (payload.get("ranked_candidates") or ())],
            candidate_scores={
                str(k): float(v)
                for k, v in (payload.get("candidate_scores") or {}).items()
            },
            scorer=str(payload.get("scorer") or ""),
            raw_output=str(payload.get("raw_output") or ""),
            observation_source_step_index=payload.get("observation_source_step_index"),
            observation_provenance=str(payload.get("observation_provenance") or ""),
            prediction_present=bool(payload.get("prediction_present", True)),
            usage=Usage.from_dict(payload.get("usage")),
        )


@dataclass
class ReplayTrace:
    steps: List[ReplayStep] = field(default_factory=list)
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "replay",
            "model": self.model,
            "steps": [s.to_dict() for s in self.steps],
        }


def write_rollout_traces(path: Path, traces: Iterable[RolloutTrace]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_rollout_traces(path: Path) -> Iterator[RolloutTrace]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield RolloutTrace.from_dict(json.loads(line))


def write_replay_trace(path: Path, trace: ReplayTrace) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for step in trace.steps:
            row = step.to_dict()
            row["model"] = trace.model
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(trace.steps)


def read_replay_trace(path: Path) -> ReplayTrace:
    steps: List[ReplayStep] = []
    model = ""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            model = model or str(row.get("model") or "")
            steps.append(ReplayStep.from_dict(row))
    return ReplayTrace(steps=steps, model=model)


_DECISION_BY_ACTION = {
    "back": "return",
    "add_to_cart": "cart",
    "purchase": "buy",
    "end": "end",
}
TERMINAL_OUTCOMES = ("purchase", "cart_only", "browse_only", "truncated")


@dataclass
class DetailVisit:
    item_id: Optional[str]
    start_index: int
    steps_to_decision: int = 0
    info_to_decision: int = 0
    browse_to_decision: int = 0
    channel_counts: Dict[str, int] = field(default_factory=dict)
    decision: str = "open"
    tail_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detail_visits(trace: RolloutTrace) -> List[DetailVisit]:
    visits: List[DetailVisit] = []
    current: Optional[DetailVisit] = None
    for step in trace.executed_steps:
        if step.layer != "detail":
            current = None
            if step.action == "click":
                current = DetailVisit(item_id=step.target_item_id, start_index=step.index)
                visits.append(current)
            continue
        if current is None:
            current = DetailVisit(item_id=step.target_item_id, start_index=step.index)
            visits.append(current)
        if current.item_id is None and step.target_item_id:
            current.item_id = step.target_item_id
        if current.decision != "open":
            current.tail_steps += 1
        else:
            current.steps_to_decision += 1
            if step.action in INFO_ACQUISITION_ACTIONS:
                current.info_to_decision += 1
                ch = info_channel(step.action)
                if ch:
                    current.channel_counts[ch] = current.channel_counts.get(ch, 0) + 1
            elif step.action in BROWSE_ACTIONS:
                current.browse_to_decision += 1
            dec = _DECISION_BY_ACTION.get(step.action)
            if dec:
                current.decision = dec
        if step.action == "back":
            current = None
    return visits


def terminal_outcome(trace: RolloutTrace) -> str:
    actions = set(trace.actions())
    if "purchase" in actions:
        return "purchase"
    if trace.truncated and not trace.terminated:
        return "truncated"
    if "add_to_cart" in actions:
        return "cart_only"
    return "browse_only"


def session_features(trace: RolloutTrace) -> dict[str, Any]:
    policy_steps = trace.policy_steps
    length = len(policy_steps)
    actions = [s.action for s in policy_steps]
    visits = detail_visits(trace)
    counts = Counter(actions)
    prices = [s.item_price for s in trace.executed_steps if s.item_price is not None]
    categories = [s.item_cate for s in trace.executed_steps if s.item_cate]
    interacted = [s.target_item_id for s in trace.executed_steps if s.target_item_id]
    detail_steps = sum(1 for s in policy_steps if s.layer == "detail")
    decisions = Counter(v.decision for v in visits)
    channel_totals = {
        ch: sum(v.channel_counts.get(ch, 0) for v in visits) for ch in INFO_CHANNELS
    }
    return {
        "session_id": trace.session_id,
        "visitor_id": trace.visitor_id or trace.profile.visitor_id,
        "source": trace.source,
        "rollout_index": trace.rollout_index,
        "length": length,
        "action_counts": dict(counts),
        "detail_step_share": detail_steps / length if length else 0.0,
        "clicked": int("click" in counts),
        "entered_detail": int(bool(visits)),
        "carted": int("add_to_cart" in counts),
        "bought": int("purchase" in counts),
        "click_count": counts.get("click", 0),
        "detail_visit_count": len(visits),
        "return_proportion": counts.get("back", 0) / len(visits) if visits else 0.0,
        "cart_proportion": decisions.get("cart", 0) / len(visits) if visits else 0.0,
        "buy_proportion": decisions.get("buy", 0) / len(visits) if visits else 0.0,
        "info_depths": [v.info_to_decision for v in visits],
        "decision_depths": [v.steps_to_decision for v in visits],
        "mean_info_depth": sum(v.info_to_decision for v in visits) / len(visits)
        if visits
        else 0.0,
        "channel_counts": channel_totals,
        "prices": prices,
        "categories": categories,
        "interacted_item_ids": list(dict.fromkeys(interacted)),
        "terminal_outcome": terminal_outcome(trace),
        "truncated": int(trace.truncated),
        "visits": [v.to_dict() for v in visits],
    }
