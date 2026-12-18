"""Convert native policy outputs into UserArena traces."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from evaluation.reference import _item_facts, profile_from_session
from evaluation.trace import ReplayStep, RolloutStep, RolloutTrace, Usage, UserProfile
from simulator import actions as reject
from simulator.actions import layer_of
from simulator.replay import ReplayCommit, ReplayPreAction
from recagent.actions import ACTIONS, match_click_target, normalize_action, parse_prediction
from examples.userarena.training_free.pages import Session, LoggedReplayCursor


def _step_from_output(payload: dict, position: int, session: Optional[Session]) -> RolloutStep:
    action = str(payload.get("action") or "")
    screen = str(payload.get("screen_type") or "")
    layer = "ipv" if screen == "ipv" else ("feed" if screen == "feed" else layer_of(action))
    executed = bool(payload.get("executed", True))
    reject_reason = str(payload.get("reject_reason") or "")
    biz_id = payload.get("target_biz_id")
    price, category = _item_facts(session, biz_id) if session else (None, "")
    used_fallback = bool(payload.get("used_fallback"))
    if used_fallback:
        reject_reason = 'fallback_substituted'
    elif payload.get("is_format_error"):
        reject_reason = 'parse_failure'
    else:
        reject_reason = reject.classify(reject_reason)
    parse_ok, legal, target_resolved = reject.gates(reject_reason)
    return RolloutStep(
        index=position,
        layer=layer,
        action=action,
        executed=executed,
        parse_ok=parse_ok,
        legal=legal,
        target_resolved=target_resolved,
        reject_reason=reject_reason,
        target_item_id=str(biz_id) if biz_id else None,
        target_title=str(payload.get("target_title") or ""),
        target_alias=payload.get("target_alias"),
        item_price=price,
        item_cate=category,
        available_actions=list(payload.get("available_actions") or []),
        visible_item_ids=[str(v) for v in (payload.get("visible_biz_ids") or [])],
        environment_state=dict(payload.get("environment_state") or {}),
        raw_output=str(payload.get("raw_output") or ""),
        usage=Usage(
            input_tokens=int(payload.get("input_tokens") or 0),
            output_tokens=int(payload.get("output_tokens") or 0),
            llm_calls=int(payload.get("llm_calls") or 0),
            latency_ms=payload.get("latency_ms"),
        ),
    )


def load_episode_status(sessions_path: Path) -> Dict[str, dict]:
    """Read episode endings and errors from eval_sessions.jsonl.

    The action log alone cannot distinguish budget and environment truncation.
    """
    status: Dict[str, dict] = {}
    path = Path(sessions_path)
    if not path.exists():
        return status
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            session_id = str(payload.get("session_id") or "").strip()
            if not session_id or session_id in status:
                raise ValueError("missing or duplicate rollout session_id in status file")
            status[session_id] = {
                "terminated": bool(payload.get("terminated_normally")),
                "truncated": bool(payload.get("truncated")),
                "error": str(payload.get("error") or ""),
            }
    return status


def sim_traces(
    outputs_path: Path,
    sessions: Optional[Dict[str, Session]] = None,
    episode_status: Optional[Dict[str, dict]] = None,
    rollout_index: int = 0,
    model: str = "",
    allow_missing_outputs: bool = False,
) -> List[RolloutTrace]:
    """Build rollout traces from eval_outputs.jsonl.

    Sessions supply prices and categories for L3. Without episode status,
    only an executed ``end`` counts as a normal ending. Sessions with status
    but no outputs count as zero-step truncations in session-level metrics
    and contribute no steps to step-level metrics.
    """
    catalogue: Dict[str, Session] = dict(sessions or {})
    status = dict(episode_status or {})
    grouped: Dict[str, List[dict]] = {}
    order: List[str] = []
    from contextlib import nullcontext
    source = Path(outputs_path)
    stream = (nullcontext(()) if allow_missing_outputs and not source.exists()
              else source.open("r", encoding="utf-8"))
    with stream as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            session_id = str(payload.get("session_id") or "")
            if session_id not in grouped:
                grouped[session_id] = []
                order.append(session_id)
            grouped[session_id].append(payload)
    order.extend(session_id for session_id in status if session_id not in grouped)

    traces: List[RolloutTrace] = []
    for session_id in order:
        payloads = grouped.get(session_id, [])
        session = catalogue.get(session_id)
        steps = [
            _step_from_output(payload, position, session)
            for position, payload in enumerate(payloads, 1)
        ]
        executed = [step for step in steps if step.executed]
        ended_explicitly = bool(executed) and executed[-1].action == "end"
        record = status.get(session_id)
        error = record["error"] if record is not None else ""
        if record is not None:
            terminated = record["terminated"]
            truncated = record["truncated"]
            reason = error or ("terminated" if terminated else "truncated")
        else:
            terminated = ended_explicitly
            truncated = not ended_explicitly
            reason = "end" if ended_explicitly else "unknown"
        if error:
            terminated, truncated = False, True
        if not payloads:
            error = error or "no_outputs"
            terminated, truncated = False, True
        traces.append(RolloutTrace(
            session_id=session_id,
            source="sim",
            rollout_index=rollout_index,
            visitor_id=str(session.visitor_id) if session else "",
            profile=profile_from_session(session) if session else UserProfile(),
            steps=steps,
            terminated=terminated,
            truncated=truncated,
            termination_reason=reason,
            max_steps=len(executed),
            model=model,
            error=error,
        ))
    return traces


@dataclass(frozen=True)
class _ReplayState:
    session: Session
    pre_action: ReplayPreAction
    commit: ReplayCommit

    @property
    def key(self) -> tuple:
        return self.session.session_id, self.pre_action.step_index


def _validate_replay_output(payload: dict, state: _ReplayState) -> None:
    pre = state.pre_action
    expected = {
        "screen_type": pre.observation.screen_type,
        "available_actions": list(pre.available_actions),
        "visible_biz_ids": list(pre.visible_biz_ids),
        "review_aliases": list(pre.review_aliases),
        "observation_source_step_index": pre.observation_source_step_index,
        "observation_provenance": pre.observation_provenance,
        "scroll_source": pre.scroll_source,
    }
    for field, value in expected.items():
        if field in payload and payload[field] != value:
            raise ValueError(
                "replay output {} disagrees with reconstructed {}: {!r} != {!r}".format(
                    state.key, field, payload[field], value
                )
            )


def _replay_click_target(
    payload: dict, state: _ReplayState
) -> tuple[Optional[str], Optional[str]]:
    title = str(payload.get("target_title") or "").strip()
    biz_id = str(payload.get("target_biz_id") or "").strip()
    resolved, matched_title = match_click_target(
        title or None, biz_id or None, state.pre_action.observation.visible_items
    )
    if resolved:
        return str(resolved), matched_title
    for item in state.session.feed_items:
        if biz_id and str(item.biz_id) == biz_id:
            return biz_id, str(item.item_title)
    for item in state.session.feed_items:
        if title and str(item.item_title).strip() == title:
            return str(item.biz_id), title
    return None, title or None


def _ranked_candidates(payload: dict, state: _ReplayState) -> List[str]:
    visible = list(state.pre_action.visible_biz_ids)
    visible_set = set(visible)
    titles = {
        str(item.item_title): str(item.biz_id)
        for item in state.pre_action.observation.visible_items
        if item.biz_id and item.item_title
    }
    ranked: List[str] = []
    for entry in payload.get("ranked_candidates") or []:
        text = str(entry).strip()
        if not text:
            continue
        biz_id = text if text in visible_set else titles.get(text)
        if biz_id is None:
            raise ValueError(
                "ranked candidate outside pre-action exposure set: {}".format(text)
            )
        if biz_id not in ranked:
            ranked.append(biz_id)
    return ranked


def _candidate_scores(payload: dict, candidates: Sequence[str]) -> Dict[str, float]:
    candidate_set = set(candidates)
    scores: Dict[str, float] = {}
    for key, value in (payload.get("candidate_scores") or {}).items():
        text = str(key)
        if text not in candidate_set:
            raise ValueError("candidate score outside pre-action exposure set: {}".format(text))
        scores[text] = float(value)
    return scores


def _prediction_fields(payload: dict, state: _ReplayState) -> tuple:
    prediction = payload.get("prediction") or {}
    action_value = payload.get("prediction_action") or prediction.get("type")
    pred_action = normalize_action(action_value)
    raw = str(payload.get("raw_output") or "")
    used_fallback = bool(payload.get("used_fallback"))
    is_format_error = bool(payload.get("is_format_error"))
    reason = ""
    if used_fallback:
        reason = 'fallback_substituted'
    elif is_format_error or not raw:
        reason = 'parse_failure'
    elif pred_action is None:
        reason = 'unknown_action'
    elif pred_action not in ACTIONS:
        reason = 'unknown_action'
    elif pred_action not in state.pre_action.available_actions:
        reason = 'illegal_in_state'

    pred_biz_id: Optional[str] = None
    pred_title: Optional[str] = None
    pred_alias: Optional[str] = None
    if not reason and pred_action == "click":
        pred_biz_id, pred_title = _replay_click_target(payload, state)
        if not pred_biz_id:
            reason = 'target_unresolved'
    elif not reason and pred_action == "ipv_click_comment":
        pred_alias = payload.get("target_alias")
        if pred_alias is None:
            parsed = parse_prediction(
                raw,
                state.pre_action.available_actions,
                state.pre_action.observation.visible_items,
                ipv_viewport_height=state.pre_action.observation.scroll_viewport_height,
            )
            pred_alias = parsed.target_alias if parsed is not None else None
        if state.pre_action.review_aliases and pred_alias not in state.pre_action.review_aliases:
            reason = 'target_unresolved'
    return pred_action, pred_biz_id, pred_title, pred_alias, reason


def _replay_step(state: _ReplayState, payload: Optional[dict]) -> ReplayStep:
    present = payload is not None
    payload = payload or {}
    if present:
        _validate_replay_output(payload, state)
    pred_action, pred_biz_id, pred_title, pred_alias, reason = _prediction_fields(
        payload, state
    )
    parse_ok, legal, target_resolved = reject.gates(reason)
    gt = state.commit.ground_truth
    candidates = list(state.pre_action.visible_biz_ids)
    return ReplayStep(
        session_id=state.session.session_id,
        step_index=state.pre_action.step_index,
        layer=(
            state.pre_action.observation.screen_type
            if state.pre_action.observation.screen_type in ("feed", "ipv")
            else layer_of(gt.action)
        ),
        gt_action=gt.action,
        pred_action=pred_action,
        gt_target_item_id=gt.target_biz_id if gt.action == "click" else None,
        gt_target_title=(
            state.commit.ground_truth_title if gt.action == "click" else ""
        ),
        pred_target_item_id=pred_biz_id,
        pred_target_title=pred_title,
        gt_target_alias=gt.target_alias if gt.action == "ipv_click_comment" else None,
        pred_target_alias=pred_alias,
        parse_ok=parse_ok,
        legal=legal,
        target_resolved=target_resolved,
        reject_reason=reason,
        available_actions=list(state.pre_action.available_actions),
        candidates=candidates,
        ranked_candidates=_ranked_candidates(payload, state),
        candidate_scores=_candidate_scores(payload, candidates),
        scorer=str(payload.get("scorer") or ""),
        raw_output=str(payload.get("raw_output") or ""),
        observation_source_step_index=state.pre_action.observation_source_step_index,
        observation_provenance=state.pre_action.observation_provenance,
        prediction_present=present,
        usage=Usage(
            input_tokens=int(payload.get("input_tokens") or 0),
            output_tokens=int(payload.get("output_tokens") or 0),
            llm_calls=int(payload.get("llm_calls") or 0),
            latency_ms=payload.get("latency_ms"),
        ),
    )


def replay_steps(session, outputs):
    by_index = {}
    for output in outputs:
        index = output["step_index"]
        if output["session_id"] != session.session_id or index in by_index:
            raise ValueError("unexpected or duplicate replay output")
        by_index[index] = output
    cursor = LoggedReplayCursor(session, max_steps=200)
    while (pre := cursor.next_pre_action()) is not None:
        commit = cursor.commit_ground_truth()
        if not pre.replay_only:
            state = _ReplayState(session, pre, commit)
            yield _replay_step(state, by_index.pop(pre.step_index, None))
    if by_index:
        raise ValueError("replay outputs absent from public pre-action states")
