"""Replay and rollout runners for UserArena."""
from __future__ import annotations
import json
from pathlib import Path
from recagent.environment import MissingIpvStateProviderError
import re
from runners_state import environment_state
from collections import Counter
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, TextIO, Tuple
from recagent.actions import ACTION_DEPTH, ACTION_GROUPS, ActionPrediction, match_click_target
from examples.userarena.training_free.pages import Session, RolloutEnvironment
from examples.userarena.training_free.pages import LoggedReplayCursor
DEFAULT_SIMPLE_PAGE_SIZE = 5
AGENT_STOP_REJECT_REASON = "agent_stop"


def _agent_stop_reason(policy, prediction: ActionPrediction) -> str:
    """Return an optional policy-side stop after a non-terminal prediction."""
    if prediction.action == "end":
        return ""
    hook = getattr(policy, "agent_stop_reason", None)
    if not callable(hook):
        return ""
    return str(hook() or "").strip()


def _fallback(screen_type: str, available: Tuple[str, ...], raw: str) -> ActionPrediction:
    preferred = "scroll_down" if screen_type == "feed" else "back_home"
    action = preferred if preferred in available else "end"
    return ActionPrediction(
        action=action,
        raw_output=raw,
        is_format_error=True,
        used_fallback=True,
    )


def _levenshtein(left: List[str], right: List[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _sequence_similarity(left: List[str], right: List[str]) -> float:
    denominator = max(len(left), len(right))
    return 1.0 if denominator == 0 else 1.0 - _levenshtein(left, right) / denominator


def _ground_truth(session: Session) -> dict:
    actions = [step.action for step in session.gt_trajectory]
    interacted, clicked = [], []
    target = None
    target_action = None
    target_depth = -1
    current_biz_id = None
    for step in session.gt_trajectory:
        if step.action == "click" and step.clicked_biz_id:
            current_biz_id = str(step.clicked_biz_id)
            clicked.append(current_biz_id)
        biz_id = step.clicked_biz_id or step.biz_id or current_biz_id
        if biz_id and step.action in ACTION_DEPTH:
            interacted.append(str(biz_id))
            depth = ACTION_DEPTH[step.action]
            if depth >= target_depth:
                target, target_action, target_depth = str(biz_id), step.action, depth
    return {
        "actions": actions,
        "groups": [ACTION_GROUPS.get(action, "other") for action in actions],
        "interacted_biz_ids": list(dict.fromkeys(interacted)),
        "clicked_biz_ids": list(dict.fromkeys(clicked)),
        "target_biz_id": target,
        "target_action": target_action,
        "max_depth": max((ACTION_DEPTH.get(action, -1) for action in actions), default=-1),
    }


def _score_session(session: Session, events: List[Tuple[str, Optional[str]]]) -> dict:
    truth = _ground_truth(session)
    actions = [action for action, _ in events]
    biz_ids = [str(biz_id) for action, biz_id in events
               if biz_id and action in ACTION_DEPTH]
    clicked_ids = [str(biz_id) for action, biz_id in events
                   if action == "click" and biz_id]
    agent_groups = [ACTION_GROUPS.get(action, "other") for action in actions]
    gt_ids, agent_ids = set(truth["interacted_biz_ids"]), set(biz_ids)
    union = gt_ids | agent_ids
    gt_clicks, agent_clicks = set(truth["clicked_biz_ids"]), set(clicked_ids)
    click_union = gt_clicks | agent_clicks
    max_depth = max((ACTION_DEPTH.get(action, -1) for action in actions), default=-1)
    agent_target_action = None
    agent_target_biz_id = None
    agent_target_depth = -1
    for action, biz_id in events:
        depth = ACTION_DEPTH.get(action, -1)
        if biz_id and depth >= agent_target_depth:
            agent_target_action, agent_target_biz_id = action, str(biz_id)
            agent_target_depth = depth

    category_match = {"l1": False, "l2": False, "full": False}
    title_fuzzy_match = False
    gt_item = session.get_item(truth["target_biz_id"])
    for biz_id in agent_ids:
        item = session.get_item(biz_id)
        if not item or not gt_item:
            continue
        gt_parts = gt_item.item_cate.split("-") if gt_item.item_cate else []
        item_parts = item.item_cate.split("-") if item.item_cate else []
        if gt_parts and item_parts and gt_parts[:1] == item_parts[:1]:
            category_match["l1"] = True
        if len(gt_parts) >= 2 and len(item_parts) >= 2 and gt_parts[:2] == item_parts[:2]:
            category_match["l2"] = True
        if gt_item.item_cate and gt_item.item_cate == item.item_cate:
            category_match["full"] = True
        if gt_item.item_title and item.item_title and SequenceMatcher(
            None, gt_item.item_title, item.item_title
        ).ratio() >= 0.75:
            title_fuzzy_match = True

    target_hit = truth["target_biz_id"] in agent_ids if truth["target_biz_id"] else None
    return {
        "intent_exact_match": (
            agent_target_action == truth["target_action"]
            and agent_target_biz_id == truth["target_biz_id"]
        ),
        "intent_type_match": agent_target_action == truth["target_action"],
        "item_category_match": category_match,
        "item_title_fuzzy_match": title_fuzzy_match,
        "target_hit": target_hit,
        "depth_pass": max_depth >= truth["max_depth"],
        "clicked_item_jaccard": (
            len(gt_clicks & agent_clicks) / len(click_union) if click_union else 1.0
        ),
        "interacted_item_jaccard": len(gt_ids & agent_ids) / len(union) if union else 1.0,
        "action_sequence_similarity": _sequence_similarity(truth["actions"], actions),
        "action_group_sequence_similarity": _sequence_similarity(truth["groups"], agent_groups),
        "trajectory_length_ratio": len(actions) / max(1, len(truth["actions"])),
        "agent_max_depth": max_depth,
        "gt_max_depth": truth["max_depth"],
        "gt_target_biz_id": truth["target_biz_id"],
        "gt_target_action": truth["target_action"],
        "agent_target_biz_id": agent_target_biz_id,
        "agent_target_action": agent_target_action,
        "gt_interacted_biz_ids": truth["interacted_biz_ids"],
    }


class RolloutRunner:
    """Reset the policy and its memory for each rollout session."""

    def __init__(
        self,
        policy,
        max_steps: int = 20,
        max_invalid_retries: int = 3,
        feed_layout: str = "auto",
        simple_page_size: int = DEFAULT_SIMPLE_PAGE_SIZE,
        layout_manifest=None,
        strict_click: bool = True,
        ipv_state_provider_factory=None,
        aligned_rollout=False,
    ) -> None:
        self.aligned_rollout = aligned_rollout
        self.policy = policy
        self.max_steps = max_steps
        self.max_invalid_retries = max_invalid_retries
        self.feed_layout = feed_layout
        self.simple_page_size = simple_page_size
        self.layout_manifest = layout_manifest
        self.strict_click = strict_click
        self.ipv_state_provider_factory = ipv_state_provider_factory

    def run_session(
        self,
        session: Session,
        trace_file: Optional[TextIO] = None,
        output_file: Optional[TextIO] = None,
        trajectory_file: Optional[TextIO] = None,
    ) -> Tuple[dict, List[dict], List[dict]]:
        """Return the session record, trajectory and policy outputs.

        The trajectory counts executed steps. L0 includes rejected outputs
        in the denominator of the executable action rate.
        """
        self.policy.reset(session)
        ipv_state_provider = (
            self.ipv_state_provider_factory(session)
            if self.ipv_state_provider_factory is not None
            else None
        )
        layout_provider = None
        if self.aligned_rollout:
            layout_provider = session.renderer.page_layout
        env = RolloutEnvironment(
            session, max_steps=self.max_steps,
            feed_layout=self.feed_layout, simple_page_size=self.simple_page_size,
            layout_manifest=self.layout_manifest, strict_click=self.strict_click,
            ipv_state_provider=ipv_state_provider,
            ipv_layout_provider=layout_provider,
            count_invalid_actions=not self.aligned_rollout,
        )
        observation, reset_info = env.reset()
        trajectory: List[dict] = []
        outputs: List[dict] = []
        executed_actions: List[str] = []
        executed_events: List[Tuple[str, Optional[str]]] = []
        interacted_biz_ids: List[str] = []
        invalid_attempts = format_errors = fallback_count = memory_errors = 0
        terminated = truncated = False
        invalid_streak = 0
        agent_stop_reason = ""
        token_start = (
            self.policy.total_input_tokens, self.policy.total_output_tokens,
            self.policy.total_llm_calls,
        )

        def record_output(
            screen: str,
            prediction: ActionPrediction,
            available: Tuple[str, ...],
            visible: List[str],
            usage: Tuple[int, int, int],
            latency_ms: Optional[float],
            executed: bool,
            reject_reason: str = "",
            biz_id: Optional[str] = None,
            agent_stop_reason: str = "",
            validation=None,
            state=None,
        ) -> None:
            row = {
                "session_id": session.session_id,
                "index": len(outputs) + 1,
                "screen_type": screen,
                "action": prediction.action,
                "executed": executed,
                "reject_reason": reject_reason,
                "is_format_error": prediction.is_format_error,
                "used_fallback": prediction.used_fallback,
                "target_biz_id": str(biz_id) if biz_id else None,
                "target_title": prediction.target_title,
                "target_alias": prediction.target_alias,
                "available_actions": list(available),
                "visible_biz_ids": [str(item) for item in visible],
                "raw_output": prediction.raw_output or "",
                "input_tokens": usage[0],
                "output_tokens": usage[1],
                "llm_calls": usage[2],
                "latency_ms": latency_ms,
                "environment_state": dict(state or {}),
            }
            if agent_stop_reason:
                row.update({
                    "agent_stop_reason": agent_stop_reason,
                    "environment_valid": validation.valid,
                    "environment_reject_reason": validation.reason,
                    "resolved_target_alias": validation.resolved_alias,
                    "resolved_rate_id": validation.resolved_rate_id,
                })
            outputs.append(row)
            if output_file is not None:
                output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                output_file.flush()

        while not terminated and not truncated:
            screen_type = observation.screen_type
            visible_titles = [item.item_title for item in observation.visible_items]
            visible_ids = [item.biz_id for item in observation.visible_items]
            available = observation.available_actions
            prediction, raw = self.policy.predict(observation)
            state = environment_state(observation)
            usage = self.policy.last_call_usage
            latency_ms = getattr(self.policy, "last_call_latency_ms", None)

            if self.aligned_rollout and (prediction is None or prediction.used_fallback):
                prediction = ActionPrediction(action="__invalid__", raw_output=raw,
                                              is_format_error=True)
            elif prediction is None:
                prediction = _fallback(screen_type, available, raw)
            format_errors += int(prediction.is_format_error)
            fallback_count += int(prediction.used_fallback)

            agent_stop_reason = _agent_stop_reason(self.policy, prediction)
            if agent_stop_reason:
                validation = env.validate_action(prediction)
                record_output(
                    screen_type,
                    prediction,
                    available,
                    visible_ids,
                    usage,
                    latency_ms,
                    executed=False,
                    reject_reason=validation.reason,
                    biz_id=validation.resolved_biz_id,
                    agent_stop_reason=agent_stop_reason,
                    validation=validation,
                    state=state,
                )
                terminated = True
                if trace_file:
                    trace_file.write(
                        "AGENT_STOP session={} step={} action={} reason={} "
                        "environment_valid={} environment_reason={}\n".format(
                            session.session_id,
                            observation.step_number + 1,
                            prediction.action,
                            agent_stop_reason,
                            validation.valid,
                            validation.reason,
                        )
                    )
                break

            result = env.step(prediction)

            if not result.info.get("valid", True):
                invalid_attempts += 1
                invalid_streak += 1
                reason = str(result.info.get("reason", "") or "invalid")
                if trace_file:
                    trace_file.write(
                        "INVALID session={} step={} action={} reason={}\n".format(
                            session.session_id, observation.step_number + 1,
                            prediction.action, reason,
                        )
                    )
                if result.truncated:
                    record_output(
                        screen_type, prediction, available, visible_ids, usage,
                        latency_ms, executed=False, reject_reason=reason,
                        state=state,
                    )
                    truncated = True
                    break
                if invalid_streak < self.max_invalid_retries:
                    record_output(
                        screen_type, prediction, available, visible_ids, usage,
                        latency_ms, executed=False, reject_reason=reason,
                        state=state,
                    )
                    observation = result.observation
                    continue
                if self.aligned_rollout:
                    record_output(screen_type, prediction, available, visible_ids, usage,
                                  latency_ms, executed=False, reject_reason=reason, state=state)
                    truncated = True
                    break
                prediction = _fallback(
                    result.observation.screen_type,
                    result.observation.available_actions,
                    "[FALLBACK after {} invalid actions] {}".format(
                        self.max_invalid_retries, raw
                    ),
                )
                fallback_count += 1
                result = env.step(prediction)
                invalid_streak = 0
            else:
                invalid_streak = 0

            biz_id = (
                result.info.get("clicked_biz_id")
                or result.info.get("bought_biz_id")
                or result.info.get("carted_biz_id")
                or result.info.get("current_biz_id")
            )
            record_output(
                screen_type, prediction, available, visible_ids, usage, latency_ms,
                executed=True, biz_id=biz_id,
                state=state,
            )
            executed_actions.append(prediction.action)
            executed_events.append((prediction.action, str(biz_id) if biz_id else None))
            if biz_id and prediction.action in ACTION_DEPTH:
                interacted_biz_ids.append(str(biz_id))

            try:
                self.policy.save_executed_action(prediction, result.info)
            except Exception as exc:
                memory_errors += 1
                if trace_file:
                    trace_file.write(
                        "MEMORY_ERROR session={} action={} error={}\n".format(
                            session.session_id, prediction.action, exc
                        )
                    )

            terminated, truncated = result.terminated, result.truncated
            trajectory.append({
                "session_id": session.session_id,
                "step": result.info.get("step_count", len(trajectory) + 1),
                "screen_type": screen_type,
                "feed_layout": env.feed_layout,
                "raw_output": raw,
                "parsed_action": prediction.to_dict(),
                "env_valid": result.info.get("valid", True),
                "clicked_biz_id": result.info.get("clicked_biz_id"),
                "current_biz_id": result.info.get("current_biz_id"),
                "item_biz_id": biz_id,
                "available_actions": list(available),
                "visible_items_titles": visible_titles,
                "visible_items_biz_ids": visible_ids,
                "environment_state": state,
                "reward": result.reward,
                "terminated": terminated,
                "truncated": truncated,
                "is_format_error": prediction.is_format_error,
                "used_fallback": prediction.used_fallback,
                "input_tokens": usage[0],
                "output_tokens": usage[1],
                "llm_calls": usage[2],
                "memory": self.policy.memory_snapshot(),
            })
            if trajectory_file is not None:
                trajectory_file.write(
                    json.dumps(trajectory[-1], ensure_ascii=False) + "\n"
                )
                trajectory_file.flush()
            if trace_file:
                trace_file.write(
                    "session={} step={} screen={} action={} target={} reward={}\n".format(
                        session.session_id, trajectory[-1]["step"], screen_type,
                        prediction.action, biz_id, result.reward,
                    )
                )
            observation = result.observation

        score = _score_session(session, executed_events)
        record = {
            "session_id": session.session_id,
            "termination_reason": (
                AGENT_STOP_REJECT_REASON
                if agent_stop_reason else session.termination_reason
            ),
            "term_type": session.term_type,
            "gt_trajectory_length": len(session.gt_trajectory),
            "agent_trajectory_length": len(trajectory),
            "terminated_normally": terminated,
            "truncated": truncated,
            "format_error_count": format_errors,
            "fallback_count": fallback_count,
            "invalid_attempts": invalid_attempts,
            "memory_error_count": memory_errors,
            "input_tokens": self.policy.total_input_tokens - token_start[0],
            "output_tokens": self.policy.total_output_tokens - token_start[1],
            "llm_calls": self.policy.total_llm_calls - token_start[2],
            "agent_actions": executed_actions,
            "agent_interacted_biz_ids": list(dict.fromkeys(interacted_biz_ids)),
            "bbox_coverage": session.bbox_coverage,
            "feed_layout": env.feed_layout,
            "ipv_products_without_blocks": reset_info.get(
                "ipv_products_without_blocks", 0
            ),
            **score,
        }
        if self.aligned_rollout:
            record["retry_policy"] = {"max_try": self.max_invalid_retries,
                                      "invalid_consumes_action_step": False}
            if invalid_streak >= self.max_invalid_retries:
                record["error"] = "invalid_action_retry_exhausted"
        if agent_stop_reason:
            record["agent_stop_reason"] = agent_stop_reason
        return record, trajectory, outputs


class TeacherForcedReplayRunner:
    """Score policy decisions on logged states while GT alone advances replay."""

    def __init__(
        self,
        policy,
        max_steps: int = 200,
        layout_manifest=None,
        item_ranker: str = "none",
        rank_k: int = 5,
        respect_agent_stop: bool = True,
    ) -> None:
        if item_ranker not in ("none", "logprob", "top-k"):
            raise ValueError("item_ranker must be none, logprob, or top-k")
        if rank_k < 1:
            raise ValueError("rank_k must be positive")
        if item_ranker == "logprob" and not callable(
            getattr(policy.backend, "continuation_logprob", None)
        ):
            raise ValueError("logprob ranker requires an offline vLLM backend")
        self.policy = policy
        self.max_steps = max_steps
        self.layout_manifest = layout_manifest
        self.item_ranker = item_ranker
        self.rank_k = rank_k
        self.respect_agent_stop = respect_agent_stop

    def run_session(
        self,
        session: Session,
        trace_file: Optional[TextIO] = None,
        output_file: Optional[TextIO] = None,
        trajectory_file: Optional[TextIO] = None,
    ) -> Tuple[dict, List[dict], List[dict]]:
        """Return one session record, GT commits, and persisted policy outputs."""

        token_start = (
            self.policy.total_input_tokens,
            self.policy.total_output_tokens,
            self.policy.total_llm_calls,
        )
        outputs: List[dict] = []
        commits: List[dict] = []
        predictions = markers = memory_errors = gt_rejected = 0
        ranked_steps = ranking_input_tokens = ranking_output_tokens = ranking_calls = 0
        policy_rank_input = policy_rank_output = policy_rank_calls = 0
        session_error = ""
        agent_stop_reason = ""
        try:
            self.policy.reset(session)
        except Exception as exc:
            session_error = str(exc)
            return self._session_record(
                session, predictions, markers, memory_errors, gt_rejected,
                {}, token_start, session_error,
            ), commits, outputs

        cursor = LoggedReplayCursor(
            session, max_steps=self.max_steps, layout_manifest=self.layout_manifest
        )
        while (pre_action := cursor.next_pre_action()) is not None:
            if pre_action.replay_only:
                cursor.commit_ground_truth()
                markers += 1
                continue

            prediction = None
            raw = ""
            prediction_error = ""
            prediction_start = (
                self.policy.total_input_tokens,
                self.policy.total_output_tokens,
                self.policy.total_llm_calls,
            )
            try:
                predict_pre_action = getattr(self.policy, "predict_pre_action", None)
                prediction, raw = (predict_pre_action(pre_action) if predict_pre_action is not None
                                   else self.policy.predict(pre_action.observation))
                if prediction is None:
                    prediction = _fallback(
                        pre_action.observation.screen_type,
                        pre_action.available_actions,
                        raw,
                    )
                usage = self.policy.last_call_usage
                latency_ms = getattr(self.policy, "last_call_latency_ms", None)
            except Exception as exc:
                prediction_error = str(exc)
                prediction = _fallback(
                    pre_action.observation.screen_type,
                    pre_action.available_actions,
                    raw,
                )
                usage = (
                    self.policy.total_input_tokens - prediction_start[0],
                    self.policy.total_output_tokens - prediction_start[1],
                    self.policy.total_llm_calls - prediction_start[2],
                )
                latency_ms = getattr(self.policy, "last_call_latency_ms", None)

            ranking = self._rank_visible_items(pre_action) if not prediction_error else {
                "ranked_candidates": [],
                "candidate_scores": {},
                "scorer": "",
                "input_tokens": 0,
                "output_tokens": 0,
                "llm_calls": 0,
                "error": "",
            }
            ranked_steps += int(bool(ranking["ranked_candidates"]))
            ranking_input_tokens += ranking["input_tokens"]
            ranking_output_tokens += ranking["output_tokens"]
            ranking_calls += ranking["llm_calls"]
            policy_rank_usage = ranking.get("_policy_counter_usage", (0, 0, 0))
            policy_rank_input += policy_rank_usage[0]
            policy_rank_output += policy_rank_usage[1]
            policy_rank_calls += policy_rank_usage[2]

            output = {
                "session_id": session.session_id,
                "step_index": pre_action.step_index,
                "screen_type": pre_action.observation.screen_type,
                "raw_output": raw,
                "prediction": prediction.to_dict(),
                "prediction_action": prediction.action,
                "is_format_error": prediction.is_format_error,
                "used_fallback": prediction.used_fallback,
                "target_biz_id": prediction.target_biz_id,
                "target_title": prediction.target_title,
                "target_alias": prediction.target_alias,
                "available_actions": list(pre_action.available_actions),
                "visible_biz_ids": list(pre_action.visible_biz_ids),
                "review_aliases": list(pre_action.review_aliases),
                "observation_source_step_index": pre_action.observation_source_step_index,
                "observation_provenance": pre_action.observation_provenance,
                "scroll_source": pre_action.scroll_source,
                "input_tokens": usage[0],
                "output_tokens": usage[1],
                "llm_calls": usage[2],
                "latency_ms": latency_ms,
                "ranked_candidates": ranking["ranked_candidates"],
                "candidate_scores": ranking["candidate_scores"],
                "scorer": ranking["scorer"],
                "ranking_input_tokens": ranking["input_tokens"],
                "ranking_output_tokens": ranking["output_tokens"],
                "ranking_llm_calls": ranking["llm_calls"],
                "ranking_error": ranking["error"],
                "error": prediction_error,
            }
            outputs.append(output)
            if output_file is not None:
                output_file.write(json.dumps(output, ensure_ascii=False) + "\n")
                output_file.flush()

            commit = cursor.commit_ground_truth()
            gt_rejected += int(not commit.accepted)
            commit_row = {
                "session_id": session.session_id,
                "step_index": pre_action.step_index,
                "screen_type": pre_action.observation.screen_type,
                "gt_action": commit.ground_truth.to_dict(),
                "gt_target_title": commit.ground_truth_title,
                "accepted": commit.accepted,
                "discard_reason": commit.discard_reason,
                "scroll_distance": commit.scroll_distance,
                "scroll_distance_source": commit.scroll_distance_source,
                "review_match_method": commit.review_match_method,
                "observation_source_step_index": pre_action.observation_source_step_index,
                "observation_provenance": pre_action.observation_provenance,
            }
            commits.append(commit_row)
            if trajectory_file is not None:
                trajectory_file.write(json.dumps(commit_row, ensure_ascii=False) + "\n")
                trajectory_file.flush()
            if trace_file is not None:
                trace_file.write(
                    "session={} step={} predicted={} gt={} accepted={}\n".format(
                        session.session_id,
                        pre_action.step_index,
                        prediction.action,
                        commit.ground_truth.action,
                        commit.accepted,
                    )
                )
                trace_file.flush()

            if commit.accepted:
                try:
                    save_gt = getattr(self.policy, "save_ground_truth", None)
                    if save_gt is not None:
                        save_gt(commit)
                    else:
                        self.policy.save_executed_action(
                            commit.ground_truth, commit.result.info
                        )
                except Exception as exc:
                    memory_errors += 1
                    if trace_file is not None:
                        trace_file.write(
                            "MEMORY_ERROR session={} step={} action={} error={}\n".format(
                                session.session_id,
                                pre_action.step_index,
                                commit.ground_truth.action,
                                exc,
                            )
                        )
                        trace_file.flush()
            predictions += 1
            if prediction_error:
                session_error = prediction_error
                break
            agent_stop_reason = (_agent_stop_reason(self.policy, prediction)
                                 if self.respect_agent_stop else "")
            if agent_stop_reason:
                if trace_file is not None:
                    trace_file.write(
                        "AGENT_STOP session={} step={} action={} reason={}\n".format(
                            session.session_id,
                            pre_action.step_index,
                            prediction.action,
                            agent_stop_reason,
                        )
                    )
                    trace_file.flush()
                break

        return self._session_record(
            session, predictions, markers, memory_errors, gt_rejected,
            cursor.discards, token_start, session_error,
            ranked_steps=ranked_steps,
            ranking_input_tokens=ranking_input_tokens,
            ranking_output_tokens=ranking_output_tokens,
            ranking_calls=ranking_calls,
            policy_rank_usage=(policy_rank_input, policy_rank_output, policy_rank_calls),
            agent_stop_reason=agent_stop_reason,
        ), commits, outputs

    def _rank_visible_items(self, pre_action) -> dict:
        blank = {
            "ranked_candidates": [],
            "candidate_scores": {},
            "scorer": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_calls": 0,
            "error": "",
        }
        if self.item_ranker == "none" or pre_action.observation.screen_type != "feed":
            return blank
        items = list(pre_action.observation.visible_items)
        if not items:
            return blank
        prompt = getattr(self.policy, "last_decision_prompt", "")
        if self.item_ranker == "logprob":
            if not prompt:
                return blank
            score = getattr(self.policy.backend, "continuation_logprob", None)
            if not callable(score):
                raise RuntimeError("logprob ranker requires an offline vLLM backend")
            scores = {}
            calls = 0
            try:
                for item in items:
                    if not item.biz_id or not item.item_title:
                        continue
                    total, tokens = score(prompt + "\n[CLICK]:: ", item.item_title)
                    calls += 1
                    if tokens > 0:
                        scores[str(item.biz_id)] = float(total) / tokens
            except Exception as exc:
                blank["llm_calls"] = calls
                blank["error"] = str(exc)
                return blank
            order = [str(item.biz_id) for item in items if item.biz_id]
            ranked = sorted(
                scores,
                key=lambda biz_id: (-scores[biz_id], order.index(biz_id)),
            )
            return {
                "ranked_candidates": ranked,
                "candidate_scores": scores,
                "scorer": "logprob",
                "input_tokens": 0,
                "output_tokens": 0,
                "llm_calls": calls,
                "error": "",
            }

        rank_hook = getattr(self.policy, "rank_visible_items", None)
        if callable(rank_hook):
            counter_start = (
                self.policy.total_input_tokens,
                self.policy.total_output_tokens,
                self.policy.total_llm_calls,
            )
            try:
                hook_result = rank_hook(pre_action, self.rank_k)
            except Exception as exc:
                blank["error"] = str(exc)
                blank["_policy_counter_usage"] = (
                    self.policy.total_input_tokens - counter_start[0],
                    self.policy.total_output_tokens - counter_start[1],
                    self.policy.total_llm_calls - counter_start[2],
                )
                return blank
            policy_counter_usage = (
                self.policy.total_input_tokens - counter_start[0],
                self.policy.total_output_tokens - counter_start[1],
                self.policy.total_llm_calls - counter_start[2],
            )
            payload = (
                hook_result if isinstance(hook_result, dict)
                else {"ranked_candidates": hook_result or []}
            )
            allowed = [str(item.biz_id) for item in items if item.biz_id]
            ranked = []
            for entry in payload.get("ranked_candidates") or payload.get("ranked") or []:
                candidate = str(entry)
                if candidate not in allowed:
                    candidate, _ = match_click_target(candidate, None, items)
                    candidate = str(candidate) if candidate else ""
                if candidate in allowed and candidate not in ranked:
                    ranked.append(candidate)
                if len(ranked) >= self.rank_k:
                    break
            scores = {
                str(key): float(value)
                for key, value in (payload.get("candidate_scores") or {}).items()
                if str(key) in ranked
            }
            if not scores:
                scores = {
                    biz_id: 1.0 / position
                    for position, biz_id in enumerate(ranked, 1)
                }
            return {
                "ranked_candidates": ranked,
                "candidate_scores": scores,
                "scorer": str(payload.get("scorer") or "top_k"),
                "input_tokens": int(payload.get("input_tokens") or 0),
                "output_tokens": int(payload.get("output_tokens") or 0),
                "llm_calls": int(payload.get("llm_calls") or 0),
                "error": str(payload.get("error") or ""),
                "_policy_counter_usage": policy_counter_usage,
            }

        if not prompt:
            return blank
        rank_prompt = prompt + (
            "\n\n现在不要输出动作。请只回答：如果你要点击一个商品，你最想点击哪些？"
            "把当前页面上的商品按点击意愿从高到低排序，最多列出 {} 个，"
            "每行一个，只写商品标题。\n".format(self.rank_k)
        )
        try:
            result = self.policy.backend.generate(rank_prompt)
        except Exception as exc:
            blank["error"] = str(exc)
            blank["llm_calls"] = 1
            return blank
        ranked = []
        for line in result.text.splitlines():
            title = re.sub(r"^\s*(?:\d+[.)、]|[-*•])\s*", "", line).strip()
            title = title.strip("`\\\"'“”")
            if not title:
                continue
            biz_id, _ = match_click_target(title, None, items)
            if biz_id and biz_id not in ranked:
                ranked.append(str(biz_id))
            if len(ranked) >= self.rank_k:
                break
        return {
            "ranked_candidates": ranked,
            "candidate_scores": {
                biz_id: 1.0 / position for position, biz_id in enumerate(ranked, 1)
            },
            "scorer": "top_k",
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "llm_calls": 1,
            "error": "",
        }

    def _session_record(
        self,
        session: Session,
        predictions: int,
        markers: int,
        memory_errors: int,
        gt_rejected: int,
        discards: dict,
        token_start: Tuple[int, int, int],
        error: str,
        ranked_steps: int = 0,
        ranking_input_tokens: int = 0,
        ranking_output_tokens: int = 0,
        ranking_calls: int = 0,
        policy_rank_usage: Tuple[int, int, int] = (0, 0, 0),
        agent_stop_reason: str = "",
    ) -> dict:
        record = {
            "session_id": session.session_id,
            "gt_trajectory_length": len(session.gt_trajectory),
            "prediction_count": predictions,
            "replay_only_markers": markers,
            "skipped_by_reason": dict(discards),
            "skipped_ground_truth": sum(discards.values()),
            "gt_rejected": gt_rejected,
            "memory_error_count": memory_errors,
            "ranked_steps": ranked_steps,
            "ranking_input_tokens": ranking_input_tokens,
            "ranking_output_tokens": ranking_output_tokens,
            "ranking_llm_calls": ranking_calls,
            "input_tokens": (
                self.policy.total_input_tokens - token_start[0] - policy_rank_usage[0]
            ),
            "output_tokens": (
                self.policy.total_output_tokens - token_start[1] - policy_rank_usage[1]
            ),
            "llm_calls": (
                self.policy.total_llm_calls - token_start[2] - policy_rank_usage[2]
            ),
        }
        if error:
            record["error"] = error
        if agent_stop_reason:
            record["agent_stop_reason"] = agent_stop_reason
        return record


def aggregate_replay_session_records(records: Iterable[dict]) -> dict:
    """Runner-local counts only; official replay metrics come from evaluation/."""
    rows = list(records)
    return {
        "sessions": len(rows),
        "successful_sessions": sum(not row.get("error") for row in rows),
        "failed_sessions": sum(bool(row.get("error")) for row in rows),
        "model_outputs": sum(row.get("prediction_count", 0) for row in rows),
        "replay_only_markers": sum(row.get("replay_only_markers", 0) for row in rows),
        "skipped_ground_truth": sum(row.get("skipped_ground_truth", 0) for row in rows),
        "gt_rejected": sum(row.get("gt_rejected", 0) for row in rows),
        "memory_errors": sum(row.get("memory_error_count", 0) for row in rows),
        "ranked_steps": sum(row.get("ranked_steps", 0) for row in rows),
        "ranking_input_tokens": sum(row.get("ranking_input_tokens", 0) for row in rows),
        "ranking_output_tokens": sum(row.get("ranking_output_tokens", 0) for row in rows),
        "ranking_llm_calls": sum(row.get("ranking_llm_calls", 0) for row in rows),
        "input_tokens": sum(row.get("input_tokens", 0) for row in rows),
        "output_tokens": sum(row.get("output_tokens", 0) for row in rows),
        "llm_calls": sum(row.get("llm_calls", 0) for row in rows),
    }


def run_replay_evaluation(
    policy,
    sessions: Iterable[Session],
    output_dir: Path,
    max_steps: int = 200,
    layout_manifest=None,
    item_ranker: str = "none",
    rank_k: int = 5,
    respect_agent_stop: bool = True,
) -> dict:
    """Write a keyed teacher-forced replay run without computing official L0/L1."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(sessions)
    runner = TeacherForcedReplayRunner(
        policy,
        max_steps=max_steps,
        layout_manifest=layout_manifest,
        item_ranker=item_ranker,
        rank_k=rank_k,
        respect_agent_stop=respect_agent_stop,
    )
    session_records = []
    with (output_dir / "replay_sessions.jsonl").open("w", encoding="utf-8") as sf, \
         (output_dir / "replay_outputs.jsonl").open("w", encoding="utf-8") as of, \
         (output_dir / "replay_trajectory.jsonl").open("w", encoding="utf-8") as tf, \
         (output_dir / "replay_trace.log").open("w", encoding="utf-8") as trace:
        for index, session in enumerate(rows):
            try:
                record, _, _ = runner.run_session(session, trace, of, tf)
            except Exception as exc:
                record = {
                    "session_id": session.session_id,
                    "gt_trajectory_length": len(session.gt_trajectory),
                    "prediction_count": 0,
                    "error": str(exc),
                }
            session_records.append(record)
            sf.write(json.dumps(record, ensure_ascii=False) + "\n")
            sf.flush()
            (output_dir / "progress.json").write_text(json.dumps({
                "completed": index + 1,
                "total": len(rows),
                "current_session": session.session_id,
            }, ensure_ascii=False), encoding="utf-8")
    metrics = aggregate_replay_session_records(session_records)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def aggregate_session_records(records: Iterable[dict]) -> dict:
    rows = list(records)
    successful = [row for row in rows if not row.get("error")]
    def mean(key: str, subset=None) -> float:
        source = successful if subset is None else subset
        values = [row[key] for row in source if row.get(key) is not None]
        return sum(values) / len(values) if values else 0.0
    def mean_category(level: str) -> float:
        values = [
            row["item_category_match"][level] for row in successful
            if row.get("item_category_match") is not None
        ]
        return sum(values) / len(values) if values else 0.0
    target_rows = [row for row in successful if row.get("target_hit") is not None]
    feed_layout_counts = Counter(
        row.get("feed_layout", "unknown") for row in successful
    )
    return {
        "sessions": len(rows),
        "successful_sessions": len(successful),
        "failed_sessions": len(rows) - len(successful),
        "feed_layout_counts": dict(feed_layout_counts),
        "target_hit_rate": mean("target_hit", target_rows),
        "depth_pass_rate": mean("depth_pass"),
        "intent_exact_match": mean("intent_exact_match"),
        "intent_type_match": mean("intent_type_match"),
        "item_category_l1_match": mean_category("l1"),
        "item_category_l2_match": mean_category("l2"),
        "item_category_full_match": mean_category("full"),
        "item_title_fuzzy_match": mean("item_title_fuzzy_match"),
        "clicked_item_jaccard": mean("clicked_item_jaccard"),
        "interacted_item_jaccard": mean("interacted_item_jaccard"),
        "action_sequence_similarity": mean("action_sequence_similarity"),
        "action_group_sequence_similarity": mean("action_group_sequence_similarity"),
        "trajectory_length_ratio": mean("trajectory_length_ratio"),
        "format_error_rate": (
            sum(row.get("format_error_count", 0) for row in successful)
            / max(1, sum(row.get("agent_trajectory_length", 0) for row in successful))
        ),
        "fallback_rate": (
            sum(row.get("fallback_count", 0) for row in successful)
            / max(1, sum(row.get("agent_trajectory_length", 0) for row in successful))
        ),
        "invalid_attempts": sum(row.get("invalid_attempts", 0) for row in successful),
        "input_tokens": sum(row.get("input_tokens", 0) for row in successful),
        "output_tokens": sum(row.get("output_tokens", 0) for row in successful),
        "llm_calls": sum(row.get("llm_calls", 0) for row in successful),
    }


def run_evaluation(
    policy,
    sessions: Iterable[Session],
    output_dir: Path,
    max_steps: int = 20,
    max_invalid_retries: int = 3,
    feed_layout: str = "auto",
    simple_page_size: int = DEFAULT_SIMPLE_PAGE_SIZE,
    layout_manifest=None,
    ipv_state_provider_factory=None,
    aligned_rollout=False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(sessions)
    runner = RolloutRunner(
        policy, max_steps, max_invalid_retries,
        feed_layout=feed_layout, simple_page_size=simple_page_size,
        layout_manifest=layout_manifest,
        ipv_state_provider_factory=ipv_state_provider_factory,
        aligned_rollout=aligned_rollout,
    )
    session_records = []
    with (output_dir / "eval_sessions.jsonl").open("w", encoding="utf-8") as sf, \
         (output_dir / "eval_trajectory.jsonl").open("w", encoding="utf-8") as tf, \
         (output_dir / "eval_outputs.jsonl").open("w", encoding="utf-8") as of, \
         (output_dir / "eval_trace.log").open("w", encoding="utf-8") as trace:
        for index, session in enumerate(rows):
            try:
                record, _, _ = runner.run_session(session, trace, of, tf)
            except MissingIpvStateProviderError:
                raise
            except Exception as exc:
                record = {
                    "session_id": session.session_id,
                    "gt_trajectory_length": len(session.gt_trajectory),
                    "agent_trajectory_length": 0,
                    "error": str(exc),
                }
            session_records.append(record)
            sf.write(json.dumps(record, ensure_ascii=False) + "\n")
            sf.flush(); tf.flush(); of.flush(); trace.flush()
            (output_dir / "progress.json").write_text(json.dumps({
                "completed": index + 1, "total": len(rows),
                "current_session": session.session_id,
            }, ensure_ascii=False), encoding="utf-8")
    metrics = aggregate_session_records(session_records)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def reject_total_inference_failure(infer: Path) -> None:
    path = infer / "metrics.json"
    if not path.is_file():
        return
    metrics = json.loads(path.read_text())
    sessions = int(metrics.get("sessions") or 0)
    failed = int(metrics.get("failed_sessions") or 0)
    calls = int(metrics.get("llm_calls") or 0)
    if sessions and failed == sessions and calls == 0:
        raise RuntimeError(
            "all inference sessions failed before any model call; refusing to publish"
        )
