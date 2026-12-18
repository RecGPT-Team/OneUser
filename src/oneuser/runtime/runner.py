"""Run simulations and dispatch experiments by configuration mode."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from oneuser.config import (
    Config,
    assemble,
    config_manifest,
    dump_json,
    load_config,
)
from oneuser.datasets import (
    iter_bbox_sessions,
    load_catalog_session,
    load_logged_sessions,
    load_multiturn_sessions,
)
from oneuser.environment import InteractiveEnvironment
from oneuser.environment.actions import (
    ALL_ACTIONS,
    classify_rejection,
    match_click_target,
    normalize_action,
    rejection_gates,
)
from oneuser.evaluation import (
    Evaluator,
    ReplayInput,
    ReplayStep,
    ReplayTrace,
    RolloutInput,
    RolloutStep,
    RolloutTrace,
    write_replay_trace,
    write_rollout_traces,
)
from oneuser.evaluation.reference import profile_from_session
from oneuser.evaluation.trace import parse_price
from oneuser.simulator.api import UserSimulator
from oneuser.types import Action, Decision, Observation, SessionData, Transition, UserContext
from .replay import ReplayCursor


@dataclass(frozen=True)
class RunResult:
    traces: Path
    manifest: Path
    canonical_traces: Optional[Path] = None


def _resolve_step_item_metadata(
    session: SessionData,
    before: Observation,
    decision: Decision,
    step: Transition,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[float], str]:
    target_id: Optional[str] = None
    target_title: Optional[str] = None
    target_alias: Optional[str] = None

    for ev in step.events:
        if ev.get("item_id"):
            target_id = str(ev["item_id"])
        if ev.get("item_title"):
            target_title = str(ev["item_title"])
        if ev.get("alias"):
            target_alias = str(ev["alias"])

    if not target_id and before.page == "detail":
        cid = before.state.get("current_item_id")
        if cid:
            target_id = str(cid)

    if decision.action is not None:
        args = decision.action.arguments
        if not target_id and args.get("item_id"):
            target_id = str(args["item_id"])
        if not target_title and (args.get("title") or args.get("target")):
            if decision.action.name != "click_review":
                target_title = str(args.get("title") or args.get("target"))
        if not target_alias and decision.action.name == "click_review" and args.get("target"):
            target_alias = str(args["target"])

    prod = session.get_product(target_id) if target_id else None
    if prod and not target_title:
        target_title = prod.title
    price = parse_price(prod.price) if prod else None
    cate = str(prod.category or "") if prod else ""
    return target_id, target_title, target_alias, price, cate


def _validate_replay_prediction(
    env: InteractiveEnvironment,
    decision: Decision,
    available_names: Sequence[str],
) -> Tuple[Optional[str], bool, bool, bool, str, Optional[str], Optional[str], Optional[str]]:
    if decision.action is None:
        return (None, False, False, False, "parse_failure", None, None, None)

    act_name = normalize_action(decision.action.name)
    args = decision.action.arguments
    if act_name not in ALL_ACTIONS:
        return (act_name, True, False, False, "unknown_action", None, None, None)
    if act_name not in available_names:
        return (act_name, True, False, False, "illegal_in_state", None, None, None)

    pred_id: Optional[str] = None
    pred_title: Optional[str] = None
    pred_alias: Optional[str] = None

    if act_name == "click":
        if "x" in args and "y" in args and env.layout is not None:
            hit = env.layout.hit_test(args["x"], args["y"], env.scroll_y, normalized=False)
            if hit is None:
                return (act_name, True, True, False, "target_unresolved", None, None, None)
            pred_id, pred_title = hit.item_id, hit.title
        else:
            matched_id, matched_title = match_click_target(
                str(args["title"]) if args.get("title") else None,
                str(args["item_id"]) if args.get("item_id") else None,
                env.visible_items,
            )
            if not matched_id:
                return (act_name, True, True, False, "target_unresolved", None, None, None)
            pred_id, pred_title = matched_id, matched_title
    elif act_name == "click_review":
        alias = str(args.get("target") or "").strip()
        if not alias or alias not in set(env.visible_review_aliases()):
            return (act_name, True, True, False, "target_unresolved", None, None, None)
        pred_alias = alias
    elif act_name in ("scroll_down", "scroll_up", "detail_scroll_down", "detail_scroll_up"):
        if "distance" in args:
            try:
                env._resolve_scroll_distance(act_name, args)
            except ValueError:
                return (act_name, True, True, False, "target_unresolved", None, None, None)
    return (act_name, True, True, True, "", pred_id, pred_title, pred_alias)


class SessionRunner:
    """Run a simulator in closed-loop rollout or replay a recorded session."""

    def __init__(self, simulator: UserSimulator, env: InteractiveEnvironment) -> None:
        self.simulator = simulator
        self.env = env

    def rollout_session(
        self,
        session: SessionData,
        *,
        seed: int = 42,
        max_attempts: int = 20,
        model_label: str = "",
    ) -> Tuple[RolloutTrace, List[Dict[str, Any]]]:
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.env.max_steps = max_attempts
        self.simulator.reset(session.user, seed=seed)
        obs = self.env.reset(session, seed=seed)

        rollout_steps: List[RolloutStep] = []
        episode_rows: List[Dict[str, Any]] = []
        last_step: Optional[Transition] = None

        for attempt in range(1, max_attempts + 1):
            actions = self.env.available_actions()
            sim_obs = obs.simulator_view(self.env.modality)
            decision = self.simulator.act(sim_obs, actions)

            if decision.action is None:
                step = Transition(
                    observation=obs,
                    executed=None,
                    events=(),
                    reject_reason="unparseable response",
                    terminated=False,
                    truncated=False,
                    info={"valid": False, "reason": "parse_failure"},
                )
            else:
                step = self.env.step(decision.action)

            if attempt == max_attempts and not (step.terminated or step.truncated):
                step = replace(step, truncated=True)

            self.simulator.observe(sim_obs, decision, step.simulator_view(self.env.modality))

            avail_names = [a.name for a in actions]
            req_action = decision.action.name if decision.action is not None else "__invalid__"
            if decision.action is None:
                canon_reason = "parse_failure"
            elif req_action not in ALL_ACTIONS and req_action not in avail_names:
                canon_reason = "unknown_action"
            elif req_action not in avail_names:
                canon_reason = "illegal_in_state"
            elif step.reject_reason:
                canon_reason = classify_rejection(step.reject_reason)
            else:
                canon_reason = ""
            parse_ok, legal, target_resolved = rejection_gates(canon_reason)

            t_id, t_title, t_alias, price, cate = _resolve_step_item_metadata(
                session, obs, decision, step
            )
            env_state = {
                "screen_type": obs.page,
                "scroll_y": int(obs.state.get("scroll_y", 0)),
                "viewport_number": float(obs.state.get("viewport_number", 1.0)),
            }

            rollout_steps.append(
                RolloutStep(
                    index=attempt,
                    layer=obs.page,
                    action=req_action,
                    executed=(step.executed is not None and not canon_reason),
                    parse_ok=parse_ok,
                    legal=legal,
                    target_resolved=target_resolved,
                    reject_reason=canon_reason,
                    target_item_id=t_id,
                    target_title=t_title,
                    target_alias=t_alias,
                    item_price=price,
                    item_cate=cate,
                    available_actions=avail_names,
                    visible_item_ids=list(obs.state.get("visible_item_ids", ())),
                    environment_state=env_state,
                    raw_output=decision.raw_output,
                    thought=decision.thought,
                    events=[dict(e) for e in step.events],
                    usage=decision.usage,
                )
            )
            episode_rows.append(
                {
                    "session_id": session.session_id,
                    "attempt": attempt,
                    "before": asdict(obs),
                    "available": [asdict(a) for a in actions],
                    "decision": asdict(decision),
                    "result": asdict(step),
                }
            )

            obs = step.observation
            last_step = step
            if step.terminated or step.truncated:
                break

        terminated = bool(last_step and last_step.terminated)
        truncated = bool(last_step and last_step.truncated)
        term_reason = (
            "end"
            if terminated
            else ("max_steps" if truncated else "")
        )
        trace = RolloutTrace(
            session_id=session.session_id,
            source="sim",
            rollout_index=0,
            visitor_id=session.user.visitor_id,
            profile=profile_from_session(session),
            steps=rollout_steps,
            terminated=terminated,
            truncated=truncated,
            termination_reason=term_reason,
            max_steps=max_attempts,
            model=model_label,
        )
        return trace, episode_rows

    def replay_session(
        self,
        session: SessionData,
        *,
        seed: int = 42,
    ) -> List[ReplayStep]:
        self.simulator.reset(session.user, seed=seed)
        cursor = ReplayCursor(
            session,
            modality=self.env.modality,
            enabled_actions=self.env._explicit_actions,
            image_store=self.env.renderer.image_store,
        )
        steps: List[ReplayStep] = []
        while (pre := cursor.next_pre_action()) is not None:
            if pre.replay_only:
                cursor.commit_ground_truth()
                continue
            sim_obs = pre.observation.simulator_view(self.env.modality)
            decision = self.simulator.act(sim_obs, pre.action_specs)
            (
                pred_act,
                parse_ok,
                legal,
                target_ok,
                reason,
                pred_id,
                pred_title,
                pred_alias,
            ) = _validate_replay_prediction(
                cursor.env, decision, pre.available_actions
            )
            commit = cursor.commit_ground_truth()
            if commit.accepted or commit.retain_record_on_reject:
                gt_act = commit.ground_truth.name if commit.ground_truth else ""
                steps.append(
                    ReplayStep(
                        session_id=session.session_id,
                        step_index=pre.step_index,
                        layer=pre.observation.page,
                        gt_action=gt_act,
                        pred_action=pred_act,
                        gt_target_item_id=commit.ground_truth_item_id,
                        gt_target_title=commit.ground_truth_title or None,
                        pred_target_item_id=pred_id,
                        pred_target_title=pred_title,
                        gt_target_alias=commit.ground_truth_alias,
                        pred_target_alias=pred_alias,
                        parse_ok=parse_ok,
                        legal=legal,
                        target_resolved=target_ok,
                        reject_reason=reason,
                        available_actions=list(pre.available_actions),
                        candidates=list(pre.visible_item_ids),
                        raw_output=decision.raw_output,
                        observation_provenance=pre.observation_provenance,
                        usage=decision.usage,
                    )
                )
            if commit.result is not None and commit.accepted:
                gt_decision = Decision(
                    raw_output="",
                    action=commit.ground_truth,
                    thought="",
                )
                self.simulator.observe(
                    sim_obs,
                    gt_decision,
                    commit.result.simulator_view(self.env.modality),
                )
        return steps


def load_sessions_from_config(config: Config) -> List[SessionData]:
    if config.dataset == "catalog":
        user = UserContext(
            attributes=config.attributes or {},
            click_history=config.click_history,
            purchase_history=config.purchase_history,
        )
        sid = str(config.session_key[-1]) if config.session_key else "session-01"
        return [
            load_catalog_session(
                config.scene_assets,
                feed_layout=config.feed_layout,
                session_id=sid,
                user=user,
            )
        ]
    if config.dataset == "logged":
        if config.data_path is None:
            raise ValueError("logged dataset requires data_path in config")
        return load_logged_sessions(
            config.data_path,
            schema=config.data_schema,
            image_root=config.image_root,
            max_sessions=config.max_sessions,
            skip_defective=True,
        )
    if config.dataset == "bbox_gui":
        if config.data_path is None:
            raise ValueError("bbox_gui dataset requires data_path in config")
        return list(
            iter_bbox_sessions(
                config.data_path,
                image_root=config.image_root,
                max_sessions=config.max_sessions,
                skip_defective=True,
            )
        )
    if config.dataset == "multiturn":
        if config.data_path is None:
            raise ValueError("multiturn dataset requires data_path in config")
        sessions = load_multiturn_sessions(
            config.data_path, image_root=config.image_root
        )
        return sessions[: config.max_sessions] if config.max_sessions else sessions
    raise ValueError(f"Unknown dataset type: {config.dataset}")


def run_rollout(config: Config, *, output_dir: Path | str) -> RunResult:
    if type(config.max_attempts) is not int or config.max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    simulator, env = assemble(config)
    runner = SessionRunner(simulator, env)
    sessions = load_sessions_from_config(config)

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    result = RunResult(
        traces=dest / "episode.jsonl",
        manifest=dest / "run.json",
        canonical_traces=dest / "rollout_traces.jsonl",
    )

    extra_meta: dict[str, Any] = {}
    if config.dataset == "catalog":
        extra_meta["catalog_sha256"] = hashlib.sha256(
            (config.scene_assets / "catalog.json").read_bytes()
        ).hexdigest()

    manifest = config_manifest(config, status="running", **extra_meta)
    dump_json(result.manifest, manifest)

    all_traces: List[RolloutTrace] = []
    total_attempts = 0
    try:
        with result.traces.open("x", encoding="utf-8") as ep_out:
            for idx, session in enumerate(sessions):
                trace, rows = runner.rollout_session(
                    session,
                    seed=config.seed + idx,
                    max_attempts=config.max_attempts,
                    model_label=config.model_label,
                )
                all_traces.append(trace)
                total_attempts += len(rows)
                for row in rows:
                    ep_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                ep_out.flush()
        assert result.canonical_traces is not None
        write_rollout_traces(result.canonical_traces, all_traces)
        final_status = (
            "terminated"
            if all_traces and all(t.terminated for t in all_traces)
            else "truncated"
        )
        manifest.update(
            status=final_status,
            episodes=len(all_traces),
            attempts=total_attempts,
        )
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        dump_json(result.manifest, manifest)
    return result


def run_replay(config: Config, *, output_dir: Path | str) -> RunResult:
    simulator, env = assemble(config)
    runner = SessionRunner(simulator, env)
    sessions = load_sessions_from_config(config)

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    traces_file = dest / "replay_traces.jsonl"
    manifest_file = dest / "run.json"
    manifest = config_manifest(config, status="running")
    dump_json(manifest_file, manifest)

    all_steps: List[ReplayStep] = []
    try:
        for idx, session in enumerate(sessions):
            all_steps.extend(runner.replay_session(session, seed=config.seed + idx))
        write_replay_trace(traces_file, ReplayTrace(steps=all_steps, model=config.model_label))
        manifest.update(
            status="completed",
            sessions=len(sessions),
            steps=len(all_steps),
        )
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        dump_json(manifest_file, manifest)
    return RunResult(traces=traces_file, manifest=manifest_file, canonical_traces=traces_file)


def run_from_config(config_or_path: Config | Path | str) -> Path | None:
    """Run an experiment and return its local output path when available."""
    cfg = (
        config_or_path
        if isinstance(config_or_path, Config)
        else load_config(config_or_path)
    )
    if cfg.mode == "rollout":
        if cfg.output_dir is None:
            raise ValueError("Set output_dir in config for rollout mode")
        return run_rollout(cfg, output_dir=cfg.output_dir).manifest
    if cfg.mode == "replay":
        if cfg.output_dir is None:
            raise ValueError("Set output_dir in config for replay mode")
        return run_replay(cfg, output_dir=cfg.output_dir).manifest
    if cfg.mode == "evaluate":
        if cfg.traces_path is None or cfg.output_dir is None:
            raise ValueError("evaluate mode requires traces_path and output_dir")
        evaluator = Evaluator()
        if cfg.references_path is not None:
            rep = evaluator.score(
                RolloutInput(cfg.traces_path, cfg.references_path, cfg.model_label),
                output_dir=cfg.output_dir,
            )
        else:
            rep = evaluator.score(
                ReplayInput(cfg.traces_path),
                output_dir=cfg.output_dir,
            )
        return rep.headline
    if cfg.mode in ("prepare_sft", "train_sft", "train_rl", "train_opd", "train_optd"):
        from oneuser.training import RollTrainer, prepare_sft, read_native_examples

        if cfg.mode == "train_optd":
            from oneuser.training.optd import launch_optd_minimal

            launch_optd_minimal(cfg.training_recipe)
            return None
        if cfg.mode == "train_rl":
            if cfg.training_recipe is None:
                raise ValueError("train_rl mode requires training_recipe")
            return RollTrainer().fit_rl(recipe=cfg.training_recipe).run_manifest
        if cfg.mode == "train_opd":
            if cfg.training_recipe is None:
                raise ValueError("train_opd mode requires training_recipe")
            return RollTrainer().fit_opd(recipe=cfg.training_recipe).run_manifest
        if cfg.samples_path is None:
            raise ValueError(f"{cfg.mode} requires samples_path")
        samples = read_native_examples(
            cfg.samples_path, dataset=cfg.dataset, revision=cfg.dataset_revision
        )
        if cfg.mode == "prepare_sft":
            if cfg.output_dir is None:
                raise ValueError("prepare_sft requires output_dir")
            return prepare_sft(samples, cfg.output_dir)
        if cfg.training_recipe is None:
            raise ValueError("train_sft requires training_recipe")
        return RollTrainer().fit_sft(samples, recipe=cfg.training_recipe).run_manifest
    raise ValueError(f"Unsupported config mode: {cfg.mode}")
