"""Evaluation report assembly, headline summaries, and auditing."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import stdev
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from . import reference
from .metrics import l1, l2, l3, l4
from .stats import mean
from .trace import (
    ReplayStep,
    ReplayTrace,
    RolloutStep,
    RolloutTrace,
    write_rollout_traces,
)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def validity_summary(steps: Sequence[Union[RolloutStep, ReplayStep]]) -> dict:
    total = len(steps)
    return {
        "outputs": total,
        "parser_success_rate": round(
            _rate(sum(1 for s in steps if s.parse_ok), total), 4
        ),
        "valid_action_rate": round(
            _rate(sum(1 for s in steps if s.executable), total), 4
        ),
    }


def _token_summary(
    input_total: int,
    output_total: int,
    recorded: int,
    outputs: int,
    episodes: Optional[int] = None,
    unit: str = "step",
) -> dict:
    total = input_total + output_total
    result: dict[str, Any] = {
        f"token_instrumented_{unit}s": recorded,
        "token_usage_coverage": round(recorded / outputs, 4) if outputs else None,
        "total_tokens": total if recorded else None,
        f"tokens_per_{unit}": round(total / outputs, 1)
        if recorded and outputs
        else None,
    }
    if episodes is not None:
        result["tokens_per_episode"] = (
            round(total / episodes, 1) if recorded and episodes else None
        )
    return result


def _step_rows(traces: Sequence[RolloutTrace]) -> List[dict]:
    rows: List[dict] = []
    for trace in traces:
        pending = []
        pos = 1
        for idx, step in enumerate(trace.steps):
            pending.append(step.usage)
            if not step.executed and idx < len(trace.steps) - 1:
                continue
            tokens_ok = all(u.input_tokens or u.output_tokens for u in pending)
            inp = sum(u.input_tokens for u in pending)
            out = sum(u.output_tokens for u in pending)
            rows.append(
                {
                    "position": pos,
                    "input_tokens": inp if tokens_ok else None,
                    "output_tokens": out if tokens_ok else None,
                    "total_tokens": inp + out if tokens_ok else None,
                    "llm_calls": sum(u.llm_calls for u in pending)
                    if all(u.llm_calls for u in pending)
                    else None,
                    "latency_ms": sum(u.latency_ms for u in pending)
                    if all(u.latency_ms is not None for u in pending)
                    else None,
                }
            )
            pending = []
            pos += 1
    return rows


def _profile_by_step(
    rows: Sequence[dict], max_steps: Optional[int] = None
) -> Dict[str, dict]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for row in rows:
        if max_steps is None or row["position"] <= max_steps:
            grouped[row["position"]].append(row)
    profile: Dict[str, dict] = {}
    for pos, bucket in sorted(grouped.items()):
        entry: dict[str, Any] = {"n": len(bucket)}
        for key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "llm_calls",
            "latency_ms",
        ):
            vals = [r[key] for r in bucket if r[key] is not None]
            entry[f"{key}_n"] = len(vals)
            entry[f"{key}_mean"] = round(mean(vals), 1) if vals else None
            entry[f"{key}_std"] = round(stdev(vals), 1) if len(vals) > 1 else None
        profile[str(pos)] = entry
    return profile


def rollout_efficiency(
    traces: Sequence[RolloutTrace], max_profile_steps: Optional[int] = None
) -> dict:
    steps = [s for t in traces for s in t.steps]
    in_tot = sum(s.usage.input_tokens for s in steps)
    out_tot = sum(s.usage.output_tokens for s in steps)
    calls = sum(s.usage.llm_calls for s in steps)
    recorded = sum(bool(s.usage.input_tokens or s.usage.output_tokens) for s in steps)
    return {
        **_token_summary(in_tot, out_tot, recorded, len(steps), len(traces), unit="output"),
        "episodes": len(traces),
        "outputs": len(steps),
        "executed_actions": sum(len(t.policy_steps) for t in traces),
        "total_input_tokens": in_tot if recorded else None,
        "total_output_tokens": out_tot if recorded else None,
        "total_llm_calls": calls or None,
        "profile_unit": "next_executed_action_index",
        "by_step_index": _profile_by_step(_step_rows(traces), max_profile_steps),
    }


def replay_efficiency(trace: ReplayTrace) -> dict:
    steps = trace.steps
    episodes = (
        len({s.session_id for s in steps})
        if steps and all(s.session_id for s in steps)
        else None
    )
    latencies = [s.usage.latency_ms for s in steps if s.usage.latency_ms is not None]
    in_tot = sum(s.usage.input_tokens for s in steps)
    out_tot = sum(s.usage.output_tokens for s in steps)
    recorded = sum(bool(s.usage.input_tokens or s.usage.output_tokens) for s in steps)
    return {
        **_token_summary(in_tot, out_tot, recorded, len(steps), episodes),
        "episodes": episodes,
        "input_tokens_per_episode": round(in_tot / episodes, 1) if episodes else None,
        "output_tokens_per_episode": round(out_tot / episodes, 1) if episodes else None,
        "llm_calls_per_episode": round(
            sum(s.usage.llm_calls for s in steps) / episodes, 2
        )
        if episodes
        else None,
        "call_instrumented_steps": sum(s.usage.llm_calls > 0 for s in steps),
        "wall_clock_ms_per_step": None,
        "wall_clock_ms_per_episode": None,
        "wall_clock_not_measured": (
            "saved trace has no inference start/end timestamps; summed call latency is not wall-clock time"
        ),
        "steps": len(steps),
        "instrumented_steps": recorded,
        "total_input_tokens": in_tot,
        "total_output_tokens": out_tot,
        "total_llm_calls": sum(s.usage.llm_calls for s in steps),
        "input_tokens_per_step": round(in_tot / len(steps), 1) if steps else 0.0,
        "output_tokens_per_step": round(out_tot / len(steps), 1) if steps else 0.0,
        "latency_ms_per_step": round(mean(latencies), 1) if latencies else None,
    }


HEADLINE = {
    "replay": (
        ("RVA", "L0", ("l0", "valid_action_rate"), "higher"),
        ("F1", "L1", ("l1", "macro_action_f1", "macro_action_f1"), "higher"),
        (
            "Acc",
            "L1",
            ("l1", "exact_action_accuracy", "non_scroll_macro_exact_action_accuracy"),
            "higher",
        ),
    ),
    "rollout": (
        ("OVA", "L0", ("l0", "valid_action_rate"), "higher"),
        (
            "DM-JSD",
            "L2",
            ("l2", "information_acquisition_depth_distance", "decision_mix_divergence"),
            "lower",
        ),
        ("TE", "L2", ("l2", "survival_curve_distance", "trajectory_error"), "lower"),
        ("PF", "L3", ("l3", "cohort_conditioned_behavioral_fidelity"), "higher"),
        ("ΔCTR", "L4", ("l4", "funnel", "count_rates", "ctr", "abs_diff"), "lower"),
        ("ΔACR", "L4", ("l4", "funnel", "count_rates", "acr", "abs_diff"), "lower"),
        (
            "T-JSD",
            "L4",
            ("l4", "terminal_outcome", "terminal_outcome_distribution_divergence"),
            "lower",
        ),
    ),
}


def headline(payload: dict, paradigm: str) -> dict:
    summary = {}
    for name, layer, path, direction in HEADLINE[paradigm]:
        value: Any = payload
        for key in path:
            value = value[key]
        if (layer == "L0" or paradigm == "replay") and not payload["l0"]["outputs"]:
            value = None
        summary[name] = {"layer": layer, "value": value, "direction": direction}
    return summary


def rollout_report(
    real: Sequence[RolloutTrace],
    sim: Sequence[RolloutTrace],
    min_cohort: int = l3.DEFAULT_MIN_COHORT,
    cohort_schemes: Optional[Sequence[str]] = None,
    max_profile_steps: Optional[int] = None,
) -> dict:
    payload: dict[str, Any] = {
        "metric_settings": {
            "min_cohort": min_cohort,
            "cohort_schemes": cohort_schemes,
            "max_profile_steps": max_profile_steps,
        },
        "paradigm": "rollout",
        "real_episodes": len(real),
        "sim_episodes": len(sim),
        "l0": validity_summary([s for t in sim for s in t.steps]),
        "l2": l2.evaluate(real, sim),
        "l3": l3.evaluate(real, sim, schemes=cohort_schemes, min_cohort=min_cohort),
        "l4": l4.evaluate(real, sim),
        "efficiency": rollout_efficiency(sim, max_profile_steps),
    }
    payload["headline"] = headline(payload, "rollout")
    return payload


def replay_report(trace: ReplayTrace, coverage: Optional[dict] = None) -> dict:
    payload: dict[str, Any] = {
        "paradigm": "replay",
        "steps": len(trace.steps),
        "l0": validity_summary(trace.steps),
        "l1": l1.evaluate_replay(trace),
        "efficiency": replay_efficiency(trace),
    }
    if coverage is not None:
        payload["trace_coverage"] = coverage
    payload["headline"] = headline(payload, "replay")
    return payload


def write_report(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def ground_truth_audit(
    audit: Dict[str, dict],
    scored: Sequence[RolloutTrace],
    loader_stats: Optional[Dict[str, int]] = None,
) -> dict:
    ids = {t.session_id for t in scored}
    rows = [row for key, row in audit.items() if key in ids]
    excluded = {
        "sessions_excluded_whole": (loader_stats or {}).get("dropped_sessions", 0),
        "sessions_seen_by_loader": (loader_stats or {}).get("sessions", 0),
        "excluded_by_defect": {
            reason: cnt
            for reason, cnt in sorted((loader_stats or {}).items())
            if reason not in ("sessions", "dropped_sessions") and cnt
        },
    }
    if not rows:
        return {"sessions": 0, **excluded}
    dropped: Dict[str, int] = {}
    for row in rows:
        for reason, cnt in row.get("dropped", {}).items():
            dropped[reason] = dropped.get(reason, 0) + cnt
    sessions = len(rows)
    f_before: Dict[str, float] = {}
    f_after: Dict[str, float] = {}
    f_shift: Dict[str, float] = {}
    for ev in reference.FUNNEL_EVENTS:
        hb = sum(1 for r in rows if r["funnel_before"][ev])
        ha = sum(1 for r in rows if r["funnel_after"][ev])
        f_before[ev] = round(hb / sessions, 4)
        f_after[ev] = round(ha / sessions, 4)
        f_shift[ev] = round((ha - hb) / sessions, 4)
    return {
        "sessions": sessions,
        "dropped_steps": sum(dropped.values()),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "raw_steps": sum(r["raw_steps"] for r in rows),
        "kept_steps": sum(r["kept_steps"] for r in rows),
        "clicks_before": sum(r["clicks_before"] for r in rows),
        "clicks_after": sum(r["clicks_after"] for r in rows),
        "funnel_before": f_before,
        "funnel_after": f_after,
        "funnel_shift": f_shift,
        "ctr_before": f_before["click"],
        "ctr_after": f_after["click"],
        "ctr_shift": f_shift["click"],
        "clicks_without_detail": sum(r["clicks_without_detail"] for r in rows),
        "clicks_without_detail_via_back_home": sum(
            r["clicks_without_detail_via_back_home"] for r in rows
        ),
        "sessions_without_detail_step": sum(1 for r in rows if not r["has_detail_step"]),
        **excluded,
    }


def rollout_failure_audit(sim: Sequence[RolloutTrace]) -> dict:
    failed = [t for t in sim if t.error]
    if not sim:
        return {"episodes": 0, "failed": 0}
    by_error: Dict[str, int] = {}
    for t in failed:
        by_error[t.error] = by_error.get(t.error, 0) + 1
    return {
        "episodes": len(sim),
        "failed": len(failed),
        "failure_rate": round(len(failed) / len(sim), 4),
        "failed_by_error": dict(sorted(by_error.items())),
        "failed_without_steps": sum(1 for t in failed if not t.steps),
    }


def _assign_rollout_indices(traces: Sequence[RolloutTrace]) -> None:
    by_session: Dict[str, List[RolloutTrace]] = defaultdict(list)
    for trace in traces:
        by_session[trace.session_id].append(trace)
    for sid, group in by_session.items():
        explicit = [t.rollout_index for t in group if t.rollout_index != 0]
        if len(explicit) != len(set(explicit)):
            raise ValueError(f"duplicate explicit rollout_index for {sid!r}")
        used = set(explicit)
        cand = 0
        for trace in group:
            if trace.rollout_index != 0:
                continue
            while cand in used:
                cand += 1
            trace.rollout_index = cand
            used.add(cand)
            cand += 1


def run_rollout_evaluation(
    simulated_traces: Iterable[Union[RolloutTrace, Mapping[str, Any]]],
    held_out_sessions_path: Path,
    output_dir: Path,
    model: str,
    *,
    min_cohort: int = 30,
    cohort_schemes: Optional[Sequence[str]] = None,
    max_profile_steps: Optional[int] = None,
    provenance: Optional[Mapping[str, Any]] = None,
) -> dict:
    model_label = model.strip()
    simulated: List[RolloutTrace] = []
    for item in simulated_traces:
        trace = item if isinstance(item, RolloutTrace) else RolloutTrace.from_dict(item)
        trace.source = "sim"
        if model_label:
            trace.model = model_label
        simulated.append(trace)
    if not simulated:
        raise ValueError("no simulated traces were provided")
    _assign_rollout_indices(simulated)

    audit: Dict[str, dict] = {}
    loader_stats: Dict[str, int] = {}
    real = list(
        reference.real_traces(
            Path(held_out_sessions_path), audit=audit, loader_stats=loader_stats
        )
    )
    rolled_ids = {t.session_id for t in simulated}
    real_ids = {t.session_id for t in real}
    if rolled_ids - real_ids:
        raise ValueError("Some simulated sessions have no eligible reference")
    reference.validate_cohort_fields(held_out_sessions_path, cohort_schemes, rolled_ids)
    scoped_real = [t for t in real if t.session_id in rolled_ids]
    schemes = tuple(cohort_schemes) if cohort_schemes is not None else None

    payload = rollout_report(
        scoped_real,
        simulated,
        min_cohort=min_cohort,
        cohort_schemes=schemes,
        max_profile_steps=max_profile_steps,
    )
    payload["ground_truth_audit"] = ground_truth_audit(audit, scoped_real, loader_stats)
    payload["rollout_failures"] = rollout_failure_audit(simulated)

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    write_rollout_traces(dest / "traces.jsonl", list(scoped_real) + simulated)
    write_report(dest / "report.json", payload)
    write_report(dest / "headline.json", payload["headline"])
    manifest: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_label,
        "real_episodes": len(scoped_real),
        "sim_episodes": len(simulated),
        "rolled_out_sessions": len(rolled_ids),
        "min_cohort": min_cohort,
        "cohort_schemes": list(schemes) if schemes is not None else None,
        "max_profile_steps": max_profile_steps,
        "files": {
            "traces": "traces.jsonl",
            "report": "report.json",
            "headline": "headline.json",
        },
    }
    if provenance is not None:
        manifest["provenance"] = dict(provenance)
    write_report(dest / "manifest.json", manifest)
    return payload
