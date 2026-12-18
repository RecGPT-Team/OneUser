"""L2: session-level browsing dynamics and transition distributions."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from oneuser.environment.actions import BENCHMARK_ACTIONS
from ..stats import (
    bin_labels,
    bin_support,
    distribution,
    js_divergence,
    mean,
    quantile_bins,
    survival_curve,
    survival_distance,
)
from ..trace import RolloutTrace, detail_visits


def _action_support(real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace]) -> List[str]:
    extra = sorted(
        {
            s.action
            for t in list(real) + list(sim)
            for s in t.policy_steps
            if s.action not in BENCHMARK_ACTIONS
        }
    )
    return list(BENCHMARK_ACTIONS) + extra


def _all_actions(traces: Sequence[RolloutTrace]) -> List[str]:
    return [s.action for t in traces for s in t.policy_steps]


def _session_equal_distribution(
    traces: Sequence[RolloutTrace], support: Sequence[str]
) -> dict:
    distributions = [
        distribution([s.action for s in t.policy_steps], support)
        for t in traces
        if t.policy_steps
    ]
    zero_policy = len(traces) - len(distributions)
    averaged = {
        act: sum(item[act] for item in distributions) / len(distributions)
        if distributions
        else 0.0
        for act in support
    }
    return {
        "sessions": len(distributions),
        "zero_policy_action_sessions": zero_policy,
        "distribution": {act: round(v, 4) for act, v in averaged.items() if v},
        "raw_distribution": averaged,
    }


def action_distribution_divergence(
    real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace]
) -> dict:
    support = _action_support(real, sim)
    real_counts = _all_actions(real)
    sim_counts = _all_actions(sim)
    real_dist = distribution(real_counts, support)
    sim_dist = distribution(sim_counts, support)
    real_se = _session_equal_distribution(real, support)
    sim_se = _session_equal_distribution(sim, support)
    se_js = (
        round(
            js_divergence(
                real_se["raw_distribution"], sim_se["raw_distribution"], support
            ),
            4,
        )
        if (real_se["sessions"] or sim_se["sessions"])
        else None
    )
    return {
        "real_steps": len(real_counts),
        "sim_steps": len(sim_counts),
        "js_divergence": round(js_divergence(real_dist, sim_dist, support), 4),
        "real_distribution": {act: round(v, 4) for act, v in real_dist.items() if v},
        "sim_distribution": {act: round(v, 4) for act, v in sim_dist.items() if v},
        "session_equal": {
            "js_divergence": se_js,
            "real_sessions": real_se["sessions"],
            "sim_sessions": sim_se["sessions"],
            "real_zero_policy_action_sessions": real_se["zero_policy_action_sessions"],
            "sim_zero_policy_action_sessions": sim_se["zero_policy_action_sessions"],
            "real_distribution": real_se["distribution"],
            "sim_distribution": sim_se["distribution"],
        },
        "unused_actions": [
            act
            for act in support
            if real_dist.get(act, 0.0) > 0 and sim_dist.get(act, 0.0) == 0
        ],
        "hallucinated_actions": [
            act
            for act in support
            if sim_dist.get(act, 0.0) > 0 and real_dist.get(act, 0.0) == 0
        ],
    }


def _observed_termination(trace: RolloutTrace) -> bool:
    return bool(trace.terminated and not trace.truncated and not trace.error)


def _transitions(traces: Sequence[RolloutTrace]) -> Dict[str, Dict[str, Counter]]:
    tables: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for trace in traces:
        steps = trace.policy_steps
        for curr, nxt in zip(steps, steps[1:]):
            tables[curr.layer][curr.action][nxt.action] += 1
        if steps and _observed_termination(trace):
            last = steps[-1]
            tables[last.layer][last.action]["<stop>"] += 1
    return {layer: dict(rows) for layer, rows in tables.items()}


def layer_conditioned_transition_divergence(
    real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace], min_support: int = 5
) -> dict:
    real_tables = _transitions(real)
    sim_tables = _transitions(sim)
    support = _action_support(real, sim) + ["<stop>"]
    layers: Dict[str, dict] = {}
    weighted_total = 0.0
    weight_sum = 0.0
    for layer in sorted(set(real_tables) | set(sim_tables)):
        real_rows = real_tables.get(layer, {})
        sim_rows = sim_tables.get(layer, {})
        rows: Dict[str, dict] = {}
        lw = 0.0
        l_sum = 0.0
        for act in sorted(set(real_rows) | set(sim_rows)):
            r_row = real_rows.get(act, Counter())
            s_row = sim_rows.get(act, Counter())
            rn = sum(r_row.values())
            sn = sum(s_row.values())
            div = js_divergence(
                distribution(r_row.elements(), support),
                distribution(s_row.elements(), support),
                support,
            )
            counted = rn >= min_support
            rows[act] = {
                "real_n": rn,
                "sim_n": sn,
                "js_divergence": round(div, 4),
                "counted": counted,
            }
            if counted:
                lw += div * rn
                l_sum += rn
        layer_div = lw / l_sum if l_sum else None
        layers[layer] = {
            "transition_divergence": round(layer_div, 4)
            if layer_div is not None
            else None,
            "counted_rows": sum(1 for r in rows.values() if r["counted"]),
            "rows": rows,
        }
        weighted_total += lw
        weight_sum += l_sum
    scored = [
        layers[name]["transition_divergence"]
        for name in ("feed", "detail")
        if layers.get(name, {}).get("transition_divergence") is not None
    ]
    return {
        "transition_divergence": round(weighted_total / weight_sum, 4)
        if weight_sum
        else None,
        "macro_layer_divergence": round(mean(scored), 4) if scored else None,
        "min_support": min_support,
        "by_layer": layers,
    }


def survival_curve_distance(
    real: Sequence[RolloutTrace],
    sim: Sequence[RolloutTrace],
    horizon: Optional[int] = None,
) -> dict:
    real_lengths = [len(t.policy_steps) for t in real]
    sim_lengths = [len(t.policy_steps) for t in sim]
    real_events = [_observed_termination(t) for t in real]
    sim_events = [_observed_termination(t) for t in sim]
    if horizon is None:
        horizon = max(real_lengths) if real_lengths else max(sim_lengths or [0])
    real_surv = survival_curve(real_lengths, horizon, real_events)
    sim_surv = survival_curve(sim_lengths, horizon, sim_events)

    def supported_through(lengths: Sequence[int], events: Sequence[bool]) -> int:
        if not lengths:
            return 0
        last = max(lengths)
        return (
            last
            if any(n == last and not ev for n, ev in zip(lengths, events))
            else horizon
        )

    supported = min(
        horizon,
        supported_through(real_lengths, real_events),
        supported_through(sim_lengths, sim_events),
    )
    reason = None
    if not real_lengths or not sim_lengths or horizon <= 0:
        reason = "no comparable survival observations"
    elif supported < horizon:
        reason = f"censoring leaves no risk-set support beyond step {supported} of {horizon}"
    return {
        "horizon": horizon,
        "supported_horizon": supported,
        "not_measured": reason,
        "survival_curve_distance": round(survival_distance(real_surv, sim_surv), 4)
        if reason is None
        else None,
        "trajectory_error": round(abs(mean(real_lengths) - mean(sim_lengths)), 2)
        if real_lengths and sim_lengths
        else None,
        "real_mean_length": round(mean([float(v) for v in real_lengths]), 2),
        "sim_mean_length": round(mean([float(v) for v in sim_lengths]), 2),
        "real_event_observed_count": sum(real_events),
        "sim_event_observed_count": sum(sim_events),
        "real_event_observed_rate": round(mean([float(v) for v in real_events]), 4),
        "sim_event_observed_rate": round(mean([float(v) for v in sim_events]), 4),
        "real_censored_count": sum(not v for v in real_events),
        "sim_censored_count": sum(not v for v in sim_events),
        "real_censored_rate": round(mean([float(not v) for v in real_events]), 4),
        "sim_censored_rate": round(mean([float(not v) for v in sim_events]), 4),
        "real_truncated_rate": round(mean([float(t.truncated) for t in real]), 4),
        "sim_truncated_rate": round(mean([float(t.truncated) for t in sim]), 4),
        "sim_over_horizon_rate": round(
            mean([1.0 if n > horizon else 0.0 for n in sim_lengths]), 4
        ),
        "real_survival": [
            round(v, 4) if i < supported_through(real_lengths, real_events) else None
            for i, v in enumerate(real_surv)
        ],
        "sim_survival": [
            round(v, 4) if i < supported_through(sim_lengths, sim_events) else None
            for i, v in enumerate(sim_surv)
        ],
    }


def _depth_samples(traces: Sequence[RolloutTrace]) -> Tuple[List[int], List[str], dict]:
    depths: List[int] = []
    decisions: List[str] = []
    channels: Counter[str] = Counter()
    visits = 0
    for trace in traces:
        for visit in detail_visits(trace):
            visits += 1
            depths.append(visit.info_to_decision)
            decisions.append(visit.decision)
            for ch, cnt in visit.channel_counts.items():
                channels[ch] += cnt
    per_visit = {ch: channels[ch] / visits if visits else 0.0 for ch in channels}
    return (depths, decisions, per_visit)


def information_acquisition_depth_distance(
    real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace], bins: int = 4
) -> dict:
    real_d, real_dec, real_ch = _depth_samples(real)
    sim_d, sim_dec, sim_ch = _depth_samples(sim)
    edges = quantile_bins([float(v) for v in real_d], bins)
    support = bin_support(edges)
    depth_div = js_divergence(
        distribution(bin_labels([float(v) for v in real_d], edges), support),
        distribution(bin_labels([float(v) for v in sim_d], edges), support),
        support,
    )
    dec_support = ["return", "cart", "buy", "end", "open"]
    dec_div = js_divergence(
        distribution(real_dec, dec_support),
        distribution(sim_dec, dec_support),
        dec_support,
    )
    return {
        "real_visits": len(real_d),
        "sim_visits": len(sim_d),
        "information_acquisition_depth_distance": round(depth_div, 4),
        "decision_mix_divergence": round(dec_div, 4),
        "bin_edges": [round(e, 2) for e in edges],
        "real_mean_depth": round(mean([float(v) for v in real_d]), 2),
        "sim_mean_depth": round(mean([float(v) for v in sim_d]), 2),
        "real_channel_per_visit": {k: round(v, 3) for k, v in sorted(real_ch.items())},
        "sim_channel_per_visit": {k: round(v, 3) for k, v in sorted(sim_ch.items())},
        "real_decision_mix": {
            k: round(v, 4) for k, v in distribution(real_dec, dec_support).items()
        },
        "sim_decision_mix": {
            k: round(v, 4) for k, v in distribution(sim_dec, dec_support).items()
        },
    }


def evaluate(
    real: Sequence[RolloutTrace],
    sim: Sequence[RolloutTrace],
    min_transition_support: int = 5,
    depth_bins: int = 4,
) -> dict:
    return {
        "action_distribution_divergence": action_distribution_divergence(real, sim),
        "layer_conditioned_transition_divergence": layer_conditioned_transition_divergence(
            real, sim, min_support=min_transition_support
        ),
        "survival_curve_distance": survival_curve_distance(real, sim),
        "information_acquisition_depth_distance": information_acquisition_depth_distance(
            real, sim, bins=depth_bins
        ),
    }
