"""L4: conversion funnels and terminal outcome divergence."""

from __future__ import annotations

from typing import Dict, Sequence

from ..stats import distribution, js_divergence, mean
from ..trace import TERMINAL_OUTCOMES, RolloutTrace, detail_visits, terminal_outcome

_RATE_NAMES = ("ctr", "dvr", "acr", "cvr")


def _funnel(traces: Sequence[RolloutTrace]) -> dict:
    if not traces:
        return {
            "sessions": 0,
            "incidence": {name: 0.0 for name in _RATE_NAMES},
            "count_rates": {name: 0.0 for name in _RATE_NAMES},
            "counts": {
                name: 0
                for name in ("feed_actions", "clicks", "detail_visits", "carts", "buys")
            },
        }
    clicked = detail = cart = buy = 0
    feed_steps = clicks = visits = carts = buys = 0
    for trace in traces:
        actions = trace.actions()
        action_set = set(actions)
        clicked += int("click" in action_set)
        detail += int(any(s.layer == "detail" for s in trace.executed_steps))
        cart += int("add_to_cart" in action_set)
        buy += int("purchase" in action_set)
        feed_steps += sum(1 for s in trace.executed_steps if s.layer == "feed")
        clicks += sum(1 for a in actions if a == "click")
        visits += len(detail_visits(trace))
        carts += sum(1 for a in actions if a == "add_to_cart")
        buys += sum(1 for a in actions if a == "purchase")
    total = len(traces)
    return {
        "sessions": total,
        "incidence": {
            "ctr": clicked / total,
            "dvr": detail / total,
            "acr": cart / total,
            "cvr": buy / total,
        },
        "count_rates": {
            "ctr": clicks / feed_steps if feed_steps else 0.0,
            "dvr": visits / clicks if clicks else 0.0,
            "acr": carts / clicks if clicks else 0.0,
            "cvr": buys / clicks if clicks else 0.0,
        },
        "counts": {
            "feed_actions": feed_steps,
            "clicks": clicks,
            "detail_visits": visits,
            "carts": carts,
            "buys": buys,
        },
    }


def _compare(real: dict, sim: dict) -> Dict[str, dict]:
    return {
        name: {
            "real": round(real[name], 4),
            "sim": round(sim[name], 4),
            "abs_diff": round(abs(sim[name] - real[name]), 4),
            "relative_gap": round(abs(sim[name] - real[name]) / abs(real[name]), 4)
            if real[name] != 0
            else None,
        }
        for name in _RATE_NAMES
    }


def funnel_rates(real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace]) -> dict:
    rf = _funnel(real)
    sf = _funnel(sim)
    comp = _compare(rf["incidence"], sf["incidence"])
    c_comp = _compare(rf["count_rates"], sf["count_rates"])
    s_errs = [comp[name]["abs_diff"] for name in _RATE_NAMES]
    c_errs = [c_comp[name]["abs_diff"] for name in _RATE_NAMES]
    comparable = bool(rf["sessions"]) and bool(sf["sessions"])
    return {
        "real_sessions": rf["sessions"],
        "sim_sessions": sf["sessions"],
        "funnel_mean_abs_error": round(mean(s_errs + c_errs), 4) if comparable else None,
        "session_funnel_mean_abs_error": round(mean(s_errs), 4) if comparable else None,
        "count_funnel_mean_abs_error": round(mean(c_errs), 4) if comparable else None,
        "rates": {**comp, "click_per_feed_step": c_comp["ctr"]},
        "count_rates": c_comp,
        "counts": {"real": rf["counts"], "sim": sf["counts"]},
    }


def completed_funnel_rates(
    real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace]
) -> dict:
    completed = [t for t in sim if not t.error]
    kept_ids = {t.session_id for t in completed}
    lost_ids = {t.session_id for t in sim if t.error} - kept_ids
    matched = [t for t in real if t.session_id not in lost_ids]
    payload = funnel_rates(matched, completed)
    payload["excluded_episodes"] = len(sim) - len(completed)
    payload["excluded_sessions"] = len(lost_ids)
    return payload


def terminal_outcome_divergence(
    real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace]
) -> dict:
    support = list(TERMINAL_OUTCOMES)
    real_dist = distribution([terminal_outcome(t) for t in real], support)
    sim_dist = distribution([terminal_outcome(t) for t in sim], support)
    return {
        "terminal_outcome_distribution_divergence": round(
            js_divergence(real_dist, sim_dist, support), 4
        ),
        "real_distribution": {k: round(v, 4) for k, v in real_dist.items()},
        "sim_distribution": {k: round(v, 4) for k, v in sim_dist.items()},
    }


def evaluate(real: Sequence[RolloutTrace], sim: Sequence[RolloutTrace]) -> dict:
    return {
        "funnel": funnel_rates(real, sim),
        "funnel_completed": completed_funnel_rates(real, sim),
        "terminal_outcome": terminal_outcome_divergence(real, sim),
    }
