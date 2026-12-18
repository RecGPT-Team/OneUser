from __future__ import annotations


def settle_runtime_truncation(
    rollout_cache,
    terminal_reward: float,
    terminal_info: dict,
) -> None:
    """Add terminal reward and metrics to the last generated turn.

    Leave the pending observation unanswered so ROLL drops it during packing.
    """
    latest_response = next(
        (
            entry
            for entry in reversed(rollout_cache.history)
            if "llm_response" in entry
        ),
        None,
    )
    if latest_response is None:
        raise RuntimeError(
            "ROLL reached its sequence limit before the model produced any "
            "response; refusing to construct a training trajectory without "
            "real assistant tokens"
        )

    latest_response["reward"] = (
        float(latest_response.get("reward", 0.0)) + float(terminal_reward)
    )

    terminal_metrics = terminal_info.get("metrics", {})
    terminal_modes = terminal_info.get("metrics_agg_mode", {})
    metrics = latest_response.setdefault("metrics", {})
    modes = latest_response.setdefault("metrics_agg_mode", {})

    for name, value in terminal_metrics.items():
        mode = terminal_modes.get(name, modes.get(name, "mean"))
        if mode == "last" or name not in metrics:
            metrics[name] = value
        elif mode == "sum":
            metrics[name] += value
        modes[name] = mode

    rollout_cache.terminated = True
    rollout_cache.truncated = True
