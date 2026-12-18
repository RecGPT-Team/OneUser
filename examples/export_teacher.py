"""Generate multimodal teacher examples using the unified OneUser simulator and environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oneuser.config import assemble, load_config
from oneuser.runtime import load_sessions_from_config
from oneuser.training.supervision import serialize_message_block


def main(recipe: Path | str, output: Path | str) -> None:
    cfg = load_config(recipe)
    simulator, env = assemble(cfg)
    session = load_sessions_from_config(cfg)[0]
    obs = env.reset(session, seed=cfg.seed)
    simulator.reset(session.user, seed=cfg.seed)
    rows = []
    result = None
    for turn in range(1, cfg.max_attempts + 1):
        actions = env.available_actions()
        sim_obs = obs.simulator_view(cfg.modality)
        messages = simulator.messages(sim_obs, actions)
        decision = simulator.act(sim_obs, actions)
        if decision.action is None:
            raise ValueError("Teacher returned an unparseable action")
        result = env.step(decision.action)
        if result.reject_reason:
            raise ValueError(result.reject_reason)
        native_messages = [
            {
                "role": message.role,
                "content": [serialize_message_block(b) for b in message.content],
            }
            for message in messages
        ]
        rows.append(
            {
                "session_id": session.session_id,
                "step": turn,
                "messages": native_messages,
                "response": decision.raw_output,
            }
        )
        simulator.observe(sim_obs, decision, result.simulator_view(cfg.modality))
        obs = result.observation
        if result.terminated:
            break
    if result is None or not result.terminated:
        raise ValueError("The sample did not reach the end of the session")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src/oneuser/recipes/roll/scene.yaml",
    )
    args = parser.parse_args()
    main(args.scene, args.output)
