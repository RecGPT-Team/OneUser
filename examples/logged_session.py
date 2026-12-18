"""Minimal Python example driving a logged session on the unified InteractiveEnvironment."""

from __future__ import annotations

from importlib.resources import files
import json
from pathlib import Path
import sys

from oneuser import Action, InteractiveEnvironment, ReplayCursor, load_logged_sessions


def main(records: Path | str) -> None:
    session = load_logged_sessions(Path(records))[0]
    env = InteractiveEnvironment(modality="text")
    obs = env.reset(session)
    result = env.step(Action("end", {}))
    cursor = ReplayCursor(session, modality="text")
    pre = cursor.next_pre_action()
    print(
        json.dumps(
            {
                "session": session.session_id,
                "initial_page": obs.page,
                "terminated": result.terminated,
                "replay_pre_action": pre.step_index if pre else None,
            }
        )
    )


if __name__ == "__main__":
    default_path = Path(str(files("oneuser").joinpath("assets/bbox_logs/references.jsonl")))
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default_path)
