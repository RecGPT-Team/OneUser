from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Sequence, Tuple

from oneuser.environment import InteractiveEnvironment
from oneuser.simulator.api import UserSimulator
from oneuser.types import Messages, Observation, SessionData, Transition


class OneUserRLEpisode:
    """Run a simulator episode with an attempt budget that includes decode failures."""

    def __init__(
        self,
        sessions: Sequence[SessionData],
        env: InteractiveEnvironment,
        simulator: UserSimulator,
        reward: Callable[[Observation, Transition], float],
        *,
        max_attempts: int,
    ) -> None:
        if not sessions or max_attempts < 1:
            raise ValueError("Need at least one SessionData and a positive attempt budget")
        self.sessions = tuple(sessions)
        self.env = env
        self.simulator = simulator
        self.reward = reward
        self.max_attempts = max_attempts
        self.done = True
        self.attempt = 0

    def reset(self, *, seed: int, session_index: int = 0) -> Tuple[Messages, dict[str, Any]]:
        if not (0 <= session_index < len(self.sessions)):
            raise IndexError(session_index)
        session = self.sessions[session_index]
        self.env.max_steps = self.max_attempts
        self.simulator.reset(session.user, seed=seed)
        self.obs = self.env.reset(session, seed=seed)
        if hasattr(self.reward, "reset"):
            self.reward.reset(session)
        self.done = False
        self.attempt = 0
        return self._messages(), {"session_id": session.session_id, "dataset": session.dataset}

    def _messages(self) -> Messages:
        return self.simulator.messages(
            self.obs.simulator_view(self.env.modality),
            self.env.available_actions(),
        )

    def step(self, raw_output: str):
        if self.done:
            raise RuntimeError("No active episode")
        codec = getattr(self.simulator, "codec", None) or getattr(self.simulator, "policy", None)
        if codec is None:
            raise RuntimeError("RL stepping requires a codec-backed simulator")
        decision = codec.decode(raw_output)
        previous = self.obs
        step = (
            self.env.step(decision.action)
            if decision.action is not None
            else Transition(
                previous,
                None,
                (),
                "unparseable response",
                False,
                False,
                {"valid": False, "reason": "parse_failure"},
            )
        )
        self.attempt += 1
        if self.attempt >= self.max_attempts and not step.terminated:
            step = replace(step, truncated=True)
        self.simulator.observe(
            previous.simulator_view(self.env.modality),
            decision,
            step.simulator_view(self.env.modality),
        )
        self.obs = step.observation
        self.done = step.terminated or step.truncated
        r = float(self.reward(previous, step))
        return (
            None if self.done else self._messages(),
            r,
            step.terminated,
            step.truncated,
            {
                "valid": step.executed is not None,
                "events": step.events,
                "rejected": step.reject_reason,
            },
        )

    def truncate(self, reason: str):
        if self.done:
            raise RuntimeError("No active episode")
        self.done = True
        step = Transition(self.obs, None, (), None, False, True, {"valid": False, "reason": reason})
        r = float(self.reward(self.obs, step))
        return None, r, False, True, {"valid": False, "reason": reason}
