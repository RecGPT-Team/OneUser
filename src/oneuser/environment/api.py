"""Environment layer protocols."""

from typing import Protocol, Sequence

from oneuser.types import Action, ActionSpec, Observation, SessionData, Transition
from .actions import ActionRule


class Environment(Protocol):
    def reset(self, session: SessionData, *, seed: int = 0) -> Observation: ...
    def available_actions(self) -> Sequence[ActionSpec]: ...
    def step(self, action: Action) -> Transition: ...


__all__ = ["ActionRule", "Environment"]
