"""Protocols for user simulators, profiles, memory, and action codecs."""

from __future__ import annotations

from typing import Optional, Protocol, Sequence

from oneuser.types import (
    ActionSpec,
    Blocks,
    Decision,
    Fields,
    Messages,
    Observation,
    Transition,
    UserContext,
)


class Profile(Protocol):
    def build(self, user: UserContext) -> Blocks: ...


class Memory(Protocol):
    def reset(self) -> None: ...
    def read(self, observation: Observation) -> Blocks: ...
    def write(
        self, before: Observation, decision: Decision, result: Transition
    ) -> None: ...


class Codec(Protocol):
    def messages(
        self,
        profile: Blocks,
        memory: Blocks,
        observation: Observation,
        actions: Sequence[ActionSpec],
        *,
        memory_schema: Optional[Fields] = None,
    ) -> Messages: ...
    def decode(self, raw_output: str) -> Decision: ...


Policy = Codec


class UserSimulator(Protocol):
    def reset(self, user: UserContext, *, seed: int = 0) -> None: ...
    def messages(
        self, observation: Observation, actions: Sequence[ActionSpec]
    ) -> Messages: ...
    def act(
        self, observation: Observation, actions: Sequence[ActionSpec]
    ) -> Decision: ...
    def observe(
        self, before: Observation, decision: Decision, result: Transition
    ) -> None: ...
