from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from oneuser.types import Messages, Fields


@dataclass(frozen=True)
class SFTExample:
    session_key: tuple[str, str, str]
    step: int
    messages: Messages
    response: str


@dataclass(frozen=True)
class TrainingResult:
    checkpoint_uri: str
    run_manifest: Path


RLStep = tuple[Messages | None, float, bool, bool, Fields]


class RLEpisode(Protocol):
    def reset(self, *, seed: int, session_index: int) -> tuple[Messages, Fields]: ...
    def step(self, raw_output: str) -> RLStep: ...
    def truncate(self, reason: str) -> RLStep: ...
