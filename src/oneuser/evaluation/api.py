from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar


@dataclass(frozen=True)
class ReplayInput:
    traces: Path


@dataclass(frozen=True)
class RolloutInput:
    traces: Path
    references: Path
    model_label: str


@dataclass(frozen=True)
class EvalReport:
    report: Path
    headline: Path


T = TypeVar("T", contravariant=True)


class Evaluator(Protocol[T]):
    def score(
        self, inputs: T, *, output_dir: Path, native_options: tuple[str, ...] = ()
    ) -> EvalReport: ...
