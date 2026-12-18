from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

from .api import EvalReport, ReplayInput, RolloutInput
from .report import replay_report, run_rollout_evaluation, write_report
from .trace import read_replay_trace, read_rollout_traces


class Evaluator:
    """Score saved replay traces or compare rollout traces with reference sessions."""

    def score_replay(
        self, traces_path: Path | str, *, output_dir: Path | str
    ) -> EvalReport:
        dest = Path(output_dir).resolve()
        trace = read_replay_trace(Path(traces_path).resolve())
        payload = replay_report(trace)
        write_report(dest / "report.json", payload)
        write_report(dest / "headline.json", payload["headline"])
        return EvalReport(dest / "report.json", dest / "headline.json")

    def score_rollout(
        self,
        traces_path: Path | str,
        references_path: Path | str,
        *,
        output_dir: Path | str,
        model_label: str = "OneUser",
        min_cohort: int = 30,
        cohort_schemes: Optional[Sequence[str]] = None,
    ) -> EvalReport:
        dest = Path(output_dir).resolve()
        traces = list(read_rollout_traces(Path(traces_path).resolve()))
        run_rollout_evaluation(
            traces,
            Path(references_path).resolve(),
            dest,
            model=model_label,
            min_cohort=min_cohort,
            cohort_schemes=cohort_schemes,
        )
        return EvalReport(dest / "report.json", dest / "headline.json")

    def score(
        self,
        inputs: Union[ReplayInput, RolloutInput],
        *,
        output_dir: Path | str,
        min_cohort: int = 30,
        cohort_schemes: Optional[Sequence[str]] = None,
    ) -> EvalReport:
        if isinstance(inputs, ReplayInput):
            return self.score_replay(inputs.traces, output_dir=output_dir)
        if isinstance(inputs, RolloutInput):
            return self.score_rollout(
                inputs.traces,
                inputs.references,
                output_dir=output_dir,
                model_label=inputs.model_label,
                min_cohort=min_cohort,
                cohort_schemes=cohort_schemes,
            )
        raise TypeError("Expected ReplayInput or RolloutInput")
