from __future__ import annotations

from typing import Mapping

from oneuser.types import Observation, Transition

DEFAULT_CONVERSION_WEIGHTS: Mapping[str, float] = {
    "swipe_image": 0.2,
    "view_params": 0.5,
    "open_reviews": 0.5,
    "click_review": 0.5,
    "view_detail": 1.0,
    "save": 1.0,
    "add_to_cart": 3.0,
    "purchase": 5.0,
}


class ConversionReward:
    """Weight executed actions and skip repeated interactions on the detail page."""

    def __init__(self, weights: Mapping[str, float] = DEFAULT_CONVERSION_WEIGHTS) -> None:
        self.weights = dict(weights)

    def reset(self, session=None) -> None:
        del session

    def __call__(self, before: Observation, step: Transition) -> float:
        if step.executed is None:
            return 0.0
        if before.page == "detail" and not step.info.get("first_time", True):
            return 0.0
        return float(self.weights.get(step.executed.name, 0.0))
