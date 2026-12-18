from __future__ import annotations

from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence

from oneuser.environment.actions import normalize_action
from oneuser.types import Observation, Product, SessionData, Transition

ACTIVE_ACTIONS = frozenset(("click", "view_detail", "add_to_cart", "purchase"))

DEFAULT_ACTION_WEIGHTS: Mapping[str, float] = {
    "click": 1.0,
    "view_detail": 5.0,
    "add_to_cart": 5.0,
    "purchase": 10.0,
}


def max_category_match(item_category: str, reference_categories: Sequence[str]) -> float:
    """Hierarchical category match up to depth 3: ``max_y (1/L) sum_{l=1}^L 1(c_l[x]==c_l[y])``."""
    max_depth = 3
    if not item_category or not reference_categories:
        return 0.0
    levels = [p for p in item_category.split("-")[:max_depth] if p]
    if not levels:
        return 0.0
    best = 0.0
    for ref_cat in reference_categories:
        if not ref_cat:
            continue
        ref_levels = [p for p in ref_cat.split("-")[:max_depth] if p]
        comp = min(len(levels), len(ref_levels))
        if comp == 0:
            continue
        score = sum(1 for i in range(comp) if levels[i] == ref_levels[i]) / comp
        if score > best:
            best = score
            if best == 1.0:
                break
    return best


class AlignmentReward:
    """Score format and category matches per step, then compare action counts at episode end."""

    def __init__(
        self,
        *,
        micro_weight: float = 100.0,
        macro_weight: float = 1.0,
        format_penalty: float = 0.0,
        action_weights: Optional[Mapping[str, float]] = None,
        eps: float = 0.1,
    ) -> None:
        self.micro_weight = micro_weight
        self.macro_weight = macro_weight
        self.format_penalty = format_penalty
        self.action_weights = dict(action_weights or DEFAULT_ACTION_WEIGHTS)
        self.eps = eps
        self.session: Optional[SessionData] = None
        self._ref_categories: List[str] = []
        self._gt_actions: List[str] = []
        self._agent_actions: List[str] = []

    def reset(self, session: Optional[SessionData] = None) -> None:
        self.session = session
        self._agent_actions = []
        self._ref_categories = []
        self._gt_actions = []
        if session is None:
            return
        for gt in session.ground_truth:
            act = normalize_action(gt.action)
            if act in ACTIVE_ACTIONS:
                self._gt_actions.append(act)
                prod = session.get_product(gt.target_item_id)
                if prod and prod.category:
                    self._ref_categories.append(prod.category)
        if not self._ref_categories:
            for entry in list(session.user.click_history) + list(session.user.purchase_history):
                cat = str(entry.get("category") or entry.get("cate") or "")
                if cat:
                    self._ref_categories.append(cat)

    def _step_product(self, step: Transition) -> Optional[Product]:
        if self.session is None:
            return None
        for ev in step.events:
            iid = ev.get("item_id")
            if iid:
                return self.session.get_product(str(iid))
        return None

    def _macro_term(self) -> float:
        agent_counts = Counter(a for a in self._agent_actions if a in ACTIVE_ACTIONS)
        gt_counts = Counter(a for a in self._gt_actions if a in ACTIVE_ACTIONS)
        penalty = 0.0
        for act in sorted(set(agent_counts) | set(gt_counts)):
            na = agent_counts.get(act, 0)
            ng = gt_counts.get(act, 0)
            penalty += abs(na - ng) / (ng + self.eps)
        return -penalty

    def __call__(self, before: Observation, step: Transition) -> float:
        del before
        reward = 0.0
        if step.executed is None:
            if not step.truncated or step.reject_reason is not None:
                reward -= self.format_penalty
        else:
            act = normalize_action(step.executed.name)
            self._agent_actions.append(act)
            if act in ACTIVE_ACTIONS:
                prod = self._step_product(step)
                if prod is not None and prod.category:
                    w = self.action_weights.get(act, 0.0)
                    r = max_category_match(prod.category, self._ref_categories)
                    reward += self.micro_weight * (w * r)

        if step.terminated or step.truncated:
            reward += self.macro_weight * self._macro_term()
        return float(reward)
