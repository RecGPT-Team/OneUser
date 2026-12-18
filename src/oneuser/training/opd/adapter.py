from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from .objectives import (
    OPDObjective,
    TrustRegionOPD,
    _require_torch,
    generalized_jsd_loss,
    supervised_action_loss,
    trust_region_teacher,
)


@dataclass(frozen=True)
class PreparedInput:
    inputs: Mapping[str, Any]
    response_start: int


@dataclass(frozen=True)
class TrainingState:
    session_id: str
    context: Any
    privileged_context: Any = None
    gold_token_ids: Any = None
    teacher_response_budget: Optional[int] = None


@dataclass(frozen=True)
class UpdateResult:
    loss: float
    distillation: float
    supervised: float
    guidance_kl_mean: float
    sampled_token_ids: tuple[tuple[int, ...], ...]
    states: int


def prepare_tokens(context, response=None) -> PreparedInput:
    """Prepare text tokens. Multimodal inputs require a custom callback."""
    torch, _ = _require_torch()
    ids = context if response is None else torch.cat((context, response.to(context.device)))
    return PreparedInput(
        {"input_ids": ids.unsqueeze(0), "attention_mask": torch.ones_like(ids).unsqueeze(0)},
        len(context),
    )


class TorchBackend:
    """The prepare callback must append the exact response IDs and rebuild masks and positions."""

    def __init__(
        self,
        model: Any,
        *,
        prepare: Callable = prepare_tokens,
        generation_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.model = model
        self.prepare = prepare
        self.generation_kwargs = dict(
            generation_kwargs or {"max_new_tokens": 512, "do_sample": True, "temperature": 0.8}
        )

    def _inputs(self, context, response):
        torch, _ = _require_torch()
        prepared = self.prepare(context, response)
        inputs = dict(prepared.inputs)
        start = prepared.response_start
        device = next(self.model.parameters()).device
        inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        return inputs, start

    def generate(self, context):
        torch, _ = _require_torch()
        inputs, start = self._inputs(context, None)
        training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                output = self.model.generate(**inputs, **self.generation_kwargs)
        finally:
            self.model.train(training)
        return output[0, start:].detach()

    def score(self, context, response):
        inputs, start = self._inputs(context, response)
        logits = self.model(**inputs).logits
        return logits[:, start - 1 : start - 1 + len(response), :]


class OPDTrainerAdapter:
    """Sample from the student and accumulate gradients over one update."""

    def __init__(
        self,
        student: TorchBackend,
        teacher: TorchBackend,
        *,
        objective: Optional[OPDObjective] = None,
        gold_coefficient: float = 0.1,
        beta: float = 0.5,
        trust_region_kl: float = 0.02,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.objective: OPDObjective = objective or TrustRegionOPD(
            beta=beta,
            trust_region_kl=trust_region_kl,
            gold_coefficient=gold_coefficient,
        )
        teacher.model.requires_grad_(False)
        teacher.model.eval()

    def _sample_responses(self, states):
        for state in states:
            response = self.student.generate(state.context)
            budget = state.teacher_response_budget
            yield state, response, budget is None or len(response) <= budget

    def step(
        self,
        states: Sequence[TrainingState],
        optimizer: Any,
        *,
        gold_weights: Any = None,
    ) -> UpdateResult:
        torch, F = _require_torch()
        self.student.model.train()
        self.teacher.model.eval()
        optimizer.zero_grad(set_to_none=True)
        kd_total = gt_total = kl_sum = 0.0
        tokens = 0
        sampled = []
        obj = self.objective
        try:
            responses = self._sample_responses(states)
            valid_count = len(states)
            if any(state.teacher_response_budget is not None for state in states):
                responses = list(responses)
                valid_count = sum(valid for _, _, valid in responses)
                if not valid_count:
                    raise ValueError("No valid teacher targets in this round")

            for i, (state, response, valid) in enumerate(responses):
                sampled.append(tuple(response.cpu().tolist()))
                if valid:
                    with torch.no_grad():
                        base = self.teacher.score(state.context, response)
                        if obj.dual_teacher and obj.trust_region_kl is not None:
                            privileged = self.teacher.score(state.privileged_context, response)
                            guided, _, kl = trust_region_teacher(
                                privileged, base, kl_budget=obj.trust_region_kl
                            )
                            kl_sum += float(kl.sum())
                            tokens += kl.numel()
                        else:
                            guided = F.log_softmax(base.detach(), dim=-1)
                            tokens += int(response.numel())
                    student = self.student.score(state.context, response)
                    mask = torch.ones(student.shape[:2], dtype=torch.bool, device=student.device)
                    kd = generalized_jsd_loss(
                        student, guided.to(student.device), mask, beta=obj.beta
                    ) / valid_count
                    kd.backward()
                    kd_total += float(kd.detach())
                    del student, guided, base, kd

                if obj.gold_coefficient > 0 and state.gold_token_ids is not None:
                    gold = self.student.score(state.context, state.gold_token_ids)
                    gold_ids = state.gold_token_ids.to(gold.device).unsqueeze(0)
                    gold_mask = torch.ones_like(gold_ids, dtype=torch.bool)
                    gt = supervised_action_loss(gold, gold_ids, gold_mask) / len(states)
                    if gold_weights is not None:
                        gt = gt * gold_weights[i].to(gt)
                    (obj.gold_coefficient * gt).backward()
                    gt_total += float(gt.detach())
                    del gold, gt

            if not all(
                p.grad is None or torch.isfinite(p.grad).all()
                for p in self.student.model.parameters()
            ):
                raise FloatingPointError(
                    "Nonfinite student gradients; optimizer step was not applied"
                )
            optimizer.step()
        except Exception:
            optimizer.zero_grad(set_to_none=True)
            raise
        return UpdateResult(
            kd_total + obj.gold_coefficient * gt_total,
            kd_total,
            gt_total,
            kl_sum / max(1, tokens),
            tuple(sampled),
            len(states),
        )
