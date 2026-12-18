"""OPD worker loss hooks for ROLL and verl."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .objectives import (
    _require_torch,
    generalized_jsd_loss,
    supervised_action_loss,
    trust_region_teacher,
)


@dataclass(frozen=True)
class OPDLossConfig:
    beta: float = 0.5
    gold_coefficient: float = 0.1
    trust_region_kl: Optional[float] = 0.02
    dual_teacher: bool = True
    backward_scale: float = 1.0


LossConfig = OPDLossConfig


def paired_row_weights(state_count: int, gold_weights: Any = None):
    """State weights with GT class multipliers, fixed before splitting the update."""
    torch, _ = _require_torch()
    weights = torch.full((2 * state_count,), 1 / state_count, dtype=torch.float64)
    if gold_weights is not None:
        weights[state_count:] *= gold_weights.to(weights)
    return {
        "opd_kind": torch.tensor([0] * state_count + [1] * state_count, dtype=torch.long),
        "opd_weight": weights,
    }


def align_response_logits(logits, response_start, response_mask):
    """Gather logits at P-1 for left-padded prompts and right-padded responses."""
    torch, _ = _require_torch()
    rows, length, _ = logits.shape
    offsets = torch.arange(response_mask.shape[1], device=logits.device)[None, :]
    positions = response_start[:, None] + offsets
    row = torch.arange(rows, device=logits.device)[:, None]
    return logits[row, (positions - 1).clamp_max(length - 1)]


def worker_loss(logits, batch: Mapping[str, Any], config: OPDLossConfig):
    """Sum globally weighted sampled (kind=0) and GT (kind=1) row losses."""
    torch, F = _require_torch()
    targets, mask = batch["opd_target_ids"], batch["opd_response_mask"]
    aligned = align_response_logits(logits, batch["opd_response_start"], mask)
    kinds, weights = batch["opd_kind"], batch["opd_weight"]
    kd = aligned.reshape(-1)[:0].sum()
    gt = kd
    kl_sum, token_count = 0.0, 0
    for i in range(len(logits)):
        size = int(mask[i].sum())
        row, active = aligned[i : i + 1, :size], mask[i : i + 1, :size]
        if int(kinds[i]) == 0:
            base = batch["opd_teacher_base_logits"][i : i + 1, :size]
            has_priv = config.dual_teacher and "opd_teacher_privileged_logits" in batch
            with torch.no_grad():
                if has_priv and config.trust_region_kl is not None:
                    privileged = batch["opd_teacher_privileged_logits"][i : i + 1, :size]
                    guided, _, kl = trust_region_teacher(
                        privileged, base, kl_budget=config.trust_region_kl
                    )
                    kl_sum += float(kl[active].sum())
                else:
                    guided = F.log_softmax(base.detach().to(row.dtype), dim=-1)
                token_count += int(active.sum())
            kd = kd + weights[i] * generalized_jsd_loss(
                row, guided, active, beta=config.beta
            )
        else:
            gt = gt + weights[i] * supervised_action_loss(
                row, targets[i : i + 1, :size], active
            )
    total = (
        kd + config.gold_coefficient * gt
        if config.gold_coefficient > 0
        else kd
    )
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite OPD loss")
    metrics = {
        "opd/loss_sum": float(total.detach()),
        "opd/distillation_sum": float(kd.detach()),
        "opd/grounding_sum": float(gt.detach()),
        "opd/guidance_kl_sum": kl_sum,
        "opd/guidance_tokens": token_count,
    }
    return total * config.backward_scale, metrics


def roll_opd_loss(config: OPDLossConfig):
    """ROLL TrainStrategy loss_func(data: DataProto, output_tensor)."""

    def loss_func(data, output_tensor):
        return worker_loss(output_tensor, data.batch, config)

    return loss_func


roll_loss = roll_opd_loss


def verl_opd_loss(config: OPDLossConfig):
    """Hook for verl TrainingWorker.set_loss_fn. The forward step must return logits."""

    def loss_func(model_output, data, dp_group=None):
        del dp_group
        loss, metrics = worker_loss(model_output["logits"], data, config)
        from verl.utils.metric import AggregationType, Metric

        return loss, Metric.from_dict(metrics, aggregation=AggregationType.SUM)

    return loss_func


verl_loss = verl_opd_loss
