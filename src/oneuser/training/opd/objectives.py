"""On-policy distillation losses for Python sequences and PyTorch tensors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple


def _is_torch_tensor(value: Any) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "device")


def _require_torch():
    import torch
    import torch.nn.functional as F

    return torch, F


@dataclass(frozen=True)
class OPDLoss:
    total: Any
    distillation: Any
    supervised: Any
    guidance_kl_mean: Any
    guidance_scale_mean: Any


def _py_log_softmax(vec: Sequence[float], temperature: float = 1.0) -> list[float]:
    scaled = [float(v) / temperature for v in vec]
    m = max(scaled)
    log_z = m + math.log(sum(math.exp(x - m) for x in scaled))
    return [x - log_z for x in scaled]


def _py_kl_from_logprobs(log_p: Sequence[float], log_q: Sequence[float]) -> float:
    val = sum(math.exp(lp) * (lp - lq) for lp, lq in zip(log_p, log_q))
    return max(0.0, val)


def _py_generalized_jsd_token(
    log_student: Sequence[float], log_teacher: Sequence[float], beta: float
) -> float:
    if beta == 0.0:
        return _py_kl_from_logprobs(log_teacher, log_student)
    if beta == 1.0:
        return _py_kl_from_logprobs(log_student, log_teacher)
    lb = math.log(beta)
    l1b = math.log1p(-beta)
    log_mix = []
    for ls, lt in zip(log_student, log_teacher):
        a, b = ls + l1b, lt + lb
        hi, lo = (a, b) if a >= b else (b, a)
        log_mix.append(hi + math.log1p(math.exp(lo - hi)))
    return beta * _py_kl_from_logprobs(log_teacher, log_mix) + (
        1.0 - beta
    ) * _py_kl_from_logprobs(log_student, log_mix)


def _py_trust_region_row(
    priv_logits: Sequence[Sequence[float]],
    base_logits: Sequence[Sequence[float]],
    kl_budget: float = 0.02,
    maximum_scale: float = 1.0,
    search_steps: int = 8,
    temperature: float = 1.0,
) -> Tuple[list[list[float]], list[float], list[float]]:
    guided_rows: list[list[float]] = []
    scales: list[float] = []
    kls: list[float] = []
    for p_tok, b_tok in zip(priv_logits, base_logits):
        lp = _py_log_softmax(p_tok, temperature)
        lb = _py_log_softmax(b_tok, temperature)
        res = [p - b for p, b in zip(lp, lb)]

        def interp(sc: float) -> list[float]:
            return _py_log_softmax([b + sc * r for b, r in zip(lb, res)], 1.0)

        full = lp if maximum_scale == 1.0 else interp(maximum_scale)
        full_kl = _py_kl_from_logprobs(full, lb)
        if full_kl <= kl_budget:
            guided_rows.append(full)
            scales.append(maximum_scale)
            kls.append(full_kl)
            continue
        lo, hi = 0.0, maximum_scale
        for _ in range(search_steps):
            mid = 0.5 * (lo + hi)
            cand = interp(mid)
            if _py_kl_from_logprobs(cand, lb) <= kl_budget:
                lo = mid
            else:
                hi = mid
        g = interp(lo)
        guided_rows.append(g)
        scales.append(lo)
        kls.append(_py_kl_from_logprobs(g, lb))
    return guided_rows, scales, kls


def action_class_weights(actions, frequencies: Mapping[str, float], power: float = 0.5, cap: float = 2.0):
    """Inverse-frequency GT weights with update mean 1 and a final cap."""
    raw_vals = [float(frequencies[a]) ** (-power) for a in actions]
    lo, hi = 0.0, 1.0 / min(raw_vals)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        mean_val = sum(min(cap, mid * v) for v in raw_vals) / len(raw_vals)
        if mean_val < 1.0:
            lo = mid
        else:
            hi = mid
    scaled = [min(cap, hi * v) for v in raw_vals]
    try:
        torch, _ = _require_torch()
        return torch.tensor(scaled, dtype=torch.float64)
    except ImportError:
        return tuple(scaled)


def _action_mean_torch(token_loss, mask, weights=None):
    counts = mask.sum(-1)
    per_row = token_loss.masked_fill(~mask, 0).sum(-1) / counts.clamp_min(1)
    if weights is not None:
        per_row = per_row * weights.to(per_row)
    return per_row.sum() / (counts > 0).sum().clamp_min(1)


def trust_region_teacher(
    privileged_logits: Any,
    base_logits: Any,
    *,
    kl_budget: float = 0.02,
    maximum_scale: float = 1.0,
    search_steps: int = 8,
    temperature: float = 1.0,
):
    """Constrain the privileged teacher to a KL ball around the base teacher."""
    if not _is_torch_tensor(privileged_logits):
        guided_all, scales_all, kls_all = [], [], []
        for p_row, b_row in zip(privileged_logits, base_logits):
            g, s, k = _py_trust_region_row(
                p_row, b_row, kl_budget, maximum_scale, search_steps, temperature
            )
            guided_all.append(g)
            scales_all.append(s)
            kls_all.append(k)
        return guided_all, scales_all, kls_all

    torch, F = _require_torch()
    dtype = (
        torch.float64
        if torch.float64 in (privileged_logits.dtype, base_logits.dtype)
        else torch.float32
    )
    privileged = F.log_softmax(privileged_logits.detach().to(dtype) / temperature, dim=-1)
    base = F.log_softmax(base_logits.detach().to(dtype) / temperature, dim=-1)
    residual = privileged - base
    scale_shape = (*privileged.shape[:-1], 1)

    def interpolate(scale):
        return F.log_softmax(base + scale * residual, dim=-1)

    upper = privileged.new_full(scale_shape, maximum_scale)
    full = privileged if maximum_scale == 1 else interpolate(upper)
    full_kl = (full.exp() * (full - base)).sum(-1).clamp_min(0)
    constrained = full_kl > kl_budget
    lower = torch.zeros_like(upper)
    for _ in range(search_steps):
        middle = (lower + upper) * 0.5
        candidate = interpolate(middle)
        feasible = ((candidate.exp() * (candidate - base)).sum(-1) <= kl_budget).unsqueeze(-1)
        lower = torch.where(feasible, middle, lower)
        upper = torch.where(feasible, upper, middle)
    scale = torch.where(
        constrained, lower.squeeze(-1), torch.full_like(full_kl, maximum_scale)
    )
    guided = torch.where(constrained.unsqueeze(-1), interpolate(scale.unsqueeze(-1)), full)
    kl = (guided.exp() * (guided - base)).sum(-1).clamp_min(0)
    return guided, scale.detach(), kl.detach()


def generalized_jsd_loss(
    student_logits: Any,
    teacher_log_probs: Any,
    response_mask: Any,
    *,
    beta: float = 0.5,
):
    """Action-mean generalized JSD on response tokens (beta=0 Forward KL, beta=1 Reverse KL)."""
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0.0, 1.0]")
    if not _is_torch_tensor(student_logits):
        row_means: list[float] = []
        for s_row, t_row, m_row in zip(student_logits, teacher_log_probs, response_mask):
            tok_vals = [
                _py_generalized_jsd_token(_py_log_softmax(s_tok), t_tok, beta)
                for s_tok, t_tok, keep in zip(s_row, t_row, m_row)
                if keep
            ]
            if tok_vals:
                row_means.append(sum(tok_vals) / len(tok_vals))
        return sum(row_means) / len(row_means) if row_means else 0.0

    torch, F = _require_torch()
    mask = response_mask.bool()
    dtype = (
        torch.float64
        if torch.float64 in (student_logits.dtype, teacher_log_probs.dtype)
        else torch.float32
    )
    student = F.log_softmax(student_logits.to(dtype), dim=-1)
    teacher = teacher_log_probs.detach().to(dtype)
    if beta == 0:
        divergence = F.kl_div(student, teacher, reduction="none", log_target=True)
    elif beta == 1:
        divergence = F.kl_div(teacher, student, reduction="none", log_target=True)
    else:
        mixture = torch.logaddexp(
            student + math.log1p(-beta), teacher + math.log(beta)
        )
        divergence = beta * F.kl_div(mixture, teacher, reduction="none", log_target=True)
        divergence += (1 - beta) * F.kl_div(
            mixture, student, reduction="none", log_target=True
        )
    return _action_mean_torch(divergence.sum(-1), mask)


def supervised_action_loss(
    student_logits: Any,
    gold_token_ids: Any,
    gold_mask: Any,
    *,
    gold_weights: Any = None,
):
    """Action-mean next-token cross entropy for paired logged responses."""
    if not _is_torch_tensor(student_logits):
        row_losses: list[float] = []
        active_rows = 0
        for idx, (s_row, id_row, m_row) in enumerate(
            zip(student_logits, gold_token_ids, gold_mask)
        ):
            tok_losses = [
                -_py_log_softmax(s_tok)[int(tid)]
                for s_tok, tid, keep in zip(s_row, id_row, m_row)
                if keep
            ]
            if tok_losses:
                active_rows += 1
                w = float(gold_weights[idx]) if gold_weights is not None else 1.0
                row_losses.append(w * (sum(tok_losses) / len(tok_losses)))
        return sum(row_losses) / max(1, active_rows)

    torch, F = _require_torch()
    mask = gold_mask.bool()
    safe_ids = gold_token_ids.long().masked_fill(~mask, 0)
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    log_probs = F.log_softmax(student_logits.to(dtype), dim=-1)
    chosen = log_probs.gather(-1, safe_ids.unsqueeze(-1)).squeeze(-1)
    return _action_mean_torch(-chosen, mask, gold_weights)


def _teacher_log_probs(teacher_logits: Any, temperature: float = 1.0):
    if not _is_torch_tensor(teacher_logits):
        return [
            [_py_log_softmax(tok, temperature) for tok in row]
            for row in teacher_logits
        ]
    torch, F = _require_torch()
    dtype = torch.float64 if teacher_logits.dtype == torch.float64 else torch.float32
    return F.log_softmax(teacher_logits.detach().to(dtype) / temperature, dim=-1)


def opd_loss(
    student_logits: Any,
    base_teacher_logits: Any,
    response_mask: Any,
    *,
    privileged_teacher_logits: Any = None,
    gold_student_logits: Any = None,
    gold_token_ids: Any = None,
    gold_mask: Any = None,
    gold_weights: Any = None,
    gold_coefficient: float = 0.0,
    beta: float = 0.5,
    trust_region_kl: Optional[float] = None,
    temperature: float = 1.0,
) -> OPDLoss:
    """Combine distillation with optional supervised loss on paired responses."""
    is_tensor = _is_torch_tensor(student_logits)
    if privileged_teacher_logits is not None and trust_region_kl is not None:
        guided, scales, guidance_kl = trust_region_teacher(
            privileged_teacher_logits,
            base_teacher_logits,
            kl_budget=trust_region_kl,
            temperature=temperature,
        )
    else:
        guided = _teacher_log_probs(base_teacher_logits, temperature=temperature)
        scales = None
        guidance_kl = None

    kd = generalized_jsd_loss(student_logits, guided, response_mask, beta=beta)

    has_gt = (
        gold_coefficient > 0.0
        and gold_student_logits is not None
        and gold_token_ids is not None
        and gold_mask is not None
    )
    if has_gt:
        gt = supervised_action_loss(
            gold_student_logits, gold_token_ids, gold_mask, gold_weights=gold_weights
        )
        total = kd + gold_coefficient * gt
    else:
        gt = kd.detach() * 0 if is_tensor else 0.0
        total = kd

    if is_tensor:
        zero = total.detach() * 0
        if guidance_kl is not None and scales is not None:
            active_mask = response_mask.bool()
            active_kl = guidance_kl[active_mask]
            active_scale = scales[active_mask]
            kl_mean = active_kl.mean() if active_kl.numel() else zero
            scale_mean = active_scale.mean() if active_scale.numel() else zero
        else:
            kl_mean = zero
            scale_mean = zero + 1.0
        return OPDLoss(
            total=total,
            distillation=kd.detach(),
            supervised=gt.detach() if _is_torch_tensor(gt) else zero,
            guidance_kl_mean=kl_mean,
            guidance_scale_mean=scale_mean,
        )

    if guidance_kl is not None and scales is not None:
        flat_kl = [
            k
            for k_row, m_row in zip(guidance_kl, response_mask)
            for k, keep in zip(k_row, m_row)
            if keep
        ]
        flat_sc = [
            s
            for s_row, m_row in zip(scales, response_mask)
            for s, keep in zip(s_row, m_row)
            if keep
        ]
        kl_mean_f = sum(flat_kl) / len(flat_kl) if flat_kl else 0.0
        scale_mean_f = sum(flat_sc) / len(flat_sc) if flat_sc else 1.0
    else:
        kl_mean_f = 0.0
        scale_mean_f = 1.0
    return OPDLoss(
        total=float(total),
        distillation=float(kd),
        supervised=float(gt),
        guidance_kl_mean=kl_mean_f,
        guidance_scale_mean=scale_mean_f,
    )


class OPDObjective(Protocol):
    name: str
    beta: float
    dual_teacher: bool
    gold_coefficient: float
    trust_region_kl: Optional[float]

    def compute(
        self,
        student_logits: Any,
        base_teacher_logits: Any,
        response_mask: Any,
        *,
        privileged_teacher_logits: Any = None,
        gold_student_logits: Any = None,
        gold_token_ids: Any = None,
        gold_mask: Any = None,
        gold_weights: Any = None,
    ) -> OPDLoss: ...


class _BaseOPD:
    name: str = "opd"
    dual_teacher: bool = False

    def __init__(
        self,
        *,
        beta: float,
        gold_coefficient: float = 0.0,
        trust_region_kl: Optional[float] = None,
        temperature: float = 1.0,
    ) -> None:
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta must be in [0.0, 1.0]")
        self.beta = float(beta)
        self.gold_coefficient = float(gold_coefficient)
        self.trust_region_kl = (
            float(trust_region_kl) if trust_region_kl is not None else None
        )
        self.temperature = float(temperature)

    def compute(
        self,
        student_logits: Any,
        base_teacher_logits: Any,
        response_mask: Any,
        *,
        privileged_teacher_logits: Any = None,
        gold_student_logits: Any = None,
        gold_token_ids: Any = None,
        gold_mask: Any = None,
        gold_weights: Any = None,
    ) -> OPDLoss:
        if self.dual_teacher and privileged_teacher_logits is None:
            raise ValueError(f"{type(self).__name__} requires privileged_teacher_logits")
        return opd_loss(
            student_logits,
            base_teacher_logits,
            response_mask,
            privileged_teacher_logits=privileged_teacher_logits if self.dual_teacher else None,
            gold_student_logits=gold_student_logits,
            gold_token_ids=gold_token_ids,
            gold_mask=gold_mask,
            gold_weights=gold_weights,
            gold_coefficient=self.gold_coefficient,
            beta=self.beta,
            trust_region_kl=self.trust_region_kl,
            temperature=self.temperature,
        )


class ForwardKLOPD(_BaseOPD):
    """Minimize KL(teacher || student) on student samples."""

    name = "forward_kl"
    dual_teacher = False

    def __init__(self, *, gold_coefficient: float = 0.0, temperature: float = 1.0) -> None:
        super().__init__(beta=0.0, gold_coefficient=gold_coefficient, temperature=temperature)


class ReverseKLOPD(_BaseOPD):
    """Minimize KL(student || teacher) on student samples."""

    name = "reverse_kl"
    dual_teacher = False

    def __init__(self, *, gold_coefficient: float = 0.0, temperature: float = 1.0) -> None:
        super().__init__(beta=1.0, gold_coefficient=gold_coefficient, temperature=temperature)


class GKDOPD(_BaseOPD):
    """Minimize generalized Jensen–Shannon divergence for 0 < beta < 1."""

    name = "gkd"
    dual_teacher = False

    def __init__(
        self,
        *,
        beta: float = 0.5,
        gold_coefficient: float = 0.0,
        temperature: float = 1.0,
    ) -> None:
        if not (0.0 < beta < 1.0):
            raise ValueError("GKDOPD requires 0.0 < beta < 1.0")
        super().__init__(beta=beta, gold_coefficient=gold_coefficient, temperature=temperature)


class TrustRegionOPD(_BaseOPD):
    """Constrain the privileged teacher by a KL budget with optional paired supervision."""

    name = "trust_region"
    dual_teacher = True

    def __init__(
        self,
        *,
        beta: float = 0.5,
        trust_region_kl: float = 0.02,
        gold_coefficient: float = 0.1,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(
            beta=beta,
            gold_coefficient=gold_coefficient,
            trust_region_kl=trust_region_kl,
            temperature=temperature,
        )


BUILTIN_OPD_OBJECTIVES: Mapping[str, type[_BaseOPD]] = {
    "forward_kl": ForwardKLOPD,
    "reverse_kl": ReverseKLOPD,
    "gkd": GKDOPD,
    "jsd": GKDOPD,
    "trust_region": TrustRegionOPD,
}


def build_opd_objective(name: str = "gkd", **kwargs: Any) -> OPDObjective:
    key = name.strip().lower()
    if key in BUILTIN_OPD_OBJECTIVES:
        return BUILTIN_OPD_OBJECTIVES[key](**kwargs)
    raise ValueError(
        f"Unknown OPD objective {name!r}; choose from {sorted(BUILTIN_OPD_OBJECTIVES)}"
    )
