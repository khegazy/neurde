# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plan the global steps and the branch step of each isoflop cooldown.

A cooldown ends at the step where the cumulative FLOPs reach the budget. It starts at a
branch step that is never before the end of the warmup. A budget that does not fit
raises ``InfeasibleBudgetPlanError`` with a reason code, and the manifest records it.

This is a separate file because ``manifest.py`` calls the planner and the tests import
its reason codes. The arithmetic stays apart from the manifest records and from the
Hydra overrides that ``manifest.py`` assembles.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.campaigns.scaling.campaign_schema import CampaignSpec
from neurde.campaigns.scaling.flop_planner import FlopPlan

# Skip reasons surfaced in the manifest (per width × budget, not whole seed).
REASON_BELOW_SINGLE_STEP = "below_single_step"
REASON_BELOW_WARMUP = "below_warmup"
REASON_BELOW_MIN_STEPS = "below_min_steps"
REASON_INSUFFICIENT_SPAN = "insufficient_span"


@dataclass(frozen=True)
class CooldownStepPlan:
    """
    The steps of one isoflop cooldown.

    Args:
        flop_budget: The target cumulative training FLOPs at the end of the cooldown.
        budget_label: The short label of the budget, such as ``b1e14``.
        cooldown_from_step: The global step where the cooldown starts, the branch step.
        cooldown_to_step: The global step where the cooldown ends, exclusive.
        cooldown_span_steps: The number of steps from start to end.
        flops_per_step: The FLOPs of one optimizer step.
        flops_projected_total: The projected cumulative FLOPs at the end, with the
            warmup steps included.
        warmup_steps: The steps of the warmup.
    """

    flop_budget: float
    budget_label: str
    cooldown_from_step: int
    cooldown_to_step: int
    cooldown_span_steps: int
    flops_per_step: int
    flops_projected_total: int
    warmup_steps: int


class InfeasibleBudgetPlanError(ValueError):
    """
    A budget that does not fit one width, while the seed of that width can still run.

    Args:
        code: The reason code, one of the ``REASON_*`` constants.
        message: The text of the reason.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def format_flop_budget_label(budget: float) -> str:
    """
    Name a FLOP budget in a short label.

    Args:
        budget: The budget in FLOPs. Positive.

    Returns:
        The label ``b<mantissa>e<exponent>``, such as ``b5e13`` or ``b1.5e14``. The
        mantissa has the fewest digits that give the budget back exactly, so two
        different budgets never share a label.

    Raises:
        ValueError: If the budget is not positive.
    """
    if budget <= 0:
        raise ValueError(f"flop budget must be positive, got {budget}")
    digits = next(d for d in range(17) if float(f"{budget:.{d}e}") == budget)
    mantissa, exponent = f"{budget:.{digits}e}".split("e")
    return f"b{mantissa}e{int(exponent)}"


def plan_cooldown_steps(
    flop_budget: float,
    flop_plan: FlopPlan,
    campaign: CampaignSpec,
) -> CooldownStepPlan:
    """
    Plan one isoflop cooldown of one width.

    The steps follow this picture, with a constant ``F_step`` for each optimizer step:

    - The seed job runs the ``fixed_warmup`` scheduler on the steps ``[0, g_from)``. The
      warmup ramp comes first, then a flat learning rate. It saves a checkpoint at each
      ``g_from``, the first cooldown step after a resume.
    - The cooldown job resumes at ``g_from`` and runs the ``cooldown`` scheduler up to
      ``g_to``. The trainer treats ``g_to`` as an exclusive stop on the global axis.

    The projected training FLOPs are ``g_to * F_step``, and they include the warmup
    steps. The first end step is the budget over ``F_step``, rounded down and capped at
    ``compute.max_steps``, and the cooldown never ends after it. The span is at least
    ``cooldown_span_min_steps`` and at least ``cooldown_stage_fraction`` of the end
    step. The start step is the later of the warmup end and the end step less the span.
    The warmup can leave less than the span, and then the cooldown is shorter.

    The planner raises ``InfeasibleBudgetPlanError`` in four cases. The budget is below
    one optimizer step (``below_single_step``). The steps that the budget allows do not
    clear the warmup (``below_warmup``). They are fewer than ``compute.min_steps``
    (``below_min_steps``). The end step, capped by ``compute.max_steps``, does not
    exceed the warmup end (``insufficient_span``).

    Args:
        flop_budget: The target cumulative training FLOPs at the end of the cooldown.
        flop_plan: The FLOP estimate of one optimizer step of the width.
        campaign: The campaign spec.

    Returns:
        The steps of the cooldown.

    Raises:
        InfeasibleBudgetPlanError: If the budget does not fit the width.
    """
    cfg = campaign.compute
    f_step = max(1, int(flop_plan.flops_per_optimizer_step))
    warmup = int(campaign.training.warmup_steps)

    if float(flop_budget) < float(f_step):
        raise InfeasibleBudgetPlanError(
            REASON_BELOW_SINGLE_STEP,
            f"Budget {flop_budget:.3e} is below one optimizer step "
            f"({f_step} FLOPs) at this width; use a larger isoflop budget.",
        )

    g_to_cap = int(flop_budget // f_step)
    if g_to_cap <= warmup:
        raise InfeasibleBudgetPlanError(
            REASON_BELOW_WARMUP,
            f"Budget {flop_budget:.3e} allows {g_to_cap} steps at {f_step} FLOPs/step, "
            f"which does not clear warmup_steps={warmup}; use a larger budget.",
        )

    if int(cfg.min_steps) > g_to_cap:
        raise InfeasibleBudgetPlanError(
            REASON_BELOW_MIN_STEPS,
            f"Budget {flop_budget:.3e} allows {g_to_cap} steps but "
            f"compute.min_steps={cfg.min_steps}; increase budget or lower min_steps.",
        )

    g_to = g_to_cap
    if cfg.max_steps is not None:
        g_to = min(g_to, int(cfg.max_steps))

    span = max(
        int(cfg.cooldown_span_min_steps),
        int(round(g_to * cfg.cooldown_stage_fraction)),
    )

    # Cooldown cannot branch until warmup is finished (first cooldown global step).
    g_from = max(warmup, g_to - span)

    if g_to <= g_from:
        raise InfeasibleBudgetPlanError(
            REASON_INSUFFICIENT_SPAN,
            f"Budget {flop_budget:.3e} cannot fit warmup_steps={warmup} plus a "
            f"cooldown span (g_from={g_from}, g_to={g_to}); increase the budget or "
            "compute.max_steps.",
        )

    return CooldownStepPlan(
        flop_budget=float(flop_budget),
        budget_label=format_flop_budget_label(flop_budget),
        cooldown_from_step=int(g_from),
        cooldown_to_step=int(g_to),
        cooldown_span_steps=int(g_to - g_from),
        flops_per_step=f_step,
        flops_projected_total=int(g_to * f_step),
        warmup_steps=warmup,
    )
