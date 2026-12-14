"""The only place an `ExecutionGrant` can be minted.

Approval is of a *plan*, at the tier of its worst step, and of a specific
simulated outcome: a human approves the `plan_id`, which is a fingerprint of
every step's effect. If the world moves and the plan re-simulates to
something else, the old approval does not carry over, because it no longer
names the plan on the table.

Below the human threshold, the gate signs grants itself as `opspilot:auto`
and the record says so. Above it, the gate refuses to mint anything until
enough distinct humans have approved this exact plan id.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from opspilot.core.action import ApprovalTier, ExecutionGrant
from opspilot.core.simulate import PlanSimulation

__all__ = ["AUTO_APPROVER", "ApprovalGate", "ApprovalOutcome", "ApprovalStatus"]

AUTO_APPROVER = "opspilot:auto"

_HUMANS_NEEDED = {
    ApprovalTier.AUTO: 0,
    ApprovalTier.NOTIFY: 0,
    ApprovalTier.REVIEW: 1,
    ApprovalTier.TWO_PERSON: 2,
}


class ApprovalStatus(StrEnum):
    APPROVED = "approved"
    PENDING = "pending"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class ApprovalOutcome:
    status: ApprovalStatus
    tier: ApprovalTier
    plan_id: str
    approvers: tuple[str, ...]
    humans_needed: int
    grants: Mapping[str, ExecutionGrant]
    reason: str = ""

    def as_record(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "tier": self.tier.value,
            "plan_id": self.plan_id,
            "approvers": list(self.approvers),
            "humans_needed": self.humans_needed,
            "granted_actions": sorted(self.grants),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ApprovalGate:
    """Decides whether a simulated plan may run, and mints its grants."""

    def review(
        self,
        simulation: PlanSimulation,
        approvals: Mapping[str, Sequence[str]],
        now: datetime,
    ) -> ApprovalOutcome:
        tier = simulation.tier
        plan_id = simulation.plan_id

        if tier is ApprovalTier.FORBIDDEN:
            return ApprovalOutcome(
                ApprovalStatus.REFUSED,
                tier,
                plan_id,
                (),
                0,
                {},
                "a step in the plan is forbidden by policy",
            )
        if simulation.blocked:
            blocked = [
                f"{step.action.describe()}: {'; '.join(step.blocked)}"
                for step in simulation.steps
                if step.blocked
            ]
            return ApprovalOutcome(
                ApprovalStatus.REFUSED,
                tier,
                plan_id,
                (),
                0,
                {},
                "preconditions fail: " + " | ".join(blocked),
            )

        needed = _HUMANS_NEEDED[tier]
        humans = tuple(
            dict.fromkeys(
                name for name in approvals.get(plan_id, ()) if name != AUTO_APPROVER
            )
        )
        if len(humans) < needed:
            return ApprovalOutcome(
                ApprovalStatus.PENDING,
                tier,
                plan_id,
                humans,
                needed,
                {},
                f"{tier.value} tier needs {needed} distinct human approver(s) of plan "
                f"{plan_id}; have {len(humans)}",
            )

        approvers = humans if humans else (AUTO_APPROVER,)
        grants: dict[str, ExecutionGrant] = {}
        for step in simulation.steps:
            step_approvers = approvers
            if step.tier is ApprovalTier.TWO_PERSON and len(step_approvers) < 2:
                step_approvers = (*step_approvers, AUTO_APPROVER)  # pragma: no cover
            grants[step.action.action_id] = ExecutionGrant(
                action_id=step.action.action_id,
                effect_digest=step.digest,
                tier=step.tier,
                approved_by=step_approvers,
                approved_at=now,
                reason=f"plan {plan_id} approved at {tier.value}",
            )
        return ApprovalOutcome(
            ApprovalStatus.APPROVED,
            tier,
            plan_id,
            approvers,
            needed,
            grants,
            "auto-approved below the human threshold" if needed == 0 else "approved",
        )
