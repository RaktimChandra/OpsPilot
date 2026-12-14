"""From typed decisions to a sequence of typed actions.

The planner sees the correlation, the severity assessment and the policy
decision. It never sees the signal text. That is the structural half of the
prompt-injection defence: an instruction hidden in an alert body has no
route into this function, because nothing that carries text reaches it
except the extracted, pattern-checked service and environment names.

The plan is a pure function of its inputs, so the same incident planned
twice gives the same actions with the same ids, which is what makes
execution idempotent across retries.
"""

from __future__ import annotations

from dataclasses import dataclass

from opspilot.core.action import Action
from opspilot.core.catalog import (
    AttachSignal,
    OpenIncident,
    OpenTicket,
    PageTeam,
    PostMessage,
    stable_id,
)
from opspilot.core.correlate import Correlation, CorrelationVerdict
from opspilot.core.policy import PolicyDecision
from opspilot.core.severity import SeverityAssessment

__all__ = ["PlanInput", "make_plan"]

_PRIORITY = {"SEV1": "P1", "SEV2": "P2", "SEV3": "P3", "SEV4": "P4"}


@dataclass(frozen=True, slots=True)
class PlanInput:
    signal_id: str
    received_at: str
    correlation: Correlation
    severity: SeverityAssessment
    decision: PolicyDecision


def make_plan(plan_input: PlanInput) -> tuple[Action, ...]:
    correlation = plan_input.correlation
    fingerprint = correlation.fingerprint
    severity = plan_input.severity.severity.value
    decision = plan_input.decision

    if correlation.verdict is CorrelationVerdict.ATTACH:
        assert correlation.incident_id is not None  # noqa: S101
        # Same incident, still happening: record it and page nobody again.
        return (
            AttachSignal(
                incident_id=correlation.incident_id,
                signal_id=plan_input.signal_id,
                received_at=plan_input.received_at,
            ),
        )

    incident_id = stable_id("INC", fingerprint.key, plan_input.signal_id)
    flapping = correlation.verdict is CorrelationVerdict.FLAPPING
    prefix = "[FLAPPING] " if flapping else ""
    title = (
        f"{prefix}{severity} {fingerprint.symptom.value} on {fingerprint.service} "
        f"({fingerprint.environment})"
    )

    actions: list[Action] = [
        OpenIncident(
            incident_id=incident_id,
            service=fingerprint.service,
            environment=fingerprint.environment,
            severity=severity,
            team=decision.team,
            title=title,
            fingerprint=fingerprint.key,
            opened_at=plan_input.received_at,
            signal_id=plan_input.signal_id,
            flapping=flapping,
        )
    ]
    if decision.open_ticket:
        actions.append(
            OpenTicket(
                ticket_id=stable_id("TKT", incident_id),
                queue=decision.ticket_queue,
                title=title,
                priority=_PRIORITY[severity],
                incident_id=incident_id,
            )
        )
    actions.append(
        PostMessage(
            channel=decision.notify_channel,
            text=f"{title} — {incident_id} (rule: {decision.rule.name})",
            message_id=stable_id("MSG", incident_id, decision.notify_channel),
        )
    )
    actions.extend(
        PageTeam(team=team, incident_id=incident_id, subject=title)
        for team in decision.page_teams
    )
    return tuple(actions)
