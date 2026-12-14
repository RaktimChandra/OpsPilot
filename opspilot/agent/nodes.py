"""One function per pipeline stage.

Each node takes the run state and the run's dependencies and returns the
state with its own slot filled. Nodes never call each other; the order lives
in `graph.py`, in one table, where it can be read.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from opspilot.adapters.systems import Adapters
from opspilot.core.action import Effect, Urgency, WorldView
from opspilot.core.approve import ApprovalGate, ApprovalStatus
from opspilot.core.budget import Budget, BudgetMeter
from opspilot.core.correlate import (
    Correlator,
    Fingerprint,
    OpenIncident,
    Signal,
    SymptomClass,
)
from opspilot.core.plan import PlanInput, make_plan
from opspilot.core.policy import Policy
from opspilot.core.redact import Redactor
from opspilot.core.severity import assess
from opspilot.core.simulate import apply_effect, simulate_plan
from opspilot.core.taint import Taint, quarantine
from opspilot.io.store import Store
from opspilot.model.extract import Extractor

__all__ = ["Deps", "RunState", "RunStatus", "incidents_from_world"]


class RunStatus:
    RUNNING = "running"
    COMPLETED = "completed"
    AWAITING_APPROVAL = "awaiting_approval"
    REFUSED = "refused"
    HALTED = "halted"
    FAILED = "failed"


@dataclass
class Deps:
    store: Store
    extractor: Extractor
    adapters: Adapters = field(default_factory=Adapters)
    redactor: Redactor = field(default_factory=Redactor)
    correlator: Correlator = field(default_factory=Correlator)
    policy: Policy = field(default_factory=Policy)
    gate: ApprovalGate = field(default_factory=ApprovalGate)
    budget: Budget = field(default_factory=Budget)
    clock: Callable[[], float] | None = None


@dataclass
class RunState:
    run_id: str
    signal: Signal
    approvals: Mapping[str, Sequence[str]]
    meter: BudgetMeter
    status: str = RunStatus.RUNNING
    stage: str = "redact"
    reason: str = ""
    trail: list[str] = field(default_factory=list)
    redaction: dict[str, Any] | None = None
    redacted_text: str = ""
    extraction: Any = None
    taint: Taint | None = None
    correlation: Any = None
    severity: Any = None
    decision: Any = None
    plan: tuple[Any, ...] = ()
    simulation: Any = None
    approval: Any = None
    executed: list[dict[str, Any]] = field(default_factory=list)
    record_hash: str = ""

    def as_record(self) -> dict[str, Any]:
        def rec(value: Any) -> Any:
            return value.as_record() if value is not None else None

        return {
            "run_id": self.run_id,
            "status": self.status,
            "stage": self.stage,
            "reason": self.reason,
            "trail": list(self.trail),
            "signal": {
                "signal_id": self.signal.signal_id,
                "received_at": self.signal.received_at.isoformat(),
                "source": self.signal.source,
                "labels": dict(self.signal.labels),
                "redacted_text": self.redacted_text,
            },
            "redaction": self.redaction,
            "extraction": rec(self.extraction),
            "taint": rec(self.taint),
            "correlation": rec(self.correlation),
            "severity": rec(self.severity),
            "decision": rec(self.decision),
            "plan": [action.as_record() for action in self.plan],
            "simulation": rec(self.simulation),
            "approval": rec(self.approval),
            "executed": list(self.executed),
            "budget": self.meter.as_record(),
            "record_hash": self.record_hash,
        }


def incidents_from_world(world: WorldView) -> list[OpenIncident]:
    found: list[OpenIncident] = []
    for incident_id, incident in world.incidents.items():
        service, environment, symptom = str(
            incident.get("fingerprint", "||unknown")
        ).split("|")
        resolved = incident.get("resolved_at")
        found.append(
            OpenIncident(
                incident_id=incident_id,
                fingerprint=Fingerprint(service, environment, SymptomClass(symptom)),
                opened_at=datetime.fromisoformat(str(incident["opened_at"])),
                last_signal_at=datetime.fromisoformat(str(incident["last_signal_at"])),
                signal_count=int(incident.get("signal_count", 1)),
                resolved_at=datetime.fromisoformat(str(resolved)) if resolved else None,
            )
        )
    return found


# -- stages ------------------------------------------------------------------


def redact(state: RunState, deps: Deps, world: WorldView) -> RunState:
    result = deps.redactor.redact(state.signal.text)
    state.redacted_text = result.text
    state.redaction = result.as_record()
    # From here on only the redacted text exists in the run. The original is
    # dropped from the state so nothing downstream can reach it by accident.
    state.signal = replace(state.signal, text=result.text)
    return state


def extract(state: RunState, deps: Deps, world: WorldView) -> RunState:
    result = deps.extractor.extract(
        state.redacted_text, source_id=state.signal.signal_id, meter=state.meter
    )
    # Model-independent: whatever the extractor read after text addressed to
    # the system is quarantined before any later stage can see it.
    cleaned, taint = quarantine(result.extraction, state.redacted_text)
    state.extraction = replace(result, extraction=cleaned)
    state.taint = taint
    return state


def correlate(state: RunState, deps: Deps, world: WorldView) -> RunState:
    state.correlation = deps.correlator.correlate(
        state.signal, state.extraction.extraction, incidents_from_world(world)
    )
    return state


def severity(state: RunState, deps: Deps, world: WorldView) -> RunState:
    fingerprint = state.correlation.fingerprint
    state.severity = assess(
        state.extraction.extraction, fingerprint.symptom, fingerprint.environment
    )
    return state


def policy(state: RunState, deps: Deps, world: WorldView) -> RunState:
    state.decision = deps.policy.decide(
        severity=state.severity.severity,
        fingerprint=state.correlation.fingerprint,
        verdict=state.correlation.verdict,
    )
    return state


def plan(state: RunState, deps: Deps, world: WorldView) -> RunState:
    state.plan = make_plan(
        PlanInput(
            signal_id=state.signal.signal_id,
            received_at=state.signal.received_at.isoformat(),
            correlation=state.correlation,
            severity=state.severity,
            decision=state.decision,
        )
    )
    state.meter.charge_actions(len(state.plan))
    return state


def simulate(state: RunState, deps: Deps, world: WorldView) -> RunState:
    state.simulation = simulate_plan(state.plan, world)
    return state


def approve(state: RunState, deps: Deps, world: WorldView) -> RunState:
    outcome = deps.gate.review(
        state.simulation, state.approvals, state.signal.received_at
    )
    state.approval = outcome
    if outcome.status is ApprovalStatus.PENDING:
        state.status = RunStatus.AWAITING_APPROVAL
        state.reason = outcome.reason
    elif outcome.status is ApprovalStatus.REFUSED:
        state.status = RunStatus.REFUSED
        state.reason = outcome.reason
    return state


def execute(state: RunState, deps: Deps, world: WorldView) -> RunState:
    current = world
    for step in state.simulation.steps:
        action = step.action
        if deps.store.is_applied(action.action_id):
            state.executed.append(
                {"action_id": action.action_id, "status": "already_applied"}
            )
            continue
        grant = state.approval.grants[action.action_id]
        try:
            effect = action.apply(current, grant)
        except (PermissionError, RuntimeError) as error:
            state.status = RunStatus.FAILED
            state.reason = str(error)
            break
        _dispatch(deps.adapters, action.action_id, action, effect, current)
        current = apply_effect(current, action, effect)
        deps.store.mark_applied(action.action_id)
        deps.store.save_world(current)
        state.executed.append(
            {
                "action_id": action.action_id,
                "status": "applied",
                "approved_by": list(grant.approved_by),
                "inverse": step.inverse.describe() if step.inverse else None,
                "effect": effect.as_record(),
            }
        )
    return state


def _dispatch(
    adapters: Adapters, key: str, action: Any, effect: Effect, world: WorldView
) -> None:
    """Turn a verified effect into calls on the external systems."""
    for target in effect.creates:
        kind, _, ident = target.partition(":")
        if kind == "ticket":
            adapters.tickets.create(ident, dict(action.created_fields(target)), key=key)
    for change in effect.material_changes:
        kind, _, ident = change.target.partition(":")
        if kind == "ticket":
            adapters.tickets.update(
                ident,
                {change.field_name: change.after},
                key=f"{key}:{change.field_name}",
            )
    for notification in effect.notifications:
        if notification.channel.startswith("oncall:"):
            team = notification.channel.split(":", 1)[1]
            if notification.urgency is Urgency.PAGE:
                adapters.oncall.page(
                    team, notification.recipients, notification.subject, key=key
                )
            else:
                adapters.oncall.withdraw(team, notification.recipients, key=key)
        else:
            adapters.chat.post(notification.channel, notification.subject, key=key)
    if getattr(action, "kind", "") == "delete_message":
        adapters.chat.delete(action.channel, action.message_id, key=key)
