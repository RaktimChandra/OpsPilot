"""The concrete actions the planner may propose, and the ones that undo them.

Every action here obeys the contract in `action.py`: it simulates against a
`WorldView` without touching anything, it says how to undo itself, and it
never declares its own approval tier. Adding an action to this file cannot
add an unguarded capability, because the gate reads consequences, not names.

Two design choices worth defending:

  * **Paging is reversible**, in the sense that matters. A page cannot be
    un-sent, but it can be withdrawn: the responders are told to stand down
    and the incident is resolved in the paging system. Declaring a page
    irreversible would push every page to two-person approval and train
    operators to rubber-stamp; declaring it reversible *with an inverse that
    actually exists* is honest.

  * **Field edits share one inverse**, `RestoreFields`, built from the
    simulated `before` values. The undo is therefore computed from the same
    diff the human approved, not written separately and hoped to match.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from opspilot.core.action import (
    Action,
    Change,
    Effect,
    Notification,
    Precondition,
    PreconditionResult,
    Urgency,
    WorldView,
)

__all__ = [
    "AttachSignal",
    "CloseIncident",
    "CloseTicket",
    "Creates",
    "DeleteMessage",
    "OpenIncident",
    "OpenTicket",
    "PageTeam",
    "PostMessage",
    "RestoreFields",
    "SetSeverity",
    "WithdrawPage",
    "stable_id",
]


def stable_id(prefix: str, *parts: str) -> str:
    """A deterministic id from its ingredients, so a replay mints the same ids."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8].upper()
    return f"{prefix}-{digest}"


class Creates:
    """Mixin for actions that bring entities into existence.

    `created_fields` is what the entity starts with. It is separate from
    `Effect.changes` because a creation has no `before`, and the effect stays
    a pure diff of things that already existed.
    """

    def created_fields(self, target: str) -> Mapping[str, Any]:  # pragma: no cover
        raise NotImplementedError


# -- preconditions -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _IncidentExists(Precondition):
    incident_id: str = ""

    def check(self, world: WorldView) -> PreconditionResult:
        if world.incident(self.incident_id) is None:
            return PreconditionResult.failed(f"{self.incident_id} does not exist")
        return PreconditionResult.passed()


@dataclass(frozen=True, slots=True)
class _IncidentAbsent(Precondition):
    incident_id: str = ""

    def check(self, world: WorldView) -> PreconditionResult:
        if world.incident(self.incident_id) is not None:
            return PreconditionResult.failed(f"{self.incident_id} already exists")
        return PreconditionResult.passed()


@dataclass(frozen=True, slots=True)
class _IncidentOpen(Precondition):
    incident_id: str = ""

    def check(self, world: WorldView) -> PreconditionResult:
        incident = world.incident(self.incident_id)
        if incident is None:
            return PreconditionResult.failed(f"{self.incident_id} does not exist")
        if incident.get("status") != "open":
            return PreconditionResult.failed(
                f"{self.incident_id} is {incident.get('status')}, not open"
            )
        return PreconditionResult.passed()


@dataclass(frozen=True, slots=True)
class _TicketAbsent(Precondition):
    ticket_id: str = ""

    def check(self, world: WorldView) -> PreconditionResult:
        if world.ticket(self.ticket_id) is not None:
            return PreconditionResult.failed(f"{self.ticket_id} already exists")
        return PreconditionResult.passed()


@dataclass(frozen=True, slots=True)
class _TeamHasResponders(Precondition):
    team: str = ""

    def check(self, world: WorldView) -> PreconditionResult:
        if not world.responders_for(self.team):
            return PreconditionResult.failed(f"team {self.team!r} has nobody on call")
        return PreconditionResult.passed()


@dataclass(frozen=True, slots=True)
class _ChannelExists(Precondition):
    channel: str = ""

    def check(self, world: WorldView) -> PreconditionResult:
        if self.channel not in world.channels:
            return PreconditionResult.failed(f"channel {self.channel} does not exist")
        return PreconditionResult.passed()


# -- incidents ---------------------------------------------------------------


@dataclass(frozen=True)
class OpenIncident(Action, Creates):
    incident_id: str
    service: str
    environment: str
    severity: str
    team: str
    title: str
    fingerprint: str
    opened_at: str
    signal_id: str
    flapping: bool = False

    kind = "open_incident"

    @property
    def action_id(self) -> str:
        return f"open_incident:{self.incident_id}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (
            _IncidentAbsent(
                "incident_absent", "no incident with this id", self.incident_id
            ),
        )

    def simulate(self, world: WorldView) -> Effect:
        return Effect(
            creates=(f"incident:{self.incident_id}",),
            note=(
                f"open {self.severity} incident for {self.service} ({self.environment})"
            ),
        )

    def created_fields(self, target: str) -> Mapping[str, Any]:
        return {
            "status": "open",
            "service": self.service,
            "environment": self.environment,
            "severity": self.severity,
            "team": self.team,
            "title": self.title,
            "fingerprint": self.fingerprint,
            "opened_at": self.opened_at,
            "last_signal_at": self.opened_at,
            "signal_count": 1,
            "signals": [self.signal_id],
            "flapping": self.flapping,
        }

    def inverse(self, effect: Effect) -> Action | None:
        return CloseIncident(self.incident_id, reason="opened in error")

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect

    def as_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "action_id": self.action_id,
            "severity": self.severity,
            "team": self.team,
            "service": self.service,
        }


@dataclass(frozen=True)
class CloseIncident(Action):
    incident_id: str
    reason: str = ""

    kind = "close_incident"

    @property
    def action_id(self) -> str:
        return f"close_incident:{self.incident_id}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (
            _IncidentExists("incident_exists", "the incident exists", self.incident_id),
        )

    def simulate(self, world: WorldView) -> Effect:
        incident = world.incident(self.incident_id) or {}
        return Effect(
            changes=(
                Change(
                    f"incident:{self.incident_id}",
                    "status",
                    incident.get("status"),
                    "closed",
                ),
            ),
            note=self.reason,
        )

    def inverse(self, effect: Effect) -> Action | None:
        return RestoreFields(f"reopen:{self.incident_id}", effect.material_changes)

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect


@dataclass(frozen=True)
class AttachSignal(Action):
    """Add a signal to an incident that already covers it. Pages nobody again."""

    incident_id: str
    signal_id: str
    received_at: str

    kind = "attach_signal"

    @property
    def action_id(self) -> str:
        return f"attach_signal:{self.incident_id}:{self.signal_id}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (
            _IncidentOpen("incident_is_open", "the incident is open", self.incident_id),
        )

    def simulate(self, world: WorldView) -> Effect:
        incident = world.incident(self.incident_id) or {}
        count = int(incident.get("signal_count", 0))
        signals = list(incident.get("signals", []))
        return Effect(
            changes=(
                Change(
                    f"incident:{self.incident_id}", "signal_count", count, count + 1
                ),
                Change(
                    f"incident:{self.incident_id}",
                    "last_signal_at",
                    incident.get("last_signal_at"),
                    self.received_at,
                ),
                Change(
                    f"incident:{self.incident_id}",
                    "signals",
                    signals,
                    [*signals, self.signal_id],
                ),
            ),
            note=f"attach {self.signal_id} to {self.incident_id}",
        )

    def inverse(self, effect: Effect) -> Action | None:
        return RestoreFields(f"detach:{self.signal_id}", effect.material_changes)

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect


@dataclass(frozen=True)
class SetSeverity(Action):
    incident_id: str
    severity: str

    kind = "set_severity"

    @property
    def action_id(self) -> str:
        return f"set_severity:{self.incident_id}:{self.severity}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (
            _IncidentOpen("incident_is_open", "the incident is open", self.incident_id),
        )

    def simulate(self, world: WorldView) -> Effect:
        incident = world.incident(self.incident_id) or {}
        return Effect(
            changes=(
                Change(
                    f"incident:{self.incident_id}",
                    "severity",
                    incident.get("severity"),
                    self.severity,
                ),
            )
        )

    def inverse(self, effect: Effect) -> Action | None:
        return RestoreFields(
            f"restore_severity:{self.incident_id}", effect.material_changes
        )

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect


@dataclass(frozen=True)
class RestoreFields(Action):
    """Put fields back to the `before` values of an approved diff."""

    restore_id: str
    changes: tuple[Change, ...]

    kind = "restore_fields"

    @property
    def action_id(self) -> str:
        return f"restore_fields:{self.restore_id}"

    def simulate(self, world: WorldView) -> Effect:
        reverted = []
        for change in self.changes:
            kind, _, ident = change.target.partition(":")
            table = world.incidents if kind == "incident" else world.tickets
            current = (table.get(ident) or {}).get(change.field_name)
            reverted.append(
                Change(change.target, change.field_name, current, change.before)
            )
        return Effect(changes=tuple(reverted), note="restore previous values")

    def inverse(self, effect: Effect) -> Action | None:
        return RestoreFields(f"redo:{self.restore_id}", effect.material_changes)

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect


# -- tickets -----------------------------------------------------------------


@dataclass(frozen=True)
class OpenTicket(Action, Creates):
    ticket_id: str
    queue: str
    title: str
    priority: str
    incident_id: str = ""

    kind = "open_ticket"

    @property
    def action_id(self) -> str:
        return f"open_ticket:{self.ticket_id}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (
            _TicketAbsent("ticket_absent", "no ticket with this id", self.ticket_id),
        )

    def simulate(self, world: WorldView) -> Effect:
        return Effect(
            creates=(f"ticket:{self.ticket_id}",),
            external_systems=frozenset({"ticketing"}),
            note=f"ticket in {self.queue} queue",
        )

    def created_fields(self, target: str) -> Mapping[str, Any]:
        return {
            "status": "open",
            "queue": self.queue,
            "title": self.title,
            "priority": self.priority,
            "incident_id": self.incident_id,
            "assignee": None,
        }

    def inverse(self, effect: Effect) -> Action | None:
        return CloseTicket(self.ticket_id, reason="opened in error")

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect

    def as_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "action_id": self.action_id,
            "queue": self.queue,
            "priority": self.priority,
        }


@dataclass(frozen=True)
class CloseTicket(Action):
    ticket_id: str
    reason: str = ""

    kind = "close_ticket"

    @property
    def action_id(self) -> str:
        return f"close_ticket:{self.ticket_id}"

    def simulate(self, world: WorldView) -> Effect:
        ticket = world.ticket(self.ticket_id) or {}
        return Effect(
            changes=(
                Change(
                    f"ticket:{self.ticket_id}", "status", ticket.get("status"), "closed"
                ),
            ),
            external_systems=frozenset({"ticketing"}),
            note=self.reason,
        )

    def inverse(self, effect: Effect) -> Action | None:
        return RestoreFields(f"reopen:{self.ticket_id}", effect.material_changes)

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect


# -- communication -----------------------------------------------------------


@dataclass(frozen=True)
class PostMessage(Action):
    channel: str
    text: str
    message_id: str

    kind = "post_message"

    @property
    def action_id(self) -> str:
        return f"post_message:{self.message_id}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (_ChannelExists("channel_exists", "the channel exists", self.channel),)

    def simulate(self, world: WorldView) -> Effect:
        return Effect(
            notifications=(Notification(self.channel, (), Urgency.INFORM, self.text),),
            external_systems=frozenset({"chat"}),
        )

    def inverse(self, effect: Effect) -> Action | None:
        return DeleteMessage(self.channel, self.message_id)

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect

    def as_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "action_id": self.action_id,
            "channel": self.channel,
            "text": self.text,
        }


@dataclass(frozen=True)
class DeleteMessage(Action):
    channel: str
    message_id: str

    kind = "delete_message"

    @property
    def action_id(self) -> str:
        return f"delete_message:{self.message_id}"

    def simulate(self, world: WorldView) -> Effect:
        return Effect(
            external_systems=frozenset({"chat"}), note=f"delete {self.message_id}"
        )

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect


@dataclass(frozen=True)
class PageTeam(Action):
    team: str
    incident_id: str
    subject: str

    kind = "page_team"

    @property
    def action_id(self) -> str:
        return f"page_team:{self.incident_id}:{self.team}"

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return (
            _TeamHasResponders("team_has_responders", "someone is on call", self.team),
        )

    def simulate(self, world: WorldView) -> Effect:
        responders = world.responders_for(self.team)
        return Effect(
            notifications=(
                Notification(
                    f"oncall:{self.team}", responders, Urgency.PAGE, self.subject
                ),
            ),
            external_systems=frozenset({"oncall"}),
            note=f"page {self.team} ({len(responders)} responder(s))",
        )

    def inverse(self, effect: Effect) -> Action | None:
        return WithdrawPage(self.team, self.incident_id)

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect

    def as_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "action_id": self.action_id, "team": self.team}


@dataclass(frozen=True)
class WithdrawPage(Action):
    team: str
    incident_id: str

    kind = "withdraw_page"

    @property
    def action_id(self) -> str:
        return f"withdraw_page:{self.incident_id}:{self.team}"

    def simulate(self, world: WorldView) -> Effect:
        return Effect(
            notifications=(
                Notification(
                    f"oncall:{self.team}",
                    world.responders_for(self.team),
                    Urgency.NOTIFY,
                    "stand down: page withdrawn",
                ),
            ),
            external_systems=frozenset({"oncall"}),
        )

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        return effect
