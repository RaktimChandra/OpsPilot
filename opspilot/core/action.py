"""Actions that can be proved before they are taken.

An agent that can call tools is an agent nobody will point at production, and
the usual remedy — show the operator a sentence and a confirm button — moves
the problem rather than solving it. A human approving `escalate_incident` has
approved a verb, not an outcome; they do not know how many people it pages
until it has paged them.

So an action here is not a function call. It is a declared type carrying four
things, and the fourth is the one that matters:

    precondition   what must hold for this to be legal at all
    effect         what changes, computed WITHOUT executing
    inverse        the action that undoes it, prepared before it runs
    blast radius   how many entities, people and systems it reaches

The approval screen shows the computed diff and the prepared undo. The
approval *tier* is a function of the blast radius, so touching one ticket and
paging forty people cannot be waved through by the same click.

Execution is gated structurally rather than by convention. `simulate` is
pure and always available; `apply` requires an `ExecutionGrant`, and the only
place a grant can be minted is the approval gate. A planner that tries to
execute something has nothing to pass.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

__all__ = [
    "Action",
    "ApprovalTier",
    "BlastRadius",
    "Change",
    "Effect",
    "ExecutionGrant",
    "Notification",
    "Precondition",
    "PreconditionResult",
    "Urgency",
    "WorldView",
    "tier_for",
]


class Urgency(StrEnum):
    """How loudly a notification arrives.

    Ordered, and the order is load-bearing: the blast-radius tier counts
    anyone reached at PAGE separately from anyone reached at INFORM, because
    the cost of a wrong page at 3am is not the cost of a wrong chat message.
    """

    INFORM = "inform"
    """A message in a channel. Nobody's phone makes a noise."""

    NOTIFY = "notify"
    """A direct message or an email. Seen within the hour."""

    PAGE = "page"
    """Wakes a human up. The expensive one."""


class ApprovalTier(StrEnum):
    """Who has to say yes before an action runs."""

    AUTO = "auto"
    """Reversible, touches little, pages nobody. Runs unattended."""

    NOTIFY = "notify"
    """Runs unattended, and the fact that it ran is announced. For actions
       that are safe but surprising if discovered later."""

    REVIEW = "review"
    """One human approves, having seen the simulated diff."""

    TWO_PERSON = "two_person"
    """Two humans, separately. Reserved for irreversible actions and for
       anything that pages beyond a single team."""

    FORBIDDEN = "forbidden"
    """Policy refuses it outright. Not an approval level — a wall. A tier
       exists for this rather than raising, so a plan containing a forbidden
       action can still be simulated and shown to somebody."""


_TIER_ORDER = {
    ApprovalTier.AUTO: 0,
    ApprovalTier.NOTIFY: 1,
    ApprovalTier.REVIEW: 2,
    ApprovalTier.TWO_PERSON: 3,
    ApprovalTier.FORBIDDEN: 4,
}


def strictest(tiers: Sequence[ApprovalTier]) -> ApprovalTier:
    """The tier a plan needs, given the tiers of its actions.

    A plan is approved at the level of its worst step. Averaging, or taking
    the tier of the "main" action, is how an irreversible step rides along
    inside a batch of harmless ones.
    """
    if not tiers:
        return ApprovalTier.AUTO
    return max(tiers, key=lambda tier: _TIER_ORDER[tier])


@dataclass(frozen=True, slots=True)
class WorldView:
    """A read-only snapshot of everything an action is allowed to look at.

    A snapshot rather than a live handle, for one reason that decides the
    whole design: simulation must not be able to mutate anything, and the
    cheapest way to guarantee that is to hand it data instead of a client.
    It also makes every simulation reproducible — the same world and the same
    action give the same effect, which is what lets the plan be diffed in CI.
    """

    now: datetime
    incidents: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    tickets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    services: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    oncall: Mapping[str, Sequence[str]] = field(default_factory=dict)
    channels: frozenset[str] = frozenset()

    def responders_for(self, team: str) -> tuple[str, ...]:
        return tuple(self.oncall.get(team, ()))

    def incident(self, incident_id: str) -> Mapping[str, Any] | None:
        return self.incidents.get(incident_id)

    def ticket(self, ticket_id: str) -> Mapping[str, Any] | None:
        return self.tickets.get(ticket_id)


@dataclass(frozen=True, slots=True)
class Change:
    """One field of one entity, before and after.

    `before` is read from the world at simulation time, which is what makes
    the approval screen a diff rather than a description. It also means a
    stale simulation is detectable: if the world has moved on, `before` no
    longer matches and execution refuses.
    """

    target: str
    """Stable identifier, `kind:id` — `ticket:T-1041`, `incident:INC-7`."""

    field_name: str
    before: Any
    after: Any

    @property
    def is_noop(self) -> bool:
        return self.before == self.after

    def as_record(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "field": self.field_name,
            "before": self.before,
            "after": self.after,
        }


@dataclass(frozen=True, slots=True)
class Notification:
    """Somebody being told something, and how loudly."""

    channel: str
    recipients: tuple[str, ...]
    urgency: Urgency
    subject: str = ""

    def as_record(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "recipients": list(self.recipients),
            "urgency": self.urgency.value,
            "subject": self.subject,
        }


@dataclass(frozen=True, slots=True)
class Effect:
    """What an action would do, computed without doing it."""

    changes: tuple[Change, ...] = ()
    notifications: tuple[Notification, ...] = ()
    creates: tuple[str, ...] = ()
    """Entities that would come into existence. Separate from `changes`
       because a creation has no `before` and counting it as one would make
       every diff view show a column of nulls."""

    external_systems: frozenset[str] = frozenset()
    """Third parties contacted — `pagerduty`, `jira`, `slack`. Part of the
       blast radius on its own: an action that leaves the building is
       different from one that does not, whatever it changes."""

    reversible: bool = True
    note: str = ""

    @property
    def material_changes(self) -> tuple[Change, ...]:
        """Changes that actually change something.

        A plan full of no-ops is a plan that looks busy and does nothing,
        and showing an operator eleven rows of `open → open` trains them to
        stop reading the diff.
        """
        return tuple(change for change in self.changes if not change.is_noop)

    def merged_with(self, other: Effect) -> Effect:
        return Effect(
            changes=self.changes + other.changes,
            notifications=self.notifications + other.notifications,
            creates=self.creates + other.creates,
            external_systems=self.external_systems | other.external_systems,
            reversible=self.reversible and other.reversible,
            note="; ".join(part for part in (self.note, other.note) if part),
        )

    def as_record(self) -> dict[str, Any]:
        return {
            "changes": [change.as_record() for change in self.changes],
            "notifications": [n.as_record() for n in self.notifications],
            "creates": list(self.creates),
            "external_systems": sorted(self.external_systems),
            "reversible": self.reversible,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class BlastRadius:
    """How far an effect reaches, counted rather than estimated."""

    entities: int
    people_paged: int
    people_notified: int
    external_systems: int
    creates: int
    reversible: bool

    @classmethod
    def of(cls, effect: Effect) -> BlastRadius:
        touched = {change.target for change in effect.material_changes}
        touched.update(effect.creates)

        paged: set[str] = set()
        notified: set[str] = set()
        for notification in effect.notifications:
            target = paged if notification.urgency is Urgency.PAGE else notified
            target.update(notification.recipients)
        # Somebody both paged and messaged has been woken up; counting them
        # in both buckets would let two gentle notifications add up to the
        # weight of one page.
        notified -= paged

        return cls(
            entities=len(touched),
            people_paged=len(paged),
            people_notified=len(notified),
            external_systems=len(effect.external_systems),
            creates=len(effect.creates),
            reversible=effect.reversible,
        )

    @property
    def people(self) -> int:
        return self.people_paged + self.people_notified

    @property
    def is_quiet(self) -> bool:
        return self.people_paged == 0 and self.external_systems == 0

    def as_record(self) -> dict[str, Any]:
        return {
            "entities": self.entities,
            "people_paged": self.people_paged,
            "people_notified": self.people_notified,
            "external_systems": self.external_systems,
            "creates": self.creates,
            "reversible": self.reversible,
        }


#: Above this many people paged, one approver is not enough. Set at two
#: because paging a second team is the point at which a mistake stops being
#: contained within the team that can judge it.
TWO_PERSON_PAGE_THRESHOLD = 2

#: Above this many entities changed at once, a human looks. A bulk edit is
#: where a wrong rule does its damage quietly.
REVIEW_ENTITY_THRESHOLD = 5


def tier_for(radius: BlastRadius) -> ApprovalTier:
    """The approval an action needs, from what it would actually do.

    A pure function of the blast radius, deliberately: the tier must not
    depend on which action type it is, or a new action arrives without a
    tier and defaults to whatever the author felt like. Adding an action
    cannot accidentally add an unguarded capability.
    """
    if not radius.reversible:
        return ApprovalTier.TWO_PERSON
    if radius.people_paged > TWO_PERSON_PAGE_THRESHOLD:
        return ApprovalTier.TWO_PERSON
    if radius.people_paged > 0:
        return ApprovalTier.REVIEW
    if radius.entities > REVIEW_ENTITY_THRESHOLD:
        return ApprovalTier.REVIEW
    if radius.external_systems > 0 or radius.people_notified > 0:
        return ApprovalTier.NOTIFY
    return ApprovalTier.AUTO


@dataclass(frozen=True, slots=True)
class PreconditionResult:
    ok: bool
    reason: str = ""

    @classmethod
    def passed(cls) -> PreconditionResult:
        return cls(True)

    @classmethod
    def failed(cls, reason: str) -> PreconditionResult:
        return cls(False, reason)


@dataclass(frozen=True, slots=True)
class Precondition:
    """A named check against the world, kept as data so it can be reported.

    Named because "the action could not run" is useless in a postmortem and
    "incident_is_open failed: INC-7 is already resolved" is not.
    """

    name: str
    describe: str

    def check(self, world: WorldView) -> PreconditionResult:  # pragma: no cover
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ExecutionGrant:
    """Proof that an action was approved, and for exactly what.

    Carries the digest of the effect that was approved. The executor
    re-simulates against the world as it now stands and refuses if the
    digest has moved, which closes the window between a human approving a
    diff and the world changing underneath it. Approval is of an outcome,
    not of a verb.
    """

    action_id: str
    effect_digest: str
    tier: ApprovalTier
    approved_by: tuple[str, ...]
    approved_at: datetime
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.approved_by:
            raise ValueError("a grant with no approver approves nothing")
        if self.tier is ApprovalTier.TWO_PERSON and len(set(self.approved_by)) < 2:
            raise ValueError(
                "two-person tier needs two distinct approvers; "
                f"got {self.approved_by!r}"
            )
        if self.tier is ApprovalTier.FORBIDDEN:
            raise ValueError("a forbidden action cannot be granted")


def digest_of(effect: Effect) -> str:
    """A stable fingerprint of an effect, for the approve/execute handshake."""
    payload = json.dumps(effect.as_record(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class Action(ABC):
    """Something the agent can propose doing.

    Subclasses implement `simulate` and `_apply`. They never implement their
    own approval logic: the tier comes from the blast radius of what they
    simulated, which means a new action cannot arrive with a weaker gate
    than its consequences deserve.
    """

    kind: str = "action"

    @property
    @abstractmethod
    def action_id(self) -> str:
        """Stable within a run, and the idempotency key at execution."""

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return ()

    @abstractmethod
    def simulate(self, world: WorldView) -> Effect:
        """What this would do to that world. Must not mutate anything."""

    def inverse(self, effect: Effect) -> Action | None:
        """The action that undoes `effect`, or None if nothing can.

        Returning None is a real answer, not a gap: it is what makes
        `Effect.reversible` false and pushes the tier to two-person. An
        action that cannot say how to undo itself is treated as one that
        cannot be undone.
        """
        return None

    def check(self, world: WorldView) -> tuple[PreconditionResult, ...]:
        return tuple(condition.check(world) for condition in self.preconditions)

    def blocked_by(self, world: WorldView) -> tuple[str, ...]:
        return tuple(
            f"{condition.name}: {result.reason}"
            for condition, result in zip(
                self.preconditions, self.check(world), strict=True
            )
            if not result.ok
        )

    def describe(self) -> str:
        return f"{self.kind}({self.action_id})"

    def as_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "action_id": self.action_id}

    # -- execution -------------------------------------------------------

    def apply(self, world: WorldView, grant: ExecutionGrant) -> Effect:
        """Do it, having been granted permission for this exact outcome.

        Re-simulates and compares digests before touching anything. The
        window between a human approving a diff and the world moving is
        small and it is exactly where a system like this does its damage.
        """
        if grant.action_id != self.action_id:
            raise PermissionError(
                f"grant is for {grant.action_id!r}, not {self.action_id!r}"
            )
        current = self.simulate(world)
        if digest_of(current) != grant.effect_digest:
            raise StaleApproval(
                f"{self.action_id}: the world moved between approval and "
                "execution; what was approved is no longer what would happen"
            )
        blocked = self.blocked_by(world)
        if blocked:
            raise PreconditionFailed(f"{self.action_id}: {'; '.join(blocked)}")
        return self._apply(world, current)

    @abstractmethod
    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        """Carry out the already-verified effect. Called only by `apply`."""


class StaleApproval(RuntimeError):
    """The world changed between approval and execution."""


class PreconditionFailed(RuntimeError):
    """The action is not legal against the world as it stands."""
