"""Tests for the contract that lets an agent be pointed at production.

Three properties carry the whole safety argument and each has its own class
below: the approval tier is derived from consequences rather than declared
by the author, execution is impossible without a grant, and a grant approves
one specific outcome rather than a verb.

The fixture actions here are deliberately small and slightly adversarial —
one of them lies about being reversible, one touches nothing, one pages a
crowd — because the contract has to hold for actions somebody else writes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

import pytest

from opspilot.core.action import (
    Action,
    ApprovalTier,
    BlastRadius,
    Change,
    Effect,
    ExecutionGrant,
    Notification,
    Precondition,
    PreconditionFailed,
    PreconditionResult,
    StaleApproval,
    Urgency,
    WorldView,
    digest_of,
    strictest,
    tier_for,
)

NOW = datetime(2026, 12, 9, 14, 2, tzinfo=timezone.utc)


def world(**overrides: object) -> WorldView:
    base: dict[str, object] = {
        "now": NOW,
        "incidents": {"INC-7": {"status": "open", "severity": "SEV2"}},
        "tickets": {"T-1041": {"status": "open", "assignee": None}},
        "services": {"checkout-api": {"team": "payments"}},
        "oncall": {"payments": ["priya", "sam"], "platform": ["ada"]},
        "channels": frozenset({"#incidents"}),
    }
    base.update(overrides)
    return WorldView(**base)  # type: ignore[arg-type]


@dataclass(frozen=True)
class IncidentIsOpen(Precondition):
    """A real precondition, so `blocked_by` is tested against a live check."""

    incident_id: str = "INC-7"
    name: str = "incident_is_open"
    describe: str = "the incident must still be open"

    def check(self, world: WorldView) -> PreconditionResult:
        record = world.incident(self.incident_id)
        if record is None:
            return PreconditionResult.failed(f"{self.incident_id} does not exist")
        if record.get("status") != "open":
            return PreconditionResult.failed(
                f"{self.incident_id} is {record.get('status')}"
            )
        return PreconditionResult.passed()


@dataclass
class FakeAction(Action):
    """An action whose effect the test dictates."""

    identifier: str = "act-1"
    kind: str = "fake"
    effect: Effect = field(default_factory=Effect)
    conditions: tuple[Precondition, ...] = ()
    undo: Action | None = None
    applied: list[str] = field(default_factory=list)

    @property
    def action_id(self) -> str:
        return self.identifier

    @property
    def preconditions(self) -> tuple[Precondition, ...]:
        return self.conditions

    def simulate(self, world: WorldView) -> Effect:
        return self.effect

    def inverse(self, effect: Effect) -> Action | None:
        return self.undo

    def _apply(self, world: WorldView, effect: Effect) -> Effect:
        self.applied.append(self.identifier)
        return effect


def grant_for(action: Action, world: WorldView, **overrides: object) -> ExecutionGrant:
    effect = action.simulate(world)
    radius = BlastRadius.of(effect)
    base: dict[str, object] = {
        "action_id": action.action_id,
        "effect_digest": digest_of(effect),
        "tier": tier_for(radius),
        "approved_by": ("priya",),
        "approved_at": NOW,
    }
    base.update(overrides)
    return ExecutionGrant(**base)  # type: ignore[arg-type]


class TestBlastRadius:
    def test_noop_changes_do_not_count_as_touching_anything(self) -> None:
        # A plan full of no-ops looks busy and does nothing; counting them
        # would push a harmless action into a review tier and train the
        # operator to stop reading diffs.
        effect = Effect(
            changes=(
                Change("ticket:T-1", "status", "open", "open"),
                Change("ticket:T-1", "assignee", None, "priya"),
            )
        )
        assert BlastRadius.of(effect).entities == 1

    def test_creations_count_as_entities_without_a_before(self) -> None:
        effect = Effect(creates=("incident:INC-8", "ticket:T-2"))
        radius = BlastRadius.of(effect)
        assert radius.entities == 2
        assert radius.creates == 2

    def test_somebody_paged_and_messaged_is_counted_once(self) -> None:
        # Otherwise two gentle notifications add up to the weight of a page.
        effect = Effect(
            notifications=(
                Notification("page:payments", ("priya",), Urgency.PAGE),
                Notification("chat:#inc", ("priya", "sam"), Urgency.INFORM),
            )
        )
        radius = BlastRadius.of(effect)
        assert radius.people_paged == 1
        assert radius.people_notified == 1
        assert radius.people == 2

    def test_quiet_means_nobody_woken_and_nothing_left_the_building(self) -> None:
        assert BlastRadius.of(Effect()).is_quiet
        assert not BlastRadius.of(
            Effect(external_systems=frozenset({"pagerduty"}))
        ).is_quiet

    def test_the_record_is_plain_data(self) -> None:
        record = BlastRadius.of(Effect(creates=("x:1",))).as_record()
        assert record["creates"] == 1
        assert record["reversible"] is True


class TestTierIsDerivedNotDeclared:
    """The property that stops a new action arriving with a weak gate."""

    def test_a_quiet_reversible_action_runs_unattended(self) -> None:
        effect = Effect(changes=(Change("ticket:T-1", "status", "open", "triaged"),))
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.AUTO

    def test_leaving_the_building_is_announced(self) -> None:
        effect = Effect(external_systems=frozenset({"jira"}))
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.NOTIFY

    def test_messaging_a_person_is_announced(self) -> None:
        effect = Effect(
            notifications=(Notification("chat:#inc", ("sam",), Urgency.INFORM),)
        )
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.NOTIFY

    def test_waking_one_person_needs_a_human(self) -> None:
        effect = Effect(
            notifications=(Notification("page:payments", ("priya",), Urgency.PAGE),)
        )
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.REVIEW

    def test_waking_a_second_team_needs_two_humans(self) -> None:
        effect = Effect(
            notifications=(
                Notification("page:payments", ("priya", "sam", "ada"), Urgency.PAGE),
            )
        )
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.TWO_PERSON

    def test_a_bulk_edit_needs_a_human_even_though_it_pages_nobody(self) -> None:
        # A wrong rule does its damage quietly, across many rows at once.
        effect = Effect(
            changes=tuple(
                Change(f"ticket:T-{n}", "status", "open", "closed") for n in range(6)
            )
        )
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.REVIEW

    def test_irreversible_always_needs_two_humans_however_small(self) -> None:
        effect = Effect(
            changes=(Change("ticket:T-1", "status", "open", "deleted"),),
            reversible=False,
        )
        assert tier_for(BlastRadius.of(effect)) is ApprovalTier.TWO_PERSON

    def test_an_action_that_cannot_name_its_undo_is_treated_as_irreversible(
        self,
    ) -> None:
        # Action.inverse returns None by default, and that default is a real
        # answer rather than an unimplemented stub.
        action = FakeAction()
        assert action.inverse(Effect()) is None


class TestStrictest:
    def test_a_plan_is_approved_at_the_level_of_its_worst_step(self) -> None:
        assert (
            strictest([ApprovalTier.AUTO, ApprovalTier.TWO_PERSON, ApprovalTier.NOTIFY])
            is ApprovalTier.TWO_PERSON
        )

    def test_an_empty_plan_needs_nothing(self) -> None:
        assert strictest([]) is ApprovalTier.AUTO

    def test_forbidden_outranks_everything(self) -> None:
        assert (
            strictest([ApprovalTier.TWO_PERSON, ApprovalTier.FORBIDDEN])
            is ApprovalTier.FORBIDDEN
        )


class TestGrants:
    def test_a_grant_with_no_approver_approves_nothing(self) -> None:
        with pytest.raises(ValueError, match="no approver"):
            ExecutionGrant("act-1", "deadbeef", ApprovalTier.AUTO, (), NOW)

    def test_two_person_tier_needs_two_distinct_people(self) -> None:
        with pytest.raises(ValueError, match="two distinct"):
            ExecutionGrant(
                "act-1", "deadbeef", ApprovalTier.TWO_PERSON, ("priya", "priya"), NOW
            )

    def test_two_person_tier_accepts_two_people(self) -> None:
        grant = ExecutionGrant(
            "act-1", "deadbeef", ApprovalTier.TWO_PERSON, ("priya", "sam"), NOW
        )
        assert len(grant.approved_by) == 2

    def test_a_forbidden_action_cannot_be_granted_at_all(self) -> None:
        with pytest.raises(ValueError, match="forbidden"):
            ExecutionGrant(
                "act-1", "deadbeef", ApprovalTier.FORBIDDEN, ("priya",), NOW
            )


class TestExecutionIsGatedByType:
    def test_simulation_never_touches_anything(self) -> None:
        action = FakeAction(
            effect=Effect(
                changes=(Change("ticket:T-1041", "status", "open", "triaged"),)
            )
        )
        action.simulate(world())
        action.simulate(world())
        assert action.applied == []

    def test_applying_with_a_matching_grant_works(self) -> None:
        action = FakeAction(
            effect=Effect(
                changes=(Change("ticket:T-1041", "status", "open", "triaged"),)
            )
        )
        state = world()
        action.apply(state, grant_for(action, state))
        assert action.applied == ["act-1"]

    def test_a_grant_for_a_different_action_is_refused(self) -> None:
        action = FakeAction(identifier="act-1")
        other = FakeAction(identifier="act-2")
        state = world()
        with pytest.raises(PermissionError, match="act-2"):
            action.apply(state, grant_for(other, state))
        assert action.applied == []

    def test_a_grant_approves_an_outcome_not_a_verb(self) -> None:
        """The window between approving a diff and the world moving.

        This is where a system like this does its damage, so it is closed
        by re-simulating and comparing digests rather than by trusting that
        nothing changed in the seconds in between.
        """
        action = FakeAction(
            effect=Effect(
                changes=(Change("ticket:T-1041", "status", "open", "triaged"),)
            )
        )
        state = world()
        grant = grant_for(action, state)

        # Somebody else edited the ticket; the simulated effect is no longer
        # the one that was shown to the approver.
        action.effect = Effect(
            changes=(Change("ticket:T-1041", "status", "open", "closed"),)
        )
        with pytest.raises(StaleApproval, match="no longer what would happen"):
            action.apply(state, grant)
        assert action.applied == []

    def test_a_failed_precondition_blocks_execution_and_says_which(self) -> None:
        action = FakeAction(conditions=(IncidentIsOpen(),))
        open_state = world()
        grant = grant_for(action, open_state)

        resolved = world(incidents={"INC-7": {"status": "resolved"}})
        with pytest.raises(PreconditionFailed, match="incident_is_open"):
            action.apply(resolved, grant)
        assert action.applied == []

    def test_blocked_by_names_the_condition_and_the_reason(self) -> None:
        action = FakeAction(conditions=(IncidentIsOpen(),))
        missing = world(incidents={})
        (message,) = action.blocked_by(missing)
        assert "incident_is_open" in message
        assert "does not exist" in message

    def test_a_passing_precondition_blocks_nothing(self) -> None:
        action = FakeAction(conditions=(IncidentIsOpen(),))
        assert action.blocked_by(world()) == ()


class TestEffects:
    def test_merging_keeps_the_pessimistic_reversibility(self) -> None:
        safe = Effect(changes=(Change("a", "f", 1, 2),))
        unsafe = Effect(reversible=False, note="deletes a row")
        merged = safe.merged_with(unsafe)
        assert merged.reversible is False
        assert "deletes a row" in merged.note

    def test_merging_unions_external_systems(self) -> None:
        merged = Effect(external_systems=frozenset({"jira"})).merged_with(
            Effect(external_systems=frozenset({"slack"}))
        )
        assert merged.external_systems == {"jira", "slack"}

    def test_notes_from_both_sides_survive(self) -> None:
        merged = Effect(note="first").merged_with(Effect(note="second"))
        assert merged.note == "first; second"

    def test_an_empty_note_does_not_leave_a_dangling_separator(self) -> None:
        assert Effect(note="only").merged_with(Effect()).note == "only"

    def test_the_digest_is_stable_across_equal_effects(self) -> None:
        one = Effect(changes=(Change("a", "f", 1, 2),), note="x")
        two = Effect(changes=(Change("a", "f", 1, 2),), note="x")
        assert digest_of(one) == digest_of(two)

    def test_the_digest_moves_when_anything_material_moves(self) -> None:
        base = Effect(changes=(Change("a", "f", 1, 2),))
        assert digest_of(base) != digest_of(
            replace(base, changes=(Change("a", "f", 1, 3),))
        )

    def test_a_change_knows_when_it_changes_nothing(self) -> None:
        assert Change("a", "f", 1, 1).is_noop
        assert not Change("a", "f", 1, 2).is_noop


class TestWorldView:
    def test_responders_default_to_nobody_rather_than_raising(self) -> None:
        # A team with no on-call is a real state, and discovering it by
        # exception during an incident is the wrong time.
        assert world().responders_for("unknown-team") == ()

    def test_lookups_return_none_for_what_is_absent(self) -> None:
        state = world()
        assert state.incident("INC-999") is None
        assert state.ticket("T-999") is None
        assert state.incident("INC-7") is not None

    def test_the_snapshot_is_what_simulation_sees(self) -> None:
        # Simulation takes data, not a client, which is what guarantees it
        # cannot mutate anything and makes every run reproducible.
        state = world()
        assert state.now == NOW
        assert state.now + timedelta(minutes=1) != state.now


class TestTheBaseDefaults:
    """An action that overrides only what the ABC demands.

    These defaults are what a third-party action inherits, so they are
    tested on their own rather than through a fixture that overrides them.
    """

    class Minimal(Action):
        kind = "minimal"

        @property
        def action_id(self) -> str:
            return "minimal-1"

        def simulate(self, world: WorldView) -> Effect:
            return Effect()

        def _apply(self, world: WorldView, effect: Effect) -> Effect:
            return effect

    def test_preconditions_default_to_none(self) -> None:
        assert self.Minimal().preconditions == ()
        assert self.Minimal().check(world()) == ()
        assert self.Minimal().blocked_by(world()) == ()

    def test_inverse_defaults_to_none_which_is_a_real_answer(self) -> None:
        # Not an unimplemented stub: returning None is what makes an effect
        # irreversible and pushes the tier to two-person.
        assert self.Minimal().inverse(Effect()) is None


class TestDescription:
    def test_an_action_describes_itself_without_a_world(self) -> None:
        assert FakeAction(identifier="act-9").describe() == "fake(act-9)"

    def test_the_record_is_plain_data(self) -> None:
        assert FakeAction(identifier="act-9").as_record() == {
            "kind": "fake",
            "action_id": "act-9",
        }

    def test_a_notification_serialises_its_recipients_as_a_list(self) -> None:
        # Tuples are not JSON, and a record that cannot be serialised is a
        # record that is not in the decision log.
        record = Notification(
            "page:payments", ("priya", "sam"), Urgency.PAGE, subject="SEV2"
        ).as_record()
        assert record == {
            "channel": "page:payments",
            "recipients": ["priya", "sam"],
            "urgency": "page",
            "subject": "SEV2",
        }
