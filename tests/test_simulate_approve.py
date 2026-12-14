"""Simulation looks ahead step by step; the gate mints grants for exact outcomes."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from opspilot.agent.defaults import default_world
from opspilot.core.action import ApprovalTier, Change, StaleApproval
from opspilot.core.approve import AUTO_APPROVER, ApprovalGate, ApprovalStatus
from opspilot.core.catalog import (
    AttachSignal,
    CloseIncident,
    OpenIncident,
    OpenTicket,
    PageTeam,
    PostMessage,
    RestoreFields,
    SetSeverity,
    WithdrawPage,
)
from opspilot.core.simulate import apply_effect, simulate_plan

NOW = datetime(2026, 12, 14, 3, 0, tzinfo=timezone.utc)


def open_incident(incident_id: str = "INC-1") -> OpenIncident:
    return OpenIncident(
        incident_id=incident_id,
        service="checkout-api",
        environment="production",
        severity="SEV2",
        team="payments",
        title="t",
        fingerprint="checkout-api|production|unavailable",
        opened_at=NOW.isoformat(),
        signal_id="S1",
    )


def test_later_steps_see_earlier_steps() -> None:
    world = default_world(NOW)
    plan = simulate_plan(
        [
            open_incident(),
            AttachSignal("INC-1", "S2", NOW.isoformat()),
            SetSeverity("INC-1", "SEV1"),
        ],
        world,
    )
    assert not plan.blocked
    assert plan.world_after.incidents["INC-1"]["signal_count"] == 2
    assert plan.world_after.incidents["INC-1"]["severity"] == "SEV1"
    assert world.incidents == {}  # the input world is never touched


def test_precondition_failure_blocks_and_is_named() -> None:
    plan = simulate_plan(
        [AttachSignal("INC-404", "S1", NOW.isoformat())], default_world(NOW)
    )
    assert plan.blocked
    assert "incident_is_open" in plan.steps[0].blocked[0]
    outcome = ApprovalGate().review(plan, {}, NOW)
    assert (
        outcome.status is ApprovalStatus.REFUSED and "preconditions" in outcome.reason
    )


def test_tiers_follow_consequences() -> None:
    world = default_world(NOW)
    plan = simulate_plan(
        [
            open_incident(),
            OpenTicket("T-1", "payments", "t", "P2", "INC-1"),
            PostMessage("#incidents", "hello", "M-1"),
            PageTeam("payments", "INC-1", "subject"),
        ],
        world,
    )
    tiers = [step.tier for step in plan.steps]
    assert tiers == [
        ApprovalTier.AUTO,
        ApprovalTier.NOTIFY,
        ApprovalTier.NOTIFY,
        ApprovalTier.REVIEW,
    ]
    assert plan.tier is ApprovalTier.REVIEW


def test_two_teams_paged_needs_two_people_even_if_each_step_does_not() -> None:
    plan = simulate_plan(
        [
            open_incident(),
            PageTeam("payments", "INC-1", "s"),
            PageTeam("incident-command", "INC-1", "s"),
        ],
        default_world(NOW),
    )
    assert all(step.tier is not ApprovalTier.TWO_PERSON for step in plan.steps)
    assert plan.tier is ApprovalTier.TWO_PERSON
    assert plan.total_radius.people_paged == 3


def test_paging_an_empty_rota_is_blocked() -> None:
    plan = simulate_plan(
        [open_incident(), PageTeam("nobody", "INC-1", "s")], default_world(NOW)
    )
    assert plan.blocked


def test_gate_auto_approves_quiet_plans_and_says_so() -> None:
    plan = simulate_plan([open_incident()], default_world(NOW))
    outcome = ApprovalGate().review(plan, {}, NOW)
    assert outcome.status is ApprovalStatus.APPROVED
    assert outcome.approvers == (AUTO_APPROVER,)


def test_gate_waits_for_distinct_humans_on_this_plan_id() -> None:
    plan = simulate_plan(
        [
            open_incident(),
            PageTeam("payments", "INC-1", "s"),
            PageTeam("incident-command", "INC-1", "s"),
        ],
        default_world(NOW),
    )
    gate = ApprovalGate()
    assert gate.review(plan, {}, NOW).status is ApprovalStatus.PENDING
    assert (
        gate.review(plan, {plan.plan_id: ["ana", "ana"]}, NOW).status
        is ApprovalStatus.PENDING
    )
    assert (
        gate.review(plan, {"some-other-plan": ["ana", "bo"]}, NOW).status
        is ApprovalStatus.PENDING
    )
    approved = gate.review(plan, {plan.plan_id: ["ana", "bo"]}, NOW)
    assert approved.status is ApprovalStatus.APPROVED
    assert set(approved.grants) == {step.action.action_id for step in plan.steps}


def test_stale_approval_is_refused_at_execution() -> None:
    world = apply_effect(
        default_world(NOW),
        open_incident(),
        open_incident().simulate(default_world(NOW)),
    )
    action = SetSeverity("INC-1", "SEV1")
    plan = simulate_plan([action], world)
    grant = ApprovalGate().review(plan, {}, NOW).grants[action.action_id]
    moved = replace(
        world, incidents={"INC-1": {**world.incidents["INC-1"], "severity": "SEV3"}}
    )
    with pytest.raises(StaleApproval):
        action.apply(moved, grant)
    assert action.apply(world, grant).material_changes


def test_every_planned_action_has_an_inverse() -> None:
    world = default_world(NOW)
    for action in (
        open_incident(),
        OpenTicket("T", "q", "t", "P1"),
        PostMessage("#ops", "x", "M"),
        PageTeam("payments", "INC-1", "s"),
    ):
        assert action.inverse(action.simulate(world)) is not None


def test_restore_fields_reverts_an_approved_diff() -> None:
    world = apply_effect(
        default_world(NOW),
        open_incident(),
        open_incident().simulate(default_world(NOW)),
    )
    raise_sev = SetSeverity("INC-1", "SEV1")
    effect = raise_sev.simulate(world)
    after = apply_effect(world, raise_sev, effect)
    undo = raise_sev.inverse(effect)
    assert isinstance(undo, RestoreFields)
    restored = apply_effect(after, undo, undo.simulate(after))
    assert restored.incidents["INC-1"]["severity"] == "SEV2"


def test_close_and_withdraw_are_simulated() -> None:
    world = apply_effect(
        default_world(NOW),
        open_incident(),
        open_incident().simulate(default_world(NOW)),
    )
    close = CloseIncident("INC-1")
    assert close.simulate(world).changes[0] == Change(
        "incident:INC-1", "status", "open", "closed"
    )
    withdraw = WithdrawPage("payments", "INC-1").simulate(world)
    assert withdraw.notifications[0].recipients == ("priya", "sam")
