"""Dry-run a whole plan against a snapshot of the world.

A plan is simulated step by step, each step against the world as the
previous steps would leave it. Simulating every step against the original
world is the classic mistake: step two ("attach to INC-7") then looks blocked
because INC-7 does not exist yet, or worse, looks fine against a version of
the world that will never exist.

`apply_effect` is the one function that turns an effect into a new world.
The simulator uses it to look ahead, and the executor uses the same function
to commit. Two implementations of "what an effect does" would eventually
disagree, and the disagreement would be exactly the gap between what was
approved and what happened.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from opspilot.core.action import (
    Action,
    ApprovalTier,
    BlastRadius,
    Effect,
    WorldView,
    digest_of,
    strictest,
    tier_for,
)
from opspilot.core.catalog import Creates

__all__ = ["PlanSimulation", "SimulatedStep", "apply_effect", "simulate_plan"]


def apply_effect(world: WorldView, action: Action, effect: Effect) -> WorldView:
    """The world after `effect`. Pure: returns a new snapshot."""
    incidents = {key: dict(value) for key, value in world.incidents.items()}
    tickets = {key: dict(value) for key, value in world.tickets.items()}

    for target in effect.creates:
        kind, _, ident = target.partition(":")
        fields = (
            dict(action.created_fields(target)) if isinstance(action, Creates) else {}
        )
        (incidents if kind == "incident" else tickets)[ident] = copy.deepcopy(fields)

    for change in effect.material_changes:
        kind, _, ident = change.target.partition(":")
        table = incidents if kind == "incident" else tickets
        table.setdefault(ident, {})[change.field_name] = copy.deepcopy(change.after)

    return replace(world, incidents=incidents, tickets=tickets)


@dataclass(frozen=True, slots=True)
class SimulatedStep:
    index: int
    action: Action
    effect: Effect
    radius: BlastRadius
    tier: ApprovalTier
    blocked: tuple[str, ...]
    inverse: Action | None

    @property
    def digest(self) -> str:
        return digest_of(self.effect)

    def as_record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action.as_record(),
            "describe": self.action.describe(),
            "effect": self.effect.as_record(),
            "radius": self.radius.as_record(),
            "tier": self.tier.value,
            "blocked": list(self.blocked),
            "inverse": self.inverse.describe() if self.inverse else None,
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class PlanSimulation:
    steps: tuple[SimulatedStep, ...]
    world_before: WorldView
    world_after: WorldView

    @property
    def tier(self) -> ApprovalTier:
        """The plan is approved at the level of its worst step — or of its
        whole reach, if that is worse. Two pages that are each harmless can
        together wake two teams, and per-step tiers alone would never see it.
        """
        if not self.steps:
            return ApprovalTier.AUTO
        return strictest(
            [*(step.tier for step in self.steps), tier_for(self.total_radius)]
        )

    @property
    def blocked(self) -> bool:
        return any(step.blocked for step in self.steps)

    @property
    def total_radius(self) -> BlastRadius:
        merged = Effect()
        for step in self.steps:
            merged = merged.merged_with(step.effect)
        return BlastRadius.of(merged)

    @property
    def plan_id(self) -> str:
        """Fingerprint of the whole plan's effects, for plan-level approval."""
        joined = "|".join(step.digest for step in self.steps)
        return digest_of(Effect(note=joined))

    def as_record(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "tier": self.tier.value,
            "blocked": self.blocked,
            "radius": self.total_radius.as_record(),
            "steps": [step.as_record() for step in self.steps],
        }


def simulate_plan(actions: Sequence[Action], world: WorldView) -> PlanSimulation:
    current = world
    steps: list[SimulatedStep] = []
    for index, action in enumerate(actions):
        blocked = action.blocked_by(current)
        effect = action.simulate(current)
        inverse = action.inverse(effect)
        # An action that cannot say how to undo itself is judged as one that
        # cannot be undone, whatever its effect claimed. The effect itself is
        # left untouched: its digest is what the grant binds to, and `apply`
        # re-simulates the raw action to check it.
        judged = effect if inverse is not None else replace(effect, reversible=False)
        radius = BlastRadius.of(judged)
        steps.append(
            SimulatedStep(
                index=index,
                action=action,
                effect=effect,
                radius=radius,
                tier=tier_for(radius),
                blocked=blocked,
                inverse=inverse,
            )
        )
        if not blocked:
            current = apply_effect(current, action, effect)
    return PlanSimulation(steps=tuple(steps), world_before=world, world_after=current)
