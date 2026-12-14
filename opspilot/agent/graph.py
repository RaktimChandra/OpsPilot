"""The run as a typed state machine with every transition written down.

    redact → extract → correlate → severity → policy → plan → simulate
           → approve → execute → record → done

Any stage may stop the run — awaiting approval, refused, budget exhausted,
failed — and every stop still goes through `record`, so there is no path
through the machine that leaves no trace in the ledger.

Why not LangGraph: this graph has a fixed shape, ten nodes and a hard
requirement that the same input produce the same output in CI with no
provider. A framework would add execution semantics to work around rather
than remove work. The machine is a table and a loop; a LangGraph adapter is
a thin wrapper over `Pipeline.run` if a team wants one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

from opspilot.agent import nodes
from opspilot.agent.defaults import default_world
from opspilot.agent.nodes import Deps, RunState, RunStatus
from opspilot.core.action import WorldView
from opspilot.core.budget import BudgetExceeded, BudgetMeter
from opspilot.core.catalog import stable_id
from opspilot.core.correlate import Signal
from opspilot.core.record import Ledger

__all__ = ["STAGES", "Pipeline"]

Node = Callable[[RunState, Deps, WorldView], RunState]

#: The machine. Order is the transition function; nothing else decides it.
STAGES: tuple[tuple[str, Node], ...] = (
    ("redact", nodes.redact),
    ("extract", nodes.extract),
    ("correlate", nodes.correlate),
    ("severity", nodes.severity),
    ("policy", nodes.policy),
    ("plan", nodes.plan),
    ("simulate", nodes.simulate),
    ("approve", nodes.approve),
    ("execute", nodes.execute),
)


class Pipeline:
    def __init__(self, deps: Deps) -> None:
        self.deps = deps

    # -- running -----------------------------------------------------------

    def _world(self, now: datetime) -> WorldView:
        stored = self.deps.store.load_world()
        world = stored if stored is not None else default_world(now)
        return replace(world, now=now)

    def run(
        self, signal: Signal, approvals: Mapping[str, Sequence[str]] | None = None
    ) -> RunState:
        meter = (
            BudgetMeter(self.deps.budget, clock=self.deps.clock)
            if self.deps.clock
            else BudgetMeter(self.deps.budget)
        )
        meter.start()
        state = RunState(
            run_id=stable_id("RUN", signal.signal_id),
            signal=signal,
            approvals=dict(approvals or {}),
            meter=meter,
        )
        world = self._world(signal.received_at)
        if self.deps.store.load_world() is None:
            self.deps.store.save_world(world)

        for name, node in STAGES:
            state.stage = name
            try:
                state = node(state, self.deps, world)
            except BudgetExceeded as error:
                state.status = RunStatus.HALTED
                state.reason = str(error)
            state.trail.append(name)
            if state.status != RunStatus.RUNNING:
                break

        if state.status == RunStatus.RUNNING:
            state.status = RunStatus.COMPLETED
        state.stage = "record"
        self._record(state)
        state.stage = "done"
        self.deps.store.save_run(state.run_id, state.as_record())
        return state

    def approve(self, run_id: str, approvers: Sequence[str]) -> RunState:
        """Approve a waiting run's plan and run it again.

        The run is re-derived from its stored (already redacted) signal, so
        the plan is re-simulated against the world as it stands now. If the
        world has moved, the plan id changes and the approval simply does not
        match it — the run comes back pending on the new plan rather than
        executing the old one.
        """
        stored = self.deps.store.get_run(run_id)
        if stored is None:
            raise KeyError(run_id)
        if stored["status"] != RunStatus.AWAITING_APPROVAL:
            raise ValueError(f"{run_id} is {stored['status']}, not awaiting approval")
        signal_record = stored["signal"]
        signal = Signal(
            signal_id=signal_record["signal_id"],
            received_at=datetime.fromisoformat(signal_record["received_at"]),
            text=signal_record["redacted_text"],
            source=signal_record["source"],
            labels=dict(signal_record["labels"]),
        )
        plan_id = stored["approval"]["plan_id"]
        return self.run(signal, {plan_id: list(approvers)})

    def resolve(self, incident_id: str, at: datetime, by: str) -> None:
        """A human resolves an incident. Not an agent action; still recorded."""
        world = self._world(at)
        incident = world.incident(incident_id)
        if incident is None:
            raise KeyError(incident_id)
        incidents = {key: dict(value) for key, value in world.incidents.items()}
        incidents[incident_id].update(
            status="resolved", resolved_at=at.isoformat(), resolved_by=by
        )
        self.deps.store.save_world(replace(world, incidents=incidents))
        self._append(
            {
                "event": "incident_resolved",
                "incident_id": incident_id,
                "by": by,
                "at": at.isoformat(),
            },
            run_id=f"human:{by}",
        )

    # -- the ledger --------------------------------------------------------

    def ledger(self) -> Ledger:
        return Ledger.from_records(self.deps.store.ledger())

    def _append(self, payload: Mapping[str, Any], run_id: str) -> str:
        ledger = self.ledger()
        record = ledger.append(run_id, payload)
        self.deps.store.append_ledger(record)
        return record.hash

    def _record(self, state: RunState) -> None:
        def get(obj: Any, attr: str) -> Any:
            return getattr(obj, attr, None) if obj is not None else None

        extraction = get(state.extraction, "extraction")
        payload: dict[str, Any] = {
            "event": "run",
            "status": state.status,
            "reason": state.reason,
            "signal_id": state.signal.signal_id,
            "trail": state.trail,
            "redaction": state.redaction,
            "observations": extraction.counts() if extraction is not None else {},
            "grounding_rate": round(extraction.grounding_rate, 4)
            if extraction is not None
            else None,
            "tainted": state.taint.tainted if state.taint else False,
            "model_call": get(get(state.extraction, "response"), "call_id"),
            "correlation": state.correlation.verdict.value
            if state.correlation
            else None,
            "incident_id": get(state.correlation, "incident_id"),
            "severity": state.severity.severity.value if state.severity else None,
            "rule": state.decision.rule.name if state.decision else None,
            "plan": [
                {
                    "action": step.action.describe(),
                    "tier": step.tier.value,
                    "digest": step.digest,
                }
                for step in (state.simulation.steps if state.simulation else ())
            ],
            "approval": state.approval.as_record() if state.approval else None,
            "executed": [
                entry["action_id"]
                for entry in state.executed
                if entry["status"] == "applied"
            ],
            "budget": state.meter.as_record(),
        }
        state.record_hash = self._append(payload, state.run_id)
