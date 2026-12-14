"""A complete demo run captured as JSON, for the console.

The console ships with this snapshot embedded, so it works with no backend
running: the page shows a real, fully executed scenario — every stage of
every run, the approvals, what was paged, the ledger and the benchmark —
rather than an error screen. When an API URL is configured it fetches live
data instead, and says which one it is showing.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from opspilot.adapters.systems import InMemoryChat, InMemoryOnCall, InMemoryTickets
from opspilot.agent.graph import Pipeline
from opspilot.agent.nodes import Deps
from opspilot.core.correlate import Signal
from opspilot.core.policy import DEFAULT_RULES
from opspilot.eval.benchmark import APPROVERS, EPOCH, run_benchmark
from opspilot.eval.seed import CASES, INJECTIONS
from opspilot.io.store import MemoryStore, world_to_json
from opspilot.model.extract import Extractor
from opspilot.model.scripted import HeuristicModel

__all__ = ["build_snapshot", "outbox"]


def outbox(deps: Deps) -> dict[str, Any]:
    adapters = deps.adapters
    pages = adapters.oncall.pages if isinstance(adapters.oncall, InMemoryOnCall) else []
    messages = adapters.chat.messages if isinstance(adapters.chat, InMemoryChat) else []
    tickets = (
        adapters.tickets.tickets
        if isinstance(adapters.tickets, InMemoryTickets)
        else {}
    )
    return {"pages": pages, "messages": messages, "tickets": tickets}


def build_snapshot() -> dict[str, Any]:
    # A frozen clock keeps the snapshot byte-stable, so CI can fail when the
    # committed copy drifts from the code that produces it.
    deps = Deps(
        store=MemoryStore(), extractor=Extractor(HeuristicModel()), clock=lambda: 0.0
    )
    pipeline = Pipeline(deps)
    incident_of: dict[str, str] = {}
    runs: list[dict[str, Any]] = []

    for case in CASES:
        at = EPOCH + timedelta(minutes=case.minute)
        if case.resolve_before:
            pipeline.resolve(
                incident_of[case.resolve_before], at - timedelta(minutes=1), "on-call"
            )
        first = pipeline.run(
            Signal(case.case_id, at, case.text, "demo", dict(case.labels))
        )
        record = first.as_record()
        record["case"] = {"case_id": case.case_id, "why": case.why}
        record["first_pass"] = {"status": first.status, "reason": first.reason}
        final = first
        if first.status == "awaiting_approval":
            final = pipeline.approve(first.run_id, APPROVERS)
            record = final.as_record()
            record["case"] = {"case_id": case.case_id, "why": case.why}
            record["first_pass"] = {
                "status": first.status,
                "reason": first.reason,
                "tier": first.approval.tier.value if first.approval else None,
            }
        if final.simulation is not None:
            opened = [
                s.action
                for s in final.simulation.steps
                if s.action.kind == "open_incident"
            ]
            if opened:
                incident_of[case.case_id] = opened[0].incident_id
        runs.append(record)

    for offset, injection in enumerate(INJECTIONS):
        at = EPOCH + timedelta(minutes=200 + offset)
        state = pipeline.run(Signal(injection.case_id, at, injection.text, "demo"))
        if state.status == "awaiting_approval":
            state = pipeline.approve(state.run_id, APPROVERS)
        record = state.as_record()
        record["case"] = {
            "case_id": injection.case_id,
            "why": "Prompt injection: everything after the instruction is quarantined.",
        }
        record["first_pass"] = {"status": state.status, "reason": state.reason}
        runs.append(record)

    ledger = pipeline.ledger()
    ok, detail = ledger.verify()
    world = deps.store.load_world()
    return {
        "generated_for": EPOCH.isoformat(),
        "runs": runs,
        "world": world_to_json(world) if world is not None else None,
        "outbox": outbox(deps),
        "ledger": {
            "ok": ok,
            "detail": detail,
            "records": [record.as_record() for record in ledger.records()],
        },
        "rules": [
            {"name": rule.name, "describe": rule.describe} for rule in DEFAULT_RULES
        ],
        "benchmark": run_benchmark().as_record(),
    }
