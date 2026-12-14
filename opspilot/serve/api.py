"""HTTP API over the pipeline.

Reads are open; writes (new signals, approvals, resolutions) require a bearer
token when `OPSPILOT_TOKEN` is set. If it is not set, the API generates one
at start-up and reports that on `/health` rather than running with writes
open — the failure mode of the alternative is a demo deployed with its
approve endpoint exposed.

Approvals are of a plan id. The client sends who approved; the server
re-simulates against the current world and only executes if the plan it
would run now is the plan that was approved.
"""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from opspilot.agent.graph import Pipeline
from opspilot.agent.nodes import Deps
from opspilot.core.correlate import Signal
from opspilot.core.policy import DEFAULT_RULES
from opspilot.eval.benchmark import run_benchmark
from opspilot.io.store import MemoryStore, Store, world_to_json
from opspilot.model.extract import Extractor
from opspilot.model.port import ModelPort
from opspilot.model.scripted import HeuristicModel
from opspilot.serve.snapshot import outbox

__all__ = ["create_app"]


class SignalIn(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    signal_id: str | None = None
    source: str = "api"
    labels: dict[str, str] = Field(default_factory=dict)
    received_at: datetime | None = None


class ApproveIn(BaseModel):
    approvers: list[str] = Field(min_length=1)


class ResolveIn(BaseModel):
    by: str = Field(min_length=1)


def create_app(
    store: Store | None = None, port: ModelPort | None = None, token: str | None = None
) -> FastAPI:
    deps = Deps(
        store=store if store is not None else MemoryStore(),
        extractor=Extractor(port if port is not None else HeuristicModel()),
    )
    pipeline = Pipeline(deps)
    configured = token or os.environ.get("OPSPILOT_TOKEN")
    write_token = configured or secrets.token_urlsafe(24)
    counter = {"n": 0}

    app = FastAPI(title="OpsPilot", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if authorization != f"Bearer {write_token}":
            raise HTTPException(
                status_code=401, detail="write endpoints need a bearer token"
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "token": "configured"
            if configured
            else "generated at start-up (set OPSPILOT_TOKEN)",
            "runs": len(deps.store.list_runs()),
        }

    @app.post("/signals", dependencies=[Depends(require_token)])
    def post_signal(body: SignalIn) -> dict[str, Any]:
        counter["n"] += 1
        received = body.received_at or datetime.now(timezone.utc)
        if received.tzinfo is None:
            raise HTTPException(
                status_code=422, detail="received_at must include a timezone"
            )
        signal = Signal(
            signal_id=body.signal_id or f"API-{counter['n']:05d}",
            received_at=received,
            text=body.text,
            source=body.source,
            labels=body.labels,
        )
        return pipeline.run(signal).as_record()

    @app.get("/runs")
    def list_runs() -> list[dict[str, Any]]:
        return [
            {
                "run_id": run["run_id"],
                "status": run["status"],
                "signal_id": run["signal"]["signal_id"],
                "severity": (run.get("severity") or {}).get("severity"),
                "rule": (run.get("decision") or {}).get("rule"),
            }
            for run in deps.store.list_runs()
        ]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = deps.store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="no such run")
        return run

    @app.post("/runs/{run_id}/approve", dependencies=[Depends(require_token)])
    def approve(run_id: str, body: ApproveIn) -> dict[str, Any]:
        try:
            return pipeline.approve(run_id, body.approvers).as_record()
        except KeyError:
            raise HTTPException(status_code=404, detail="no such run") from None
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None

    @app.post("/incidents/{incident_id}/resolve", dependencies=[Depends(require_token)])
    def resolve(incident_id: str, body: ResolveIn) -> dict[str, str]:
        try:
            pipeline.resolve(incident_id, datetime.now(timezone.utc), body.by)
        except KeyError:
            raise HTTPException(status_code=404, detail="no such incident") from None
        return {"incident_id": incident_id, "status": "resolved"}

    @app.get("/world")
    def world() -> dict[str, Any]:
        current = deps.store.load_world()
        return world_to_json(current) if current is not None else {}

    @app.get("/outbox")
    def get_outbox() -> dict[str, Any]:
        return outbox(deps)

    @app.get("/ledger")
    def ledger() -> list[dict[str, Any]]:
        return [record.as_record() for record in pipeline.ledger().records()]

    @app.get("/ledger/verify")
    def verify() -> dict[str, Any]:
        ok, detail = pipeline.ledger().verify()
        return {"ok": ok, "detail": detail}

    @app.get("/rules")
    def rules() -> list[dict[str, str]]:
        return [
            {"name": rule.name, "describe": rule.describe} for rule in DEFAULT_RULES
        ]

    @app.get("/benchmark")
    def benchmark() -> dict[str, Any]:
        return run_benchmark().as_record()

    app.state.write_token = write_token
    app.state.pipeline = pipeline
    return app
