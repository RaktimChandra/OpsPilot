"""The HTTP API and the command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opspilot.cli import main
from opspilot.serve.api import create_app

AUTH = {"Authorization": "Bearer test-token"}
OUTAGE = "checkout-api in production is returning 503 errors. All customers on the storefront cannot pay."


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(token="test-token"))


def test_writes_need_the_token(client: TestClient) -> None:
    assert client.post("/signals", json={"text": OUTAGE}).status_code == 401
    assert client.get("/health").json()["token"] == "configured"


def test_signal_approve_and_audit_flow(client: TestClient) -> None:
    run = client.post(
        "/signals",
        headers=AUTH,
        json={
            "text": OUTAGE,
            "signal_id": "S1",
            "received_at": "2026-12-14T03:00:00+00:00",
        },
    ).json()
    assert run["status"] == "awaiting_approval"
    assert run["approval"]["tier"] == "two_person"

    done = client.post(
        f"/runs/{run['run_id']}/approve",
        headers=AUTH,
        json={"approvers": ["ana", "bo"]},
    ).json()
    assert done["status"] == "completed"
    assert len(client.get("/outbox").json()["pages"]) == 2
    assert client.get("/ledger/verify").json()["ok"] is True
    assert client.get("/runs").json()[0]["severity"] == "SEV1"
    assert client.get(f"/runs/{run['run_id']}").status_code == 200
    assert (
        client.post(
            f"/runs/{run['run_id']}/approve", headers=AUTH, json={"approvers": ["x"]}
        ).status_code
        == 409
    )

    incident_id = next(iter(client.get("/world").json()["incidents"]))
    resolved = client.post(
        f"/incidents/{incident_id}/resolve", headers=AUTH, json={"by": "ana"}
    )
    assert resolved.json()["status"] == "resolved"


def test_not_found_and_validation(client: TestClient) -> None:
    assert client.get("/runs/nope").status_code == 404
    assert (
        client.post(
            "/runs/nope/approve", headers=AUTH, json={"approvers": ["a"]}
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/incidents/nope/resolve", headers=AUTH, json={"by": "a"}
        ).status_code
        == 404
    )
    naive = client.post(
        "/signals",
        headers=AUTH,
        json={"text": "x", "received_at": "2026-12-14T03:00:00"},
    )
    assert naive.status_code == 422


def test_rules_and_benchmark_endpoints(client: TestClient) -> None:
    assert client.get("/rules").json()[-1]["name"] == "default_ticket_only"
    assert client.get("/benchmark").json()["passed"] is True


def test_generated_token_is_reported_not_disabled() -> None:
    app = create_app()
    assert TestClient(app).get("/health").json()["token"].startswith("generated")
    assert app.state.write_token


def test_cli_benchmark_and_triage(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["benchmark"]) == 0
    assert "PASS" in capsys.readouterr().out

    db = tmp_path / "ops.db"
    assert (
        main(
            [
                "triage",
                OUTAGE,
                "--store",
                str(db),
                "--approve",
                "ana,bo",
                "--signal-id",
                "S1",
            ]
        )
        == 0
    )
    assert "completed" in capsys.readouterr().out
    assert main(["verify", "--store", str(db)]) == 0
    assert "chain intact" in capsys.readouterr().out

    assert (
        main(
            ["triage", "auth-service in staging is slow", "--json", "--signal-id", "S2"]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["decision"]["rule"]
        == "non_production_never_pages"
    )


def test_cli_snapshot_and_demo(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    out = tmp_path / "snap.json"
    assert main(["snapshot", "--out", str(out)]) == 0
    snapshot = json.loads(out.read_text())
    assert snapshot["ledger"]["ok"] and len(snapshot["runs"]) == 18
    assert main(["demo"]) == 0
    assert "chain intact" in capsys.readouterr().out
