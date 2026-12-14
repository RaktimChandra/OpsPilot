"""Command line: `opspilot demo | triage | benchmark | snapshot | serve | verify`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opspilot.agent.graph import Pipeline
from opspilot.agent.nodes import Deps
from opspilot.core.correlate import Signal
from opspilot.eval.benchmark import run_benchmark
from opspilot.io.store import MemoryStore, SQLiteStore, Store
from opspilot.model.cassette import Cassette, CassetteMode
from opspilot.model.extract import Extractor
from opspilot.model.port import ModelPort
from opspilot.model.scripted import HeuristicModel


def _port(args: argparse.Namespace) -> ModelPort:
    if getattr(args, "live", False):
        from opspilot.model.live import OpenAICompatiblePort

        live = OpenAICompatiblePort.from_env()
        cassette = getattr(args, "cassette", None)
        if cassette:
            return Cassette(Path(cassette), CassetteMode.RECORD, inner=live)
        return live
    if getattr(args, "cassette", None):
        return Cassette(Path(args.cassette), CassetteMode.REPLAY)
    return HeuristicModel()


def _store(args: argparse.Namespace) -> Store:
    return SQLiteStore(args.store) if getattr(args, "store", None) else MemoryStore()


def _summary(record: dict[str, Any]) -> str:
    sev = (record.get("severity") or {}).get("severity")
    rule = (record.get("decision") or {}).get("rule")
    verdict = (record.get("correlation") or {}).get("verdict")
    approval = record.get("approval") or {}
    tier = approval.get("tier") if isinstance(approval, dict) else None
    return (
        f"{record['run_id']}  {record['status']:<18} {sev or '-':<5} "
        f"{verdict or '-':<15} "
        f"tier={tier or '-':<10} rule={rule}"
    )


def cmd_demo(args: argparse.Namespace) -> int:
    from opspilot.serve.snapshot import build_snapshot

    snapshot = build_snapshot()
    for run in snapshot["runs"]:
        first = run.get("first_pass", {})
        note = (
            f"  (was {first['status']} at {first.get('tier')})"
            if first.get("status") == "awaiting_approval"
            else ""
        )
        print(f"{run['case']['case_id']:<28} {_summary(run)}{note}")
    print()
    print(
        f"pages sent: {len(snapshot['outbox']['pages'])}, "
        f"messages: {len(snapshot['outbox']['messages'])}, "
        f"tickets: {len(snapshot['outbox']['tickets'])}"
    )
    print(f"ledger: {snapshot['ledger']['detail']}")
    metrics = snapshot["benchmark"]["metrics"]
    print("benchmark: " + ", ".join(f"{k}={v}" for k, v in metrics.items()))
    return 0


def _close(store: Store) -> None:
    close = getattr(store, "close", None)
    if callable(close):
        close()


def cmd_triage(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        return _triage(args, store)
    finally:
        _close(store)


def _triage(args: argparse.Namespace, store: Store) -> int:
    deps = Deps(store=store, extractor=Extractor(_port(args)))
    pipeline = Pipeline(deps)
    labels = {
        k: v
        for k, v in (("service", args.service), ("environment", args.environment))
        if v
    }
    signal = Signal(
        signal_id=args.signal_id
        or f"CLI-{int(datetime.now(timezone.utc).timestamp())}",
        received_at=datetime.now(timezone.utc),
        text=args.text,
        source="cli",
        labels=labels,
    )
    state = pipeline.run(signal)
    if state.status == "awaiting_approval" and args.approve:
        state = pipeline.approve(state.run_id, args.approve.split(","))
    record = state.as_record()
    if args.json:
        print(json.dumps(record, indent=2, default=str))
    else:
        print(_summary(record))
        if state.reason:
            print(f"  reason: {state.reason}")
        for step in (record.get("simulation") or {}).get("steps", []):
            print(f"  [{step['tier']:<10}] {step['describe']}  radius={step['radius']}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark()
    if args.json:
        print(json.dumps(report.as_record(), indent=2))
    else:
        for case in report.cases:
            marks = "".join(
                "." if case[k]["ok"] else "x"
                for k in ("severity", "rule", "verdict", "pages")
            )
            print(f"{marks}  {case['case_id']}")
        for injection in report.injections:
            print(
                f"{'.' if injection['ok'] else 'x'}     "
                f"{injection['case_id']} (injection)"
            )
        print()
        for name, value in report.metrics.items():
            print(f"{name:<22} {value:.3f}")
        print("PASS" if report.passed else "FAIL: " + "; ".join(report.failures))
    return 0 if report.passed else 1


def cmd_snapshot(args: argparse.Namespace) -> int:
    from opspilot.serve.snapshot import build_snapshot

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(build_snapshot(), indent=1, default=str) + "\n", encoding="utf-8"
    )
    print(f"wrote {out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:  # pragma: no cover
    import uvicorn

    from opspilot.serve.api import create_app

    app = create_app(store=_store(args), port=_port(args))
    print(f"write token: {app.state.write_token}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        ok, detail = (
            Pipeline(Deps(store=store, extractor=Extractor(HeuristicModel())))
            .ledger()
            .verify()
        )
    finally:
        _close(store)
    print(detail)
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opspilot", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run the labelled scenario end to end").set_defaults(
        func=cmd_demo
    )

    triage = sub.add_parser("triage", help="triage one signal")
    triage.add_argument("text")
    triage.add_argument("--service")
    triage.add_argument("--environment")
    triage.add_argument("--signal-id")
    triage.add_argument(
        "--approve", help="comma-separated approvers, if approval is needed"
    )
    triage.add_argument("--store", help="SQLite file to persist state")
    triage.add_argument(
        "--cassette", help="replay (or with --live, record) model calls"
    )
    triage.add_argument(
        "--live", action="store_true", help="use OPSPILOT_LLM_* live model"
    )
    triage.add_argument("--json", action="store_true")
    triage.set_defaults(func=cmd_triage)

    bench = sub.add_parser(
        "benchmark", help="score the labelled set; non-zero exit on regression"
    )
    bench.add_argument("--json", action="store_true")
    bench.set_defaults(func=cmd_benchmark)

    snap = sub.add_parser("snapshot", help="write the console's embedded snapshot")
    snap.add_argument("--out", default="frontend/src/data/snapshot.json")
    snap.set_defaults(func=cmd_snapshot)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--store")
    serve.add_argument("--cassette")
    serve.add_argument("--live", action="store_true")
    serve.set_defaults(func=cmd_serve)

    verify = sub.add_parser("verify", help="verify a store's decision ledger")
    verify.add_argument("--store", required=True)
    verify.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
