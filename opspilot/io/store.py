"""Where runs, the world and the ledger live between requests.

One `Store` protocol and two implementations: `MemoryStore` for tests and the
demo, `SQLiteStore` for anything that must survive a restart. Both run
through the same parametrised tests, because two stores that only *probably*
agree is how a bug appears only in production.

The world is stored as one JSON document. It is small (open incidents,
tickets, the service catalogue, on-call rotas) and it is always read and
written whole, which is exactly what the pure `apply_effect` model wants.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from opspilot.core.action import WorldView
from opspilot.core.record import DecisionRecord

__all__ = ["MemoryStore", "SQLiteStore", "Store", "world_from_json", "world_to_json"]


def world_to_json(world: WorldView) -> dict[str, Any]:
    return {
        "now": world.now.isoformat(),
        "incidents": {k: dict(v) for k, v in world.incidents.items()},
        "tickets": {k: dict(v) for k, v in world.tickets.items()},
        "services": {k: dict(v) for k, v in world.services.items()},
        "oncall": {k: list(v) for k, v in world.oncall.items()},
        "channels": sorted(world.channels),
    }


def world_from_json(data: Mapping[str, Any]) -> WorldView:
    return WorldView(
        now=datetime.fromisoformat(str(data["now"])),
        incidents={k: dict(v) for k, v in data.get("incidents", {}).items()},
        tickets={k: dict(v) for k, v in data.get("tickets", {}).items()},
        services={k: dict(v) for k, v in data.get("services", {}).items()},
        oncall={k: tuple(v) for k, v in data.get("oncall", {}).items()},
        channels=frozenset(data.get("channels", ())),
    )


class Store(Protocol):
    def load_world(self) -> WorldView | None: ...
    def save_world(self, world: WorldView) -> None: ...
    def is_applied(self, action_id: str) -> bool: ...
    def mark_applied(self, action_id: str) -> None: ...
    def save_run(self, run_id: str, record: Mapping[str, Any]) -> None: ...
    def get_run(self, run_id: str) -> dict[str, Any] | None: ...
    def list_runs(self) -> list[dict[str, Any]]: ...
    def append_ledger(self, record: DecisionRecord) -> None: ...
    def ledger(self) -> list[DecisionRecord]: ...


@dataclass
class MemoryStore:
    _world: dict[str, Any] | None = None
    _applied: set[str] = field(default_factory=set)
    _runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    _ledger: list[DecisionRecord] = field(default_factory=list)

    def load_world(self) -> WorldView | None:
        return world_from_json(self._world) if self._world is not None else None

    def save_world(self, world: WorldView) -> None:
        self._world = json.loads(json.dumps(world_to_json(world)))

    def is_applied(self, action_id: str) -> bool:
        return action_id in self._applied

    def mark_applied(self, action_id: str) -> None:
        self._applied.add(action_id)

    def save_run(self, run_id: str, record: Mapping[str, Any]) -> None:
        self._runs[run_id] = json.loads(json.dumps(record, default=str))

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._runs.get(run_id)

    def list_runs(self) -> list[dict[str, Any]]:
        return list(self._runs.values())

    def append_ledger(self, record: DecisionRecord) -> None:
        self._ledger.append(record)

    def ledger(self) -> list[DecisionRecord]:
        return list(self._ledger)


class SQLiteStore:
    """The same protocol on one SQLite file. Standard library only."""

    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS world (id INTEGER PRIMARY KEY CHECK (id = 1), doc TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS applied (action_id TEXT PRIMARY KEY, at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, doc TEXT NOT NULL, seq INTEGER);
            CREATE TABLE IF NOT EXISTS ledger (
                seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL, payload TEXT NOT NULL,
                prev_hash TEXT NOT NULL, hash TEXT NOT NULL
            );
            """
        )

    def close(self) -> None:
        self._db.close()

    def load_world(self) -> WorldView | None:
        row = self._db.execute("SELECT doc FROM world WHERE id = 1").fetchone()
        return world_from_json(json.loads(row[0])) if row else None

    def save_world(self, world: WorldView) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO world (id, doc) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET doc = excluded.doc",
                (json.dumps(world_to_json(world)),),
            )

    def is_applied(self, action_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM applied WHERE action_id = ?", (action_id,)
        ).fetchone()
        return row is not None

    def mark_applied(self, action_id: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO applied (action_id, at) VALUES (?, ?)",
                (action_id, datetime.now(timezone.utc).isoformat()),
            )

    def save_run(self, run_id: str, record: Mapping[str, Any]) -> None:
        with self._db:
            existing = self._db.execute(
                "SELECT seq FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            seq = (
                existing[0]
                if existing
                else (
                    self._db.execute(
                        "SELECT COALESCE(MAX(seq), 0) + 1 FROM runs"
                    ).fetchone()[0]
                )
            )
            self._db.execute(
                "INSERT INTO runs (run_id, doc, seq) VALUES (?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET doc = excluded.doc",
                (run_id, json.dumps(record, default=str), seq),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT doc FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT doc FROM runs ORDER BY seq").fetchall()
        return [json.loads(row[0]) for row in rows]

    def append_ledger(self, record: DecisionRecord) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO ledger (seq, run_id, payload, prev_hash, hash) VALUES (?, ?, ?, ?, ?)",
                (
                    record.seq,
                    record.run_id,
                    json.dumps(dict(record.payload)),
                    record.prev_hash,
                    record.hash,
                ),
            )

    def ledger(self) -> list[DecisionRecord]:
        rows = self._db.execute(
            "SELECT seq, run_id, payload, prev_hash, hash FROM ledger ORDER BY seq"
        ).fetchall()
        return [DecisionRecord(r[0], r[1], json.loads(r[2]), r[3], r[4]) for r in rows]
