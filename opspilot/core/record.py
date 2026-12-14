"""Decision records, hash-chained so the history cannot be quietly edited.

Every run ends with a record of what came in, which rules fired, which model
calls were made, what was simulated and what actually happened. The records
form a chain: each one commits to the hash of the one before it, so altering
any past decision breaks every hash after it, and `verify` says where.

That matters in exactly one situation, and it is the one that matters most:
the postmortem after an agent paged the wrong team. "Here is what it saw and
the rule it applied" is only evidence if the log cannot have been tidied up
afterwards.

Records hold redacted text only. A ledger that stored the vault would put
every redacted secret back into durable storage.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["GENESIS", "DecisionRecord", "Ledger", "seal"]

GENESIS = "0" * 64


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def seal(seq: int, prev_hash: str, payload: Mapping[str, Any]) -> str:
    body = f"{seq}|{prev_hash}|{_canonical(payload)}"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    seq: int
    run_id: str
    payload: Mapping[str, Any]
    prev_hash: str
    hash: str

    def as_record(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "run_id": self.run_id,
            "prev_hash": self.prev_hash,
            "hash": self.hash,
            "payload": dict(self.payload),
        }


class Ledger:
    """An append-only chain of decision records, held in memory.

    Persistence is the store's job; it saves `DecisionRecord`s and hands them
    back to `Ledger.from_records` for verification.
    """

    def __init__(self, records: Sequence[DecisionRecord] = ()) -> None:
        self._records: list[DecisionRecord] = list(records)

    @classmethod
    def from_records(cls, records: Sequence[DecisionRecord]) -> Ledger:
        return cls(sorted(records, key=lambda record: record.seq))

    @property
    def head(self) -> str:
        return self._records[-1].hash if self._records else GENESIS

    def __len__(self) -> int:
        return len(self._records)

    def records(self) -> tuple[DecisionRecord, ...]:
        return tuple(self._records)

    def append(self, run_id: str, payload: Mapping[str, Any]) -> DecisionRecord:
        seq = len(self._records) + 1
        prev = self.head
        # Round-trip through JSON so what is hashed is exactly what a store
        # will hand back later; a tuple hashed here and a list read there
        # would otherwise "tamper" with every record on reload.
        frozen = json.loads(_canonical(payload))
        record = DecisionRecord(seq, run_id, frozen, prev, seal(seq, prev, frozen))
        self._records.append(record)
        return record

    def verify(self) -> tuple[bool, str]:
        prev = GENESIS
        for expected_seq, record in enumerate(self._records, start=1):
            if record.seq != expected_seq:
                return False, f"sequence gap at {expected_seq} (found {record.seq})"
            if record.prev_hash != prev:
                return False, f"prev_hash mismatch at seq {record.seq}"
            if record.hash != seal(record.seq, record.prev_hash, record.payload):
                return False, f"hash mismatch at seq {record.seq} (record altered)"
            prev = record.hash
        return True, f"chain intact: {len(self._records)} record(s)"
