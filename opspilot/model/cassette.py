"""Record model calls once, replay them forever.

A cassette is a JSON file mapping a request's content address to the
response it got. In `record` mode a miss is forwarded to a live port and
written down; in `replay` mode a miss is an error, never a silent live call,
because a test that quietly reaches the network is a test that passes on a
laptop and fails in CI for reasons nobody can see.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from opspilot.model.port import ModelPort, ModelRequest, ModelResponse

__all__ = ["Cassette", "CassetteMiss", "CassetteMode"]


class CassetteMode(StrEnum):
    REPLAY = "replay"
    RECORD = "record"


class CassetteMiss(LookupError):
    """A replayed run asked something that was never recorded."""


@dataclass
class Cassette:
    path: Path
    mode: CassetteMode = CassetteMode.REPLAY
    inner: ModelPort | None = None
    _entries: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path.exists():
            self._entries = json.loads(self.path.read_text(encoding="utf-8"))
        if self.mode is CassetteMode.RECORD and self.inner is None:
            raise ValueError("record mode needs a live port to record from")

    def __len__(self) -> int:
        return len(self._entries)

    def complete(self, request: ModelRequest) -> ModelResponse:
        entry = self._entries.get(request.key)
        if entry is not None:
            return ModelResponse(
                text=str(entry["text"]),
                model=str(entry["model"]),
                call_id=request.key,
                tokens_in=int(str(entry.get("tokens_in", 0))),
                tokens_out=int(str(entry.get("tokens_out", 0))),
            )
        if self.mode is CassetteMode.REPLAY or self.inner is None:
            raise CassetteMiss(
                f"no recording for {request.task} request {request.key}; "
                "re-record with --record against a live model"
            )
        response = self.inner.complete(request)
        self._entries[request.key] = {
            "task": request.task,
            "text": response.text,
            "model": response.model,
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
        }
        self.save()
        return ModelResponse(
            response.text,
            response.model,
            request.key,
            response.tokens_in,
            response.tokens_out,
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._entries, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
