"""The one interface every model call goes through.

Nothing outside `opspilot.model` knows which provider is behind a call. The
pipeline talks to a `ModelPort`; the port may be a live HTTP client, a
cassette replaying recorded responses, or a scripted fake. That is what lets
CI run the whole agent with no key, no network and the same answer forever.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = ["ModelPort", "ModelRequest", "ModelResponse", "RecordingPort"]


@dataclass(frozen=True, slots=True)
class ModelRequest:
    task: str
    system: str
    prompt: str
    max_tokens: int = 1200
    temperature: float = 0.0

    @property
    def key(self) -> str:
        """Content address of the request. Same request, same key, forever."""
        payload = json.dumps(
            {
                "task": self.task,
                "system": self.system,
                "prompt": self.prompt,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    @property
    def estimated_tokens(self) -> int:
        return (len(self.system) + len(self.prompt)) // 4 + 1


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    model: str
    call_id: str
    tokens_in: int = 0
    tokens_out: int = 0

    def as_record(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "call_id": self.call_id,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
        }


@runtime_checkable
class ModelPort(Protocol):
    def complete(self, request: ModelRequest) -> ModelResponse: ...


@dataclass
class RecordingPort:
    """Wraps a port and keeps every request it forwarded.

    Used by the benchmark to prove that no secret ever reached a model: it
    reads back every prompt that crossed this boundary and searches it for
    the planted values.
    """

    inner: ModelPort
    requests: list[ModelRequest] = field(default_factory=list)

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return self.inner.complete(request)
