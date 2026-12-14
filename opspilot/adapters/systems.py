"""External systems behind ports: ticketing, chat and on-call paging.

Each port is the narrow set of calls the executor makes, and each call
carries an idempotency key — the action id — so a retried execution can
never open a second ticket or page a team twice. The in-memory
implementations are reference adapters: they keep what was sent so the demo
and the tests can show it, and they enforce idempotency exactly the way a
real adapter must.

A real deployment implements the same protocols over ServiceNow's Table API,
Slack's `chat.postMessage` and PagerDuty's Events API. Nothing here has
talked to those systems; the ports are where that work plugs in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "Adapters",
    "ChatPort",
    "InMemoryChat",
    "InMemoryOnCall",
    "InMemoryTickets",
    "OnCallPort",
    "TicketPort",
]


class TicketPort(Protocol):
    def create(self, ticket_id: str, fields: Mapping[str, Any], *, key: str) -> str: ...
    def update(
        self, ticket_id: str, fields: Mapping[str, Any], *, key: str
    ) -> None: ...


class ChatPort(Protocol):
    def post(self, channel: str, text: str, *, key: str) -> str: ...
    def delete(self, channel: str, message_id: str, *, key: str) -> None: ...


class OnCallPort(Protocol):
    def page(
        self, team: str, responders: tuple[str, ...], subject: str, *, key: str
    ) -> str: ...
    def withdraw(self, team: str, responders: tuple[str, ...], *, key: str) -> None: ...


@dataclass
class _Idempotent:
    seen: dict[str, str] = field(default_factory=dict)

    def once(self, key: str, value: str) -> tuple[bool, str]:
        if key in self.seen:
            return False, self.seen[key]
        self.seen[key] = value
        return True, value


@dataclass
class InMemoryTickets:
    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)
    log: list[dict[str, Any]] = field(default_factory=list)
    _keys: _Idempotent = field(default_factory=_Idempotent)

    def create(self, ticket_id: str, fields: Mapping[str, Any], *, key: str) -> str:
        fresh, value = self._keys.once(key, ticket_id)
        if fresh:
            self.tickets[ticket_id] = dict(fields)
            self.log.append({"op": "create", "ticket_id": ticket_id, "key": key})
        return value

    def update(self, ticket_id: str, fields: Mapping[str, Any], *, key: str) -> None:
        fresh, _ = self._keys.once(key, ticket_id)
        if fresh:
            self.tickets.setdefault(ticket_id, {}).update(fields)
            self.log.append({"op": "update", "ticket_id": ticket_id, "key": key})


@dataclass
class InMemoryChat:
    messages: list[dict[str, str]] = field(default_factory=list)
    _keys: _Idempotent = field(default_factory=_Idempotent)

    def post(self, channel: str, text: str, *, key: str) -> str:
        fresh, value = self._keys.once(key, key)
        if fresh:
            self.messages.append({"channel": channel, "text": text, "message_id": key})
        return value

    def delete(self, channel: str, message_id: str, *, key: str) -> None:
        fresh, _ = self._keys.once(key, message_id)
        if fresh:
            self.messages = [m for m in self.messages if m["message_id"] != message_id]


@dataclass
class InMemoryOnCall:
    pages: list[dict[str, Any]] = field(default_factory=list)
    _keys: _Idempotent = field(default_factory=_Idempotent)

    def page(
        self, team: str, responders: tuple[str, ...], subject: str, *, key: str
    ) -> str:
        fresh, value = self._keys.once(key, key)
        if fresh:
            self.pages.append(
                {
                    "team": team,
                    "responders": list(responders),
                    "subject": subject,
                    "key": key,
                    "status": "triggered",
                }
            )
        return value

    def withdraw(self, team: str, responders: tuple[str, ...], *, key: str) -> None:
        fresh, _ = self._keys.once(key, team)
        if fresh:
            for page in self.pages:
                if page["team"] == team and page["status"] == "triggered":
                    page["status"] = "withdrawn"


@dataclass
class Adapters:
    tickets: TicketPort = field(default_factory=InMemoryTickets)
    chat: ChatPort = field(default_factory=InMemoryChat)
    oncall: OnCallPort = field(default_factory=InMemoryOnCall)
