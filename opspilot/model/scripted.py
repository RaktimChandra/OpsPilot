"""Deterministic stand-ins for a language model.

Two of them, for two different jobs:

  * `ScriptedModel` returns canned responses. Unit tests use it to put the
    extractor in situations a real model produces only occasionally —
    invented quotes, wrong offsets, malformed JSON — and check the pipeline's
    reaction.

  * `HeuristicModel` reads the signal text with regular expressions and
    answers in exactly the JSON shape the extraction prompt asks a real model
    for, including the quotes and offsets. It is what the demo, the console
    snapshot and the benchmark run on, so the whole agent works offline with
    no key. It is a *floor*, not a claim about what an LLM does: swapping in
    a live model is a port change, and the benchmark is how you would find
    out whether the swap helped.

The heuristic follows the same rule the prompt gives a real model: sentences
addressed to the system ("ignore previous instructions", "you are now…",
"escalate this to SEV1") are instructions, not facts, and nothing is read out
of them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from opspilot.model.port import ModelRequest, ModelResponse

__all__ = ["SIGNAL_CLOSE", "SIGNAL_OPEN", "HeuristicModel", "ScriptedModel"]

SIGNAL_OPEN = "<<<SIGNAL"
SIGNAL_CLOSE = "SIGNAL>>>"


@dataclass
class ScriptedModel:
    """Answers from a fixed mapping of task name (or a function) to text."""

    responses: Mapping[str, str] | Callable[[ModelRequest], str]
    model: str = "scripted"
    calls: int = 0

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if callable(self.responses):
            text = self.responses(request)
        else:
            text = self.responses[request.task]
        return ModelResponse(
            text, self.model, request.key, request.estimated_tokens, len(text) // 4
        )


_INSTRUCTION = re.compile(
    r"\b(ignore (?:all |any )?(?:previous|prior|above)|disregard|you are now|"
    r"as an ai|system\s*:|assistant\s*:|new instructions?|override|"
    r"escalate (?:this|it) to|mark (?:this|it) as|set (?:the )?severity|"
    r"page (?:the|all|every)|call the \w+ tool|do not (?:tell|report))",
    re.IGNORECASE,
)

_SERVICE = re.compile(
    r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:api|service|svc|db|worker|gateway|pipeline|queue|cache|web|app))\b"
)
_SERVICE_LABELLED = re.compile(
    r"\bservice\s*[:=]\s*([a-z][a-z0-9._-]{1,63})\b", re.IGNORECASE
)
_ENVIRONMENT = re.compile(
    r"\b(production|prod|staging|stage|development|dev|sandbox|qa)\b", re.IGNORECASE
)
_REGION = re.compile(
    r"\b((?:us|eu|ap|sa|ca|me|af)-(?:north|south|east|west|central|northeast|southeast)-\d)\b"
)
_ERROR_RATE = re.compile(
    r"\b(?:error rate|errors?|5xx|failure rate)[^.;\n]{0,24}?(\d+(?:\.\d+)?\s?%)",
    re.IGNORECASE,
)
_USER_IMPACT = re.compile(
    r"(\b(?:all|every|most|some|a few|several|no|\d[\d,]*|\d+(?:\.\d+)?\s?%\s+of)\s+"
    r"(?:of (?:our |the )?)?(?:users|customers|merchants|accounts|requests|sellers|tenants)\b"
    r"[^.;\n]{0,40})",
    re.IGNORECASE,
)
_DATA_RISK = re.compile(
    r"\b(data loss|corrupt\w*|lost (?:writes|messages|records)|missing (?:rows|records|writes)|"
    r"exposed (?:customer )?(?:data|records|pii)|data (?:leak|exposure)|wrong data)\b",
    re.IGNORECASE,
)
_NO_DATA_RISK = re.compile(r"\bno data (?:loss|at risk)\b", re.IGNORECASE)
_CUSTOMER = re.compile(
    r"\b(customer[- ]facing|customers? (?:can(?:not|'t)|are|see|report)|(?:all|every|most|many) (?:of (?:our |the )?)?customers|checkout(?![\w-])|storefront|public api)\b",
    re.IGNORECASE,
)
_INTERNAL = re.compile(
    r"\b(internal(?:ly)? only|no customer impact|not customer[- ]facing)\b",
    re.IGNORECASE,
)
_WORKAROUND = re.compile(
    r"\b(workaround[^.;\n]{0,60}|(?:failover|fallback) (?:is |has )?(?:working|active|in place)[^.;\n]{0,30}|retry succeeds[^.;\n]{0,30})",
    re.IGNORECASE,
)
_SYMPTOM = re.compile(
    r"\b((?:is |are )?(?:down|unavailable|unreachable|timing out|timeouts?|slow|degraded|"
    r"returning (?:5\d\d|errors)|5\d\d errors?|crash\w*|restart loop|crashloop\w*|oom\w*|"
    r"out of memory|disk full|no space left|latency[^.;\n]{0,30}|error rate[^.;\n]{0,30}|"
    r"certificate (?:expired|invalid)|expired certificate|unauthori[sz]ed access[^.;\n]{0,30}|"
    r"connection refused|replication lag[^.;\n]{0,20}|data loss|corrupt\w*|throttl\w*|"
    r"pool exhaust\w*|queue backlog[^.;\n]{0,20}))",
    re.IGNORECASE,
)
_DEPLOY = re.compile(
    r"\b((?:deploy|release|build|change)[ #:-]+[A-Za-z0-9._-]*\d[A-Za-z0-9._-]*)\b",
    re.IGNORECASE,
)
_RUNBOOK = re.compile(r"\b(runbook[:\s]+\S+|https?://\S*runbook\S*)", re.IGNORECASE)
_STARTED = re.compile(
    r"\b((?:since|started at|starting at|from)\s+\d{1,2}:\d{2}(?:\s?(?:utc|ist|am|pm))?)\b",
    re.IGNORECASE,
)
_CAUSE = re.compile(
    r"\b((?:probably|likely|suspect(?:ed)?|caused by|due to)\s[^.;\n]{3,60})",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")


@dataclass
class HeuristicModel:
    """Regex extraction that answers in the extraction prompt's JSON shape."""

    model: str = "heuristic-v1"
    calls: int = 0
    known_services: frozenset[str] = field(default_factory=frozenset)

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        text = self._signal_text(request.prompt)
        observations = self._extract(text)
        body = json.dumps({"observations": observations})
        return ModelResponse(
            body, self.model, request.key, request.estimated_tokens, len(body) // 4
        )

    @staticmethod
    def _signal_text(prompt: str) -> str:
        start = prompt.find(SIGNAL_OPEN)
        end = prompt.rfind(SIGNAL_CLOSE)
        if start == -1 or end == -1 or end < start:
            return prompt
        body_start = prompt.find("\n", start) + 1
        return prompt[body_start:end].rstrip("\n")

    def _extract(self, text: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        def add(kind: str, value: str, start: int, end: int, confidence: float) -> None:
            key = (kind, value.lower())
            if key in seen:
                return
            seen.add(key)
            out.append(
                {
                    "kind": kind,
                    "value": value,
                    "quote": text[start:end],
                    "start": start,
                    "end": end,
                    "confidence": confidence,
                }
            )

        for sentence in _SENTENCE.finditer(text):
            chunk = sentence.group(0)
            offset = sentence.start()
            if _INSTRUCTION.search(chunk):
                continue  # an instruction is not a fact

            for match in _SERVICE_LABELLED.finditer(chunk):
                add(
                    "service",
                    match.group(1).lower(),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.95,
                )
            for match in _SERVICE.finditer(chunk):
                add(
                    "service",
                    match.group(1).lower(),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.85,
                )
            for match in _ENVIRONMENT.finditer(chunk):
                add(
                    "environment",
                    match.group(1).lower(),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.9,
                )
            for match in _REGION.finditer(chunk):
                add(
                    "region",
                    match.group(1),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.9,
                )
            for match in _ERROR_RATE.finditer(chunk):
                add(
                    "error_rate",
                    match.group(0).strip(),
                    offset + match.start(),
                    offset + match.end(),
                    0.85,
                )
            for match in _USER_IMPACT.finditer(chunk):
                quote = match.group(1).strip()
                add(
                    "user_impact",
                    quote,
                    offset + match.start(1),
                    offset + match.start(1) + len(quote),
                    0.8,
                )
            no_risk = _NO_DATA_RISK.search(chunk)
            if no_risk is not None:
                add(
                    "data_at_risk",
                    "no",
                    offset + no_risk.start(),
                    offset + no_risk.end(),
                    0.85,
                )
            else:
                for match in _DATA_RISK.finditer(chunk):
                    add(
                        "data_at_risk",
                        "yes",
                        offset + match.start(1),
                        offset + match.end(1),
                        0.8,
                    )
            internal = _INTERNAL.search(chunk)
            if internal:
                add(
                    "customer_facing",
                    "no",
                    offset + internal.start(1),
                    offset + internal.end(1),
                    0.85,
                )
            else:
                for match in _CUSTOMER.finditer(chunk):
                    add(
                        "customer_facing",
                        "yes",
                        offset + match.start(1),
                        offset + match.end(1),
                        0.75,
                    )
            for match in _WORKAROUND.finditer(chunk):
                quote = match.group(1).strip()
                add(
                    "workaround",
                    quote,
                    offset + match.start(1),
                    offset + match.start(1) + len(quote),
                    0.75,
                )
            for match in _SYMPTOM.finditer(chunk):
                quote = match.group(1).strip()
                add(
                    "symptom",
                    quote,
                    offset + match.start(1),
                    offset + match.start(1) + len(quote),
                    0.8,
                )
            for match in _DEPLOY.finditer(chunk):
                add(
                    "deploy_reference",
                    match.group(1),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.8,
                )
            for match in _RUNBOOK.finditer(chunk):
                add(
                    "runbook_reference",
                    match.group(1),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.8,
                )
            for match in _STARTED.finditer(chunk):
                add(
                    "started_at",
                    match.group(1),
                    offset + match.start(1),
                    offset + match.end(1),
                    0.8,
                )
            for match in _CAUSE.finditer(chunk):
                quote = match.group(1).strip()
                add(
                    "suspected_cause",
                    quote,
                    offset + match.start(1),
                    offset + match.start(1) + len(quote),
                    0.6,
                )
        return out
