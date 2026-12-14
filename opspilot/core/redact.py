"""Secrets and personal data out of the text before any model reads it.

Redaction runs first, ahead of extraction, because the extraction call is the
one place text leaves the process. A credential pasted into an alert body by
a tired engineer must not become a line in a model provider's request log,
and "the provider promises not to keep it" is a policy, not a control.

Two properties matter more than coverage:

  * **Reversible.** Each redacted value is replaced by a stable placeholder
    and kept in a `Vault` that never leaves the process. A human looking at
    an incident can still see the original; a model never can. Without
    reversibility, operators route around redaction to get their data back,
    and then there is no redaction.

  * **Stable.** The same value redacted twice gets the same placeholder, so
    "the same customer email appears in four alerts" survives redaction.
    Correlation depends on it.

Patterns are ordered secrets-first. A bearer token can look like a long
number and an email can sit inside a connection string; redacting the more
dangerous class first means the less dangerous pattern never sees a
half-redacted secret and mangles it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "Finding",
    "Redaction",
    "Redactor",
    "SecretKind",
    "Vault",
    "luhn_valid",
]


class SecretKind(StrEnum):
    PRIVATE_KEY = "private_key"
    AWS_ACCESS_KEY = "aws_access_key"
    PROVIDER_TOKEN = "provider_token"
    JWT = "jwt"
    BEARER = "bearer"
    ASSIGNED_SECRET = "assigned_secret"
    CONNECTION_STRING = "connection_string"
    CARD = "card"
    EMAIL = "email"
    PHONE = "phone"

    @property
    def is_secret(self) -> bool:
        """Credentials, as opposed to personal data.

        The split matters for reporting: a leaked email is a privacy
        incident, a leaked credential is a security incident with a rotation
        attached, and a dashboard that sums them hides the second inside the
        first.
        """
        return self not in (SecretKind.EMAIL, SecretKind.PHONE, SecretKind.CARD)


def luhn_valid(digits: str) -> bool:
    """The card-number checksum. Cuts false positives on order ids to near zero."""
    numbers = [int(char) for char in digits if char.isdigit()]
    if not 13 <= len(numbers) <= 19:
        return False
    total = 0
    for index, value in enumerate(reversed(numbers)):
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


@dataclass(frozen=True, slots=True)
class _Rule:
    kind: SecretKind
    pattern: re.Pattern[str]
    group: int = 0
    """Which group is the sensitive part. `password=hunter2` keeps the key
       and loses the value, so an operator still knows *what* was pasted."""

    accept: Callable[[str], bool] | None = None


_RULES: tuple[_Rule, ...] = (
    _Rule(
        SecretKind.PRIVATE_KEY,
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?"
            r"-----END [A-Z ]*PRIVATE KEY-----"
        ),
    ),
    _Rule(
        SecretKind.CONNECTION_STRING,
        re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:([^\s@/]+)@", re.IGNORECASE),
        group=1,
    ),
    _Rule(SecretKind.AWS_ACCESS_KEY, re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    _Rule(
        SecretKind.PROVIDER_TOKEN,
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
            r"xox[abpr]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{16,})\b"
        ),
    ),
    _Rule(
        SecretKind.JWT,
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    _Rule(
        SecretKind.BEARER,
        re.compile(r"\bBearer\s+([A-Za-z0-9._~+/=-]{16,})", re.IGNORECASE),
        group=1,
    ),
    _Rule(
        SecretKind.ASSIGNED_SECRET,
        re.compile(
            r"\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|"
            r"client[_-]?secret|auth[_-]?token|token)\b\s*[:=]\s*[\"']?"
            r"([^\s\"',;]{4,})",
            re.IGNORECASE,
        ),
        group=1,
    ),
    _Rule(
        SecretKind.CARD,
        re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
        accept=luhn_valid,
    ),
    _Rule(
        SecretKind.EMAIL,
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    _Rule(
        SecretKind.PHONE,
        re.compile(
            r"(?<![\w+])(?:\+\d{1,3}[\s-]?\d{2,5}[\s-]?\d{3,5}[\s-]?\d{3,5}"
            r"|\(\d{3}\)\s?\d{3}[\s-]\d{4})(?!\w)"
        ),
    ),
)

_PLACEHOLDER = re.compile(r"\[REDACTED:([A-Z_]+):(\d+)\]")


@dataclass
class Vault:
    """Placeholder ↔ original, kept in process and never serialised by default.

    `as_record` deliberately omits the originals. A vault that serialised its
    contents into the run record would put every secret straight back into
    the store the redaction was protecting.
    """

    _by_value: dict[tuple[SecretKind, str], str] = field(default_factory=dict)
    _by_placeholder: dict[str, str] = field(default_factory=dict)
    _counters: dict[SecretKind, int] = field(default_factory=dict)

    def placeholder_for(self, kind: SecretKind, value: str) -> str:
        key = (kind, value)
        existing = self._by_value.get(key)
        if existing is not None:
            return existing
        number = self._counters.get(kind, 0) + 1
        self._counters[kind] = number
        placeholder = f"[REDACTED:{kind.name}:{number}]"
        self._by_value[key] = placeholder
        self._by_placeholder[placeholder] = value
        return placeholder

    def restore(self, text: str) -> str:
        """Put the originals back. For human eyes only."""
        return _PLACEHOLDER.sub(
            lambda match: self._by_placeholder.get(match.group(0), match.group(0)),
            text,
        )

    def __len__(self) -> int:
        return len(self._by_placeholder)

    def originals(self) -> frozenset[str]:
        return frozenset(self._by_placeholder.values())

    def as_record(self) -> dict[str, Any]:
        return {
            "entries": len(self),
            "by_kind": {kind.value: count for kind, count in self._counters.items()},
        }


@dataclass(frozen=True, slots=True)
class Finding:
    kind: SecretKind
    placeholder: str

    def as_record(self) -> dict[str, str]:
        return {"kind": self.kind.value, "placeholder": self.placeholder}


@dataclass(frozen=True, slots=True)
class Redaction:
    """Redacted text, what was found, and the vault that can undo it."""

    text: str
    findings: tuple[Finding, ...]
    vault: Vault

    @property
    def secrets_found(self) -> int:
        return sum(1 for finding in self.findings if finding.kind.is_secret)

    @property
    def pii_found(self) -> int:
        return sum(1 for finding in self.findings if not finding.kind.is_secret)

    def as_record(self) -> dict[str, Any]:
        return {
            "findings": [finding.as_record() for finding in self.findings],
            "secrets_found": self.secrets_found,
            "pii_found": self.pii_found,
            "vault": self.vault.as_record(),
        }


@dataclass(frozen=True, slots=True)
class Redactor:
    """Applies the ordered rule set. Stateless; the vault carries the state."""

    redact_pii: bool = True

    def redact(self, text: str, vault: Vault | None = None) -> Redaction:
        vault = vault if vault is not None else Vault()
        findings: list[Finding] = []
        current = text
        for rule in _RULES:
            if not self.redact_pii and not rule.kind.is_secret:
                continue
            current = self._apply(rule, current, vault, findings)
        return Redaction(text=current, findings=tuple(findings), vault=vault)

    @staticmethod
    def _apply(rule: _Rule, text: str, vault: Vault, findings: list[Finding]) -> str:
        pieces: list[str] = []
        cursor = 0
        for match in rule.pattern.finditer(text):
            value = match.group(rule.group)
            if not value or _PLACEHOLDER.fullmatch(value):
                continue
            if rule.accept is not None and not rule.accept(value):
                continue
            start, end = match.span(rule.group)
            # A placeholder from an earlier rule must never be re-redacted
            # by a later, looser one.
            if _PLACEHOLDER.search(text[start:end]):
                continue
            placeholder = vault.placeholder_for(rule.kind, value)
            pieces.append(text[cursor:start])
            pieces.append(placeholder)
            cursor = end
            findings.append(Finding(rule.kind, placeholder))
        pieces.append(text[cursor:])
        return "".join(pieces)
