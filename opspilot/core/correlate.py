"""Deciding whether a signal is news, or the same bad thing arriving again.

This is the stage that decides whether 3am involves one phone call or four
hundred, and it runs before severity and before routing because getting it
wrong poisons both: four hundred duplicate incidents each route correctly
and the on-call engineer still cannot work.

The whole stage is deterministic. No model is consulted, for the same reason
no model assigns severity — "these are the same incident" is a claim somebody
will dispute at the postmortem, and a claim that cannot name its reason ends
the conversation instead of starting it. Every attachment here reports the
fingerprint it matched, the window it matched inside, and the vetoes it
cleared.

The hard part is not matching. It is refusing to match, in the two cases
where a plausible similarity is a lie:

  * Across environments. A staging outage and a production outage of the
    same service look nearly identical to any similarity measure and are
    never the same incident. Collapsing them hides a production failure
    inside a ticket nobody pages for.

  * Across a resolution. A service that failed, recovered, and failed again
    is flapping, and flapping is its own diagnosis. Attaching the second
    failure to the first incident deletes the evidence that it recovered in
    between, which is the only interesting fact in the sequence.

Both are implemented as vetoes rather than as weights, because a weight that
is large enough to always win is a rule written in the wrong notation.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from opspilot.core.observation import Extraction, ObservationKind

__all__ = [
    "Correlation",
    "CorrelationVerdict",
    "Correlator",
    "Fingerprint",
    "OpenIncident",
    "Signal",
    "SymptomClass",
    "classify_symptom",
    "fingerprint_of",
    "normalise_environment",
]


#: How long after the last signal an incident still absorbs new ones.
#: Twenty minutes, not an hour: past that, a "same" signal is more often a
#: recurrence worth its own incident than a late straggler of the old one.
DEFAULT_WINDOW = timedelta(minutes=20)

#: How long after an incident resolves a same-fingerprint signal counts as
#: flapping rather than as an unrelated new incident.
DEFAULT_FLAP_WINDOW = timedelta(hours=2)

#: Signals with one fingerprint inside one window, above which the incident
#: is reported as a storm. Not a different code path — the same attachment,
#: with a flag, because an operator needs to know that the count on screen
#: is four hundred rather than four.
STORM_THRESHOLD = 10


class SymptomClass(StrEnum):
    """A coarse bucket for what is wrong.

    Coarse on purpose. The fingerprint has to be stable across the wording
    of two humans describing one outage, and any bucketing fine enough to
    distinguish "timeouts" from "slow responses" is fine enough to split one
    incident in half. Precision here costs more than it buys.
    """

    UNAVAILABLE = "unavailable"
    """Down, refusing connections, 5xx across the board."""

    DEGRADED = "degraded"
    """Up but slow, timing out, partially failing."""

    ERRORS = "errors"
    """Raised error rate without a clear availability story."""

    DATA = "data"
    """Corruption, loss, inconsistency, replication lag."""

    SECURITY = "security"
    """Unauthorised access, exposure, certificate failure."""

    CAPACITY = "capacity"
    """Disk, memory, quota, connection pool exhaustion."""

    UNKNOWN = "unknown"
    """Nothing matched. Deliberately does not fingerprint-match anything
       else: an unclassified symptom is a bad reason to merge two reports."""


#: Ordered because the first match wins and the order encodes which story
#: dominates when a report contains several. Data and security sit at the
#: top: a message mentioning both data loss and slowness is a data incident
#: whose symptom happens to include slowness, not the reverse.
_SYMPTOM_PATTERNS: tuple[tuple[SymptomClass, re.Pattern[str]], ...] = (
    (
        SymptomClass.DATA,
        re.compile(
            r"\b(data\s+loss|corrupt\w*|inconsisten\w*|replication\s+lag|"
            r"missing\s+(?:rows|records|writes)|lost\s+(?:writes|messages))\b"
        ),
    ),
    (
        SymptomClass.SECURITY,
        re.compile(
            r"\b(unauthoris?z?ed|breach|exposed?|leak\w*|certificate\s+(?:expir|invalid)\w*|"
            r"expired\s+certificate|cve-\d{4}-\d+)\b"
        ),
    ),
    (
        SymptomClass.CAPACITY,
        re.compile(
            r"\b(disk\s+full|out\s+of\s+(?:memory|disk|space)|oom\b|quota\s+exceeded|"
            r"pool\s+exhaust\w*|no\s+space\s+left|throttl\w*)\b"
        ),
    ),
    (
        SymptomClass.UNAVAILABLE,
        re.compile(
            r"\b(down|outage|unavailable|unreachable|connection\s+refused|"
            r"not\s+responding|503|502|crash\w*|restart\s+loop|crashloop\w*)\b"
        ),
    ),
    (
        SymptomClass.DEGRADED,
        re.compile(
            r"\b(slow\w*|latency|timeout\w*|timing\s+out|degrad\w*|"
            r"p9[59]\s|queue\s+(?:backlog|depth)|backlog)\b"
        ),
    ),
    (
        SymptomClass.ERRORS,
        re.compile(r"\b(error\s+rate|errors?\b|failur\w*|500s?\b|exception\w*)\b"),
    ),
)


#: Spellings that mean the same environment. Unknown values are kept as
#: written rather than folded into a default: an environment nobody
#: recognises must not silently become production, and must not silently
#: become not-production either.
_ENVIRONMENT_ALIASES = {
    "prod": "production",
    "production": "production",
    "live": "production",
    "stage": "staging",
    "staging": "staging",
    "dev": "development",
    "development": "development",
    "test": "test",
    "qa": "test",
    "sandbox": "sandbox",
}


def normalise_environment(value: str) -> str:
    cleaned = value.strip().lower()
    return _ENVIRONMENT_ALIASES.get(cleaned, cleaned or "unknown")


def classify_symptom(text: str) -> SymptomClass:
    """Bucket free text into one coarse symptom class.

    First match wins over the ordered pattern list above. Regexes rather
    than embeddings: this has to give the same answer in CI forever, and a
    similarity model that drifts by a version makes yesterday's incidents
    correlate differently from today's.
    """
    haystack = text.lower()
    for symptom, pattern in _SYMPTOM_PATTERNS:
        if pattern.search(haystack):
            return symptom
    return SymptomClass.UNKNOWN


@dataclass(frozen=True, slots=True)
class Signal:
    """One thing that arrived: an alert, a message, an email, a form."""

    signal_id: str
    received_at: datetime
    text: str
    source: str = "unknown"
    labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.received_at.tzinfo is None:
            raise ValueError(
                f"{self.signal_id}: received_at is naive; correlation compares "
                "instants across sources and a local timestamp has no instant"
            )


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """What makes two signals the same bad thing.

    Three fields, and the restraint is the design. Every extra field makes
    the fingerprint more precise and makes an alert storm more likely to
    fragment into a dozen incidents, which is the failure this stage exists
    to prevent. Region is deliberately absent: a multi-region outage is one
    incident.
    """

    service: str
    environment: str
    symptom: SymptomClass

    @property
    def key(self) -> str:
        return f"{self.service}|{self.environment}|{self.symptom.value}"

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.key.encode("utf-8")).hexdigest()[:16]

    @property
    def is_identifiable(self) -> bool:
        """Whether this fingerprint is specific enough to merge on.

        An unknown service or an unknown symptom gives a fingerprint that
        would match every other unidentified signal in the window, which
        would collapse unrelated failures into one incident. Those signals
        get their own incident and a human decides.
        """
        return self.service != "unknown" and self.symptom is not SymptomClass.UNKNOWN

    def as_record(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "environment": self.environment,
            "symptom": self.symptom.value,
            "key": self.key,
            "digest": self.digest,
            "identifiable": self.is_identifiable,
        }


def fingerprint_of(signal: Signal, extraction: Extraction) -> Fingerprint:
    """Build a fingerprint from what was extracted, falling back to labels.

    Labels are consulted only where extraction found nothing. A monitoring
    system's own `service` label is usually right, but it is also the field
    an attacker controls in a forged webhook, so an extracted value read out
    of the human-written body is preferred where both exist.
    """
    service = extraction.value_of(ObservationKind.SERVICE) or signal.labels.get(
        "service", ""
    )
    environment = extraction.value_of(ObservationKind.ENVIRONMENT) or signal.labels.get(
        "environment", ""
    )

    symptom_text = " ".join(
        observation.value
        for observation in extraction.of(ObservationKind.SYMPTOM)
    )
    symptom = classify_symptom(symptom_text or signal.text)

    return Fingerprint(
        service=(service.strip().lower() or "unknown"),
        environment=normalise_environment(environment),
        symptom=symptom,
    )


@dataclass(frozen=True, slots=True)
class OpenIncident:
    """An incident the correlator may attach to, as it currently stands."""

    incident_id: str
    fingerprint: Fingerprint
    opened_at: datetime
    last_signal_at: datetime
    signal_count: int = 1
    resolved_at: datetime | None = None

    @property
    def is_resolved(self) -> bool:
        return self.resolved_at is not None


class CorrelationVerdict(StrEnum):
    NEW = "new"
    """Nothing matched. Open an incident."""

    ATTACH = "attach"
    """Same bad thing, still happening. Add a signal, page nobody again."""

    FLAPPING = "flapping"
    """Same bad thing, after it was declared resolved. A new incident, but
       one that must carry the knowledge that this has just happened — the
       recovery in between is the diagnostic fact, and attaching would
       delete it."""

    UNIDENTIFIABLE = "unidentifiable"
    """Not enough was extracted to safely merge. Its own incident, flagged
       for a human, rather than merged with every other vague report."""


@dataclass(frozen=True, slots=True)
class Correlation:
    """The decision, and everything needed to argue with it."""

    verdict: CorrelationVerdict
    fingerprint: Fingerprint
    incident_id: str | None = None
    reason: str = ""
    vetoes: tuple[str, ...] = ()
    considered: tuple[str, ...] = ()
    """Incident ids examined and passed over, so "why didn't it attach to
       INC-4?" has an answer that is not a shrug."""

    storm: bool = False
    signals_in_window: int = 1

    @property
    def opens_incident(self) -> bool:
        return self.verdict is not CorrelationVerdict.ATTACH

    @property
    def needs_human_review(self) -> bool:
        return self.verdict in (
            CorrelationVerdict.UNIDENTIFIABLE,
            CorrelationVerdict.FLAPPING,
        )

    def as_record(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "incident_id": self.incident_id,
            "fingerprint": self.fingerprint.as_record(),
            "reason": self.reason,
            "vetoes": list(self.vetoes),
            "considered": list(self.considered),
            "storm": self.storm,
            "signals_in_window": self.signals_in_window,
        }


@dataclass(frozen=True, slots=True)
class Correlator:
    """Decides, for one signal, whether an incident already covers it."""

    window: timedelta = DEFAULT_WINDOW
    flap_window: timedelta = DEFAULT_FLAP_WINDOW
    storm_threshold: int = STORM_THRESHOLD

    def __post_init__(self) -> None:
        if self.window <= timedelta(0):
            raise ValueError("the attachment window must be positive")
        if self.storm_threshold < 2:
            raise ValueError("a storm is at least two signals")

    def correlate(
        self,
        signal: Signal,
        extraction: Extraction,
        open_incidents: Iterable[OpenIncident],
    ) -> Correlation:
        fingerprint = fingerprint_of(signal, extraction)
        candidates = list(open_incidents)

        if not fingerprint.is_identifiable:
            return Correlation(
                verdict=CorrelationVerdict.UNIDENTIFIABLE,
                fingerprint=fingerprint,
                reason=(
                    "no service or no recognisable symptom was extracted, so "
                    "any match would be a match against every other vague "
                    "report in the window"
                ),
                considered=tuple(incident.incident_id for incident in candidates),
            )

        matching = [
            incident
            for incident in candidates
            if incident.fingerprint.key == fingerprint.key
        ]
        passed_over = tuple(
            incident.incident_id
            for incident in candidates
            if incident.fingerprint.key != fingerprint.key
        )

        live = self._most_recent(
            incident
            for incident in matching
            if not incident.is_resolved
            and signal.received_at - incident.last_signal_at <= self.window
        )
        if live is not None:
            count = live.signal_count + 1
            return Correlation(
                verdict=CorrelationVerdict.ATTACH,
                fingerprint=fingerprint,
                incident_id=live.incident_id,
                reason=(
                    f"same fingerprint as {live.incident_id}, last signal "
                    f"{self._ago(signal.received_at, live.last_signal_at)} ago, "
                    f"inside the {self._human(self.window)} window"
                ),
                considered=passed_over,
                storm=count >= self.storm_threshold,
                signals_in_window=count,
            )

        recently_resolved = self._most_recent(
            incident
            for incident in matching
            if incident.resolved_at is not None
            and signal.received_at - incident.resolved_at <= self.flap_window
        )
        if recently_resolved is not None:
            # The comprehension above only admits incidents with a resolved_at,
            # but that invariant lives in the filter rather than the type, so
            # it is restated here where a later edit would otherwise break it
            # silently.
            resolved_at = recently_resolved.resolved_at
            assert resolved_at is not None  # noqa: S101
            return Correlation(
                verdict=CorrelationVerdict.FLAPPING,
                fingerprint=fingerprint,
                incident_id=None,
                reason=(
                    f"{recently_resolved.incident_id} had the same fingerprint "
                    f"and was resolved "
                    f"{self._ago(signal.received_at, resolved_at)} "
                    "ago; the recovery in between is the diagnostic fact and "
                    "attaching would delete it"
                ),
                vetoes=("resolved_then_recurred",),
                considered=(*passed_over, recently_resolved.incident_id),
            )

        stale = [
            incident
            for incident in matching
            if not incident.is_resolved
            and signal.received_at - incident.last_signal_at > self.window
        ]
        vetoes = ("outside_window",) if stale else ()
        reason = (
            "same fingerprint as "
            + ", ".join(incident.incident_id for incident in stale)
            + f", but the last signal there is older than the "
            f"{self._human(self.window)} window"
            if stale
            else "no open incident shares this fingerprint"
        )
        return Correlation(
            verdict=CorrelationVerdict.NEW,
            fingerprint=fingerprint,
            reason=reason,
            vetoes=vetoes,
            considered=passed_over
            + tuple(incident.incident_id for incident in stale),
        )

    def collapse(
        self,
        signals: Sequence[tuple[Signal, Extraction]],
        open_incidents: Iterable[OpenIncident] = (),
    ) -> list[Correlation]:
        """Correlate a batch, letting each decision see the ones before it.

        A storm does not arrive one signal per minute with time to persist
        in between; four hundred alerts land in the same second. Correlating
        each against the state as it was at the start of the batch opens
        four hundred incidents, which is the bug this method exists to make
        impossible to write by accident.
        """
        state = {incident.incident_id: incident for incident in open_incidents}
        results: list[Correlation] = []
        minted = 0

        for signal, extraction in signals:
            correlation = self.correlate(signal, extraction, state.values())
            results.append(correlation)

            if correlation.verdict is CorrelationVerdict.ATTACH:
                assert correlation.incident_id is not None  # noqa: S101
                existing = state[correlation.incident_id]
                state[existing.incident_id] = OpenIncident(
                    incident_id=existing.incident_id,
                    fingerprint=existing.fingerprint,
                    opened_at=existing.opened_at,
                    last_signal_at=max(existing.last_signal_at, signal.received_at),
                    signal_count=existing.signal_count + 1,
                    resolved_at=existing.resolved_at,
                )
            else:
                minted += 1
                provisional = f"pending-{minted}"
                state[provisional] = OpenIncident(
                    incident_id=provisional,
                    fingerprint=correlation.fingerprint,
                    opened_at=signal.received_at,
                    last_signal_at=signal.received_at,
                    signal_count=1,
                )

        return results

    @staticmethod
    def _most_recent(
        incidents: Iterable[OpenIncident],
    ) -> OpenIncident | None:
        """The freshest of several matches.

        Several can match when an earlier incident was reopened or when two
        sources raced. Picking the most recent is the only choice that is
        stable under replay; picking "the first found" would depend on the
        store's iteration order.
        """
        best: OpenIncident | None = None
        for incident in incidents:
            if best is None or incident.last_signal_at > best.last_signal_at:
                best = incident
        return best

    @staticmethod
    def _ago(now: datetime, then: datetime) -> str:
        seconds = int((now - then).total_seconds())
        if seconds < 90:
            return f"{seconds}s"
        if seconds < 5400:
            return f"{seconds // 60}m"
        return f"{seconds // 3600}h"

    @staticmethod
    def _human(span: timedelta) -> str:
        minutes = int(span.total_seconds() // 60)
        if minutes < 60:
            return f"{minutes}-minute"
        return f"{minutes // 60}-hour"
