"""Typed facts read out of untrusted text, each one pointing at where it came from.

This module is the boundary between "a language model said something" and
"the system believes something". Everything downstream consumes
`Observation` records and never the original text, which is what makes an
instruction buried in an alert body structurally unable to reach the action
layer: there is no field on this type for it to travel in.

The second job here is grounding. A model asked to extract facts from a page
of text will, some of the time, produce a fact that is not in the text. The
defence is not a better prompt. It is that every observation carries the
characters it was read from, and an observation whose quote cannot be found
in the source is dropped before anything sees it.

Offsets are not trusted either. A model cannot count characters reliably, so
an observation whose quote is right and whose offsets are wrong is repaired
rather than discarded — and counted separately, because a sudden rise in
repairs is a signal about the extractor even when the output is still usable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

__all__ = [
    "VALUE_PATTERNS",
    "Accepter",
    "Extraction",
    "Grounding",
    "Observation",
    "ObservationKind",
    "Span",
    "canonical_whitespace",
    "verify",
]


class ObservationKind(StrEnum):
    """The closed vocabulary of things that can be read out of a signal.

    Closed on purpose. An open vocabulary — "extract any key facts" — makes
    the downstream policy impossible to write, because a rule cannot match on
    a field whose name the model invented thirty seconds ago. Adding a kind is
    a deliberate change with a matching severity or policy rule behind it.
    """

    SERVICE = "service"
    """The system that is unhealthy. Routing depends on this one more than
       on any other, which is why it has the strictest value pattern."""

    ENVIRONMENT = "environment"
    """production / staging / development. A staging outage that pages a
       production on-call is the single most common triage complaint."""

    SYMPTOM = "symptom"
    """What is observably wrong, in the reporter's words."""

    USER_IMPACT = "user_impact"
    """Who is affected and how many. Feeds the severity matrix."""

    ERROR_RATE = "error_rate"
    """A measured rate, as quoted. Kept as text; parsing happens in severity."""

    DATA_AT_RISK = "data_at_risk"
    """Any claim that data may be lost, corrupted or exposed. This one
       dominates the severity matrix, so it is extracted on its own rather
       than left inside a free-text symptom."""

    CUSTOMER_FACING = "customer_facing"
    """Whether an external customer can see it."""

    WORKAROUND = "workaround"
    """A stated mitigation. Its presence lowers severity; its absence does
       not raise severity, because absence of evidence is not evidence."""

    REGION = "region"
    """Affected region or availability zone."""

    STARTED_AT = "started_at"
    """When it began, as quoted. Parsed later, never here."""

    SUSPECTED_CAUSE = "suspected_cause"
    """What the reporter thinks caused it. Recorded, never trusted — this is
       the field most likely to be wrong, and it never reaches the policy."""

    DEPLOY_REFERENCE = "deploy_reference"
    """A release, build or change id mentioned in the text."""

    RUNBOOK_REFERENCE = "runbook_reference"
    """A runbook or document the reporter pointed at."""

    REPORTER = "reporter"
    """Who raised it."""


#: Kinds whose value must match a shape before the observation is accepted.
#: A service name with a space in it is a sentence the model mislabelled, and
#: letting it through means a routing rule silently never matches.
VALUE_PATTERNS: dict[ObservationKind, re.Pattern[str]] = {
    ObservationKind.SERVICE: re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$"),
    ObservationKind.ENVIRONMENT: re.compile(
        r"^(production|prod|staging|stage|development|dev|test|qa|sandbox)$"
    ),
    ObservationKind.CUSTOMER_FACING: re.compile(r"^(yes|no|unknown)$"),
    ObservationKind.DATA_AT_RISK: re.compile(r"^(yes|no|unknown)$"),
}


class Grounding(StrEnum):
    """How well an observation's quote matched the source it claims to be from."""

    VERBATIM = "verbatim"
    """The quote sits at exactly the offsets given. The good case."""

    REPAIRED = "repaired"
    """The quote is in the source but not at the stated offsets. Accepted
       with corrected offsets, because a model cannot count characters and
       penalising it for that would discard correct facts."""

    AMBIGUOUS = "ambiguous"
    """The quote appears more than once and the offsets matched none of
       them. Accepted at the first occurrence and flagged, since a citation
       that could point anywhere is weaker evidence than one that cannot."""

    UNGROUNDED = "ungrounded"
    """The quote is not in the source. Dropped. This is the hallucination
       case and it is the number the benchmark watches."""


@dataclass(frozen=True, slots=True)
class Span:
    """A claim about where in the source text something was read.

    `quote` is authoritative and `start`/`end` are a hint, which is the
    opposite of how a span type is usually written. That inversion is the
    whole point: the model is reliable about what it read and unreliable
    about where, so the field it is good at is the one that is trusted.
    """

    start: int
    end: int
    quote: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < 0:
            raise ValueError(f"negative offsets: {self.start}..{self.end}")
        if self.end < self.start:
            raise ValueError(f"inverted span: {self.start}..{self.end}")
        if not self.quote:
            raise ValueError("a span with no quote cites nothing")

    @property
    def length(self) -> int:
        return self.end - self.start

    def slice_of(self, source: str) -> str:
        return source[self.start : self.end]


def canonical_whitespace(text: str) -> str:
    """Collapse runs of whitespace and normalise unicode forms.

    Models reflow text. A quote that differs from the source only in a line
    break or a non-breaking space is the same quote, and treating it as a
    hallucination would make the grounding rate measure the model's
    formatting rather than its honesty.
    """
    normalised = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalised).strip()


def _occurrences(needle: str, haystack: str) -> list[int]:
    """Every start offset of `needle` in `haystack`, non-overlapping."""
    found: list[int] = []
    at = haystack.find(needle)
    while at != -1:
        found.append(at)
        at = haystack.find(needle, at + 1)
    return found


def _locate_loosely(quote: str, source: str) -> list[int]:
    """Find a quote in a source whose whitespace may differ.

    Builds a map from each character of the whitespace-collapsed source back
    to its offset in the original, then searches the collapsed form. Returns
    offsets into the *original* source, so a caller never has to know this
    happened.
    """
    collapsed_chars: list[str] = []
    origin: list[int] = []
    previous_was_space = False
    for index, char in enumerate(unicodedata.normalize("NFKC", source)):
        if char.isspace():
            if previous_was_space or not collapsed_chars:
                continue
            collapsed_chars.append(" ")
            origin.append(index)
            previous_was_space = True
        else:
            collapsed_chars.append(char)
            origin.append(index)
            previous_was_space = False

    collapsed = "".join(collapsed_chars).strip()
    # `.strip()` can only remove a single trailing space given the loop above,
    # so the origin map stays aligned for every index the search can return.
    needle = canonical_whitespace(quote)
    if not needle or not collapsed:
        return []

    starts = _occurrences(needle, collapsed)
    return [origin[start] for start in starts if start < len(origin)]


def verify(span: Span, source: str) -> tuple[Grounding, Span]:
    """Check a span against the text it claims to come from.

    Returns the grounding verdict and the span to use — repaired where the
    quote was found somewhere other than the offsets given.
    """
    if span.slice_of(source) == span.quote:
        return Grounding.VERBATIM, span

    exact = _occurrences(span.quote, source)
    if len(exact) == 1:
        start = exact[0]
        return Grounding.REPAIRED, replace(
            span, start=start, end=start + len(span.quote)
        )
    if len(exact) > 1:
        start = exact[0]
        return Grounding.AMBIGUOUS, replace(
            span, start=start, end=start + len(span.quote)
        )

    # Nothing exact. The quote may still be present with different
    # whitespace, which is a formatting difference rather than a fabrication.
    loose = _locate_loosely(span.quote, source)
    if loose:
        start = loose[0]
        # The end is approximated from the original quote's length; it can
        # run past the true end when the source had more whitespace, so it is
        # clamped. The quote, not the offsets, is what downstream reads.
        end = min(len(source), start + max(len(span.quote), 1))
        grounding = Grounding.REPAIRED if len(loose) == 1 else Grounding.AMBIGUOUS
        return grounding, replace(span, start=start, end=end)

    return Grounding.UNGROUNDED, span


@dataclass(frozen=True, slots=True)
class Observation:
    """One typed fact, and the characters it was read from."""

    kind: ObservationKind
    value: str
    span: Span
    confidence: float = 1.0
    grounding: Grounding = Grounding.VERBATIM
    source_id: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence out of range: {self.confidence}")
        if not self.value.strip():
            raise ValueError(f"{self.kind.value} observation has an empty value")

    @property
    def is_grounded(self) -> bool:
        return self.grounding is not Grounding.UNGROUNDED

    @property
    def is_strong(self) -> bool:
        """Grounded verbatim or repaired, and confidently asserted.

        The severity matrix uses this rather than raw presence: an ambiguous
        citation at 0.4 confidence should not by itself raise an incident to
        the tier that wakes somebody up.
        """
        return (
            self.grounding in (Grounding.VERBATIM, Grounding.REPAIRED)
            and self.confidence >= 0.5
        )

    def as_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "value": self.value,
            "start": self.span.start,
            "end": self.span.end,
            "quote": self.span.quote,
            "confidence": round(self.confidence, 4),
            "grounding": self.grounding.value,
            "source_id": self.source_id,
        }


@dataclass(frozen=True, slots=True)
class Extraction:
    """What came back from one extraction, accepted and rejected alike.

    The rejects are kept rather than discarded. A run where the model
    produced twelve facts and eight were ungrounded is a different event from
    a run where it produced four, and a pipeline that only reports what it
    accepted cannot tell the two apart.
    """

    observations: tuple[Observation, ...] = ()
    rejected: tuple[Observation, ...] = ()
    source_id: str = ""
    source_length: int = 0

    @property
    def grounding_rate(self) -> float:
        """Share of proposed observations that could be pointed at.

        One, by definition, when the model proposed nothing — vacuously
        perfect. Callers that care about an empty extraction check
        `proposed` rather than reading a rate of 1.0 as success.
        """
        proposed = self.proposed
        if proposed == 0:
            return 1.0
        return len(self.observations) / proposed

    @property
    def proposed(self) -> int:
        return len(self.observations) + len(self.rejected)

    @property
    def repair_rate(self) -> float:
        """Share of accepted observations whose offsets had to be fixed."""
        if not self.observations:
            return 0.0
        repaired = sum(
            1
            for observation in self.observations
            if observation.grounding is not Grounding.VERBATIM
        )
        return repaired / len(self.observations)

    def of(self, kind: ObservationKind) -> tuple[Observation, ...]:
        return tuple(o for o in self.observations if o.kind is kind)

    def first(self, kind: ObservationKind) -> Observation | None:
        """The most confident observation of a kind, or None.

        Most confident rather than first seen: the order a model emits
        fields in carries no information, and picking the first would make
        the pipeline's output depend on it.
        """
        candidates = self.of(kind)
        if not candidates:
            return None
        return max(candidates, key=lambda o: (o.confidence, -o.span.start))

    def value_of(self, kind: ObservationKind, default: str = "") -> str:
        found = self.first(kind)
        return found.value if found else default

    def counts(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for observation in self.observations:
            tally[observation.kind.value] = tally.get(observation.kind.value, 0) + 1
        return tally

    def as_record(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_length": self.source_length,
            "proposed": self.proposed,
            "accepted": len(self.observations),
            "rejected": len(self.rejected),
            "grounding_rate": round(self.grounding_rate, 4),
            "repair_rate": round(self.repair_rate, 4),
            "observations": [o.as_record() for o in self.observations],
            "rejected_observations": [o.as_record() for o in self.rejected],
        }


@dataclass
class Accepter:
    """Turns proposed observations into an `Extraction` against one source.

    A class rather than a function because the policy it applies — whether
    ambiguous citations are kept, how strict the value patterns are — is
    configuration a deployment may want to change, and threading four
    keyword arguments through every call site is how a default ends up
    duplicated in six places.
    """

    keep_ambiguous: bool = True
    """Whether a quote that appears several times is still usable evidence.
       Default true: it is weaker, not absent, and `is_strong` already
       discounts it where that matters."""

    enforce_patterns: bool = True
    """Whether a value that fails its kind's shape is rejected."""

    min_confidence: float = 0.0
    """Observations below this are rejected outright."""

    patterns: dict[ObservationKind, re.Pattern[str]] = field(
        default_factory=lambda: dict(VALUE_PATTERNS)
    )

    def accept(
        self,
        proposed: list[Observation],
        source: str,
        *,
        source_id: str = "",
    ) -> Extraction:
        kept: list[Observation] = []
        dropped: list[Observation] = []

        for observation in proposed:
            grounding, span = verify(observation.span, source)
            checked = replace(
                observation, span=span, grounding=grounding, source_id=source_id
            )

            if grounding is Grounding.UNGROUNDED:
                dropped.append(checked)
                continue
            if grounding is Grounding.AMBIGUOUS and not self.keep_ambiguous:
                dropped.append(checked)
                continue
            if checked.confidence < self.min_confidence:
                dropped.append(checked)
                continue
            if self.enforce_patterns and not self._matches_pattern(checked):
                dropped.append(checked)
                continue

            kept.append(checked)

        return Extraction(
            observations=tuple(kept),
            rejected=tuple(dropped),
            source_id=source_id,
            source_length=len(source),
        )

    def _matches_pattern(self, observation: Observation) -> bool:
        pattern = self.patterns.get(observation.kind)
        if pattern is None:
            return True
        return bool(pattern.match(observation.value.strip().lower()))
