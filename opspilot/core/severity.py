"""Severity from typed facts, by a matrix a human can read and argue with.

No model is consulted here. Severity decides who is woken up, and a decision
of that weight has to be reproducible and contestable: a team paged at 3am
for a staging blip must be able to read the exact factor that did it and
change it. Every step below appends a `Factor` naming the evidence it used,
so the assessment carries its own explanation.

The matrix, in order of precedence:

  1. **Data at risk** dominates. Production data loss or exposure is SEV1
     regardless of how many users noticed.
  2. **Impact** sets the base: how many users, how bad the error rate, whether
     the service is unavailable rather than slow.
  3. **Customer-facing** raises one level for medium and high impact.
  4. **A stated workaround** lowers one level — never for data at risk.
  5. **Non-production** caps the result. A staging fire is real work, not a
     page.

Only *strong* observations move the result (grounded and asserted with
confidence ≥ 0.5). An ambiguous citation at low confidence is evidence for a
human to read, not a reason to wake one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from opspilot.core.correlate import SymptomClass
from opspilot.core.observation import Extraction, Observation, ObservationKind

__all__ = [
    "Factor",
    "Impact",
    "Severity",
    "SeverityAssessment",
    "assess",
    "impact_of",
    "parse_percent",
]


class Severity(StrEnum):
    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    SEV4 = "SEV4"

    @property
    def rank(self) -> int:
        """1 is worst. Arithmetic on the rank is how levels move."""
        return int(self.value[-1])

    @classmethod
    def from_rank(cls, rank: int) -> Severity:
        return cls(f"SEV{min(4, max(1, rank))}")


class Impact(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


_NON_PRODUCTION = frozenset({"staging", "development", "test", "sandbox"})

_HIGH_PHRASES = re.compile(
    r"\b(all|every|entire|everyone|global(?:ly)?|100\s?%|nobody can|no one can|"
    r"none of the|completely)\b"
)
_LOW_PHRASES = re.compile(
    r"\b(a few|one customer|single (?:user|customer)|some users|handful|"
    r"isolated|internal only|one user)\b"
)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_COUNT = re.compile(r"\b(\d[\d,]*)\s+(?:users|customers|accounts|merchants|requests)\b")

#: Error rates at or above these are high and medium impact respectively.
HIGH_RATE = 25.0
MEDIUM_RATE = 5.0
#: Affected-user counts at or above these.
HIGH_COUNT = 1000
MEDIUM_COUNT = 50


def parse_percent(text: str) -> float | None:
    """The largest percentage quoted in the text, or None."""
    found = [float(value) for value in _PERCENT.findall(text)]
    return max(found) if found else None


def _impact_from_text(text: str) -> Impact:
    lowered = text.lower()
    percent = parse_percent(lowered)
    if percent is not None:
        if percent >= HIGH_RATE:
            return Impact.HIGH
        if percent >= MEDIUM_RATE:
            return Impact.MEDIUM
        return Impact.LOW
    counts = [int(value.replace(",", "")) for value in _COUNT.findall(lowered)]
    if counts:
        biggest = max(counts)
        if biggest >= HIGH_COUNT:
            return Impact.HIGH
        if biggest >= MEDIUM_COUNT:
            return Impact.MEDIUM
        return Impact.LOW
    if _HIGH_PHRASES.search(lowered):
        return Impact.HIGH
    if _LOW_PHRASES.search(lowered):
        return Impact.LOW
    return Impact.UNKNOWN


_IMPACT_ORDER = {Impact.UNKNOWN: 0, Impact.LOW: 1, Impact.MEDIUM: 2, Impact.HIGH: 3}


def impact_of(observations: tuple[Observation, ...]) -> Impact:
    """The worst impact any strong observation supports."""
    best = Impact.UNKNOWN
    for observation in observations:
        if not observation.is_strong:
            continue
        candidate = _impact_from_text(observation.value)
        if _IMPACT_ORDER[candidate] > _IMPACT_ORDER[best]:
            best = candidate
    return best


@dataclass(frozen=True, slots=True)
class Factor:
    """One step of the matrix and the evidence it stood on."""

    name: str
    effect: str
    evidence: str = ""

    def as_record(self) -> dict[str, str]:
        return {"name": self.name, "effect": self.effect, "evidence": self.evidence}


@dataclass(frozen=True, slots=True)
class SeverityAssessment:
    severity: Severity
    impact: Impact
    production: bool | None
    """None when the environment was not recognised. Severity is then not
       capped, because an unrecognised environment must not silently become
       not-production, and the factor list says so."""

    factors: tuple[Factor, ...]

    def as_record(self) -> dict[str, Any]:
        return {
            "severity": self.severity.value,
            "impact": self.impact.value,
            "production": self.production,
            "factors": [factor.as_record() for factor in self.factors],
        }


def _strong(extraction: Extraction, kind: ObservationKind) -> Observation | None:
    found = extraction.first(kind)
    return found if found is not None and found.is_strong else None


def _yes(observation: Observation | None) -> bool:
    return observation is not None and observation.value.strip().lower() == "yes"


def assess(
    extraction: Extraction, symptom: SymptomClass, environment: str
) -> SeverityAssessment:
    """Run the matrix. Pure; the same inputs give the same assessment forever."""
    factors: list[Factor] = []

    production: bool | None
    if environment == "production":
        production = True
    elif environment in _NON_PRODUCTION:
        production = False
    else:
        production = None
        factors.append(
            Factor(
                "environment_unrecognised",
                "no cap applied",
                f"environment {environment!r} is not a known environment",
            )
        )

    data_risk = _strong(extraction, ObservationKind.DATA_AT_RISK)
    if _yes(data_risk) or symptom is SymptomClass.DATA:
        evidence = data_risk.span.quote if data_risk else f"symptom class {symptom}"
        if production is False:
            factors.append(Factor("data_at_risk_non_production", "SEV3", evidence))
            return SeverityAssessment(
                Severity.SEV3, Impact.HIGH, production, tuple(factors)
            )
        factors.append(Factor("data_at_risk", "SEV1", evidence))
        return SeverityAssessment(
            Severity.SEV1, Impact.HIGH, production, tuple(factors)
        )

    impact_obs = extraction.of(ObservationKind.USER_IMPACT) + extraction.of(
        ObservationKind.ERROR_RATE
    )
    impact = impact_of(impact_obs)
    if impact is not Impact.UNKNOWN:
        strongest = next(
            (
                o.span.quote
                for o in impact_obs
                if o.is_strong and _impact_from_text(o.value) is impact
            ),
            "",
        )
        factors.append(Factor("impact", impact.value, strongest))
    if symptom is SymptomClass.UNAVAILABLE and _IMPACT_ORDER[impact] < 2:
        impact = Impact.MEDIUM
        factors.append(
            Factor(
                "unavailable_floor", "impact raised to medium", "symptom: unavailable"
            )
        )

    base = {Impact.HIGH: 2, Impact.MEDIUM: 3, Impact.LOW: 4, Impact.UNKNOWN: 4}[impact]
    factors.append(Factor("base", f"SEV{base}", f"impact {impact.value}"))
    rank = base

    customer = _strong(extraction, ObservationKind.CUSTOMER_FACING)
    if _yes(customer) and impact in (Impact.HIGH, Impact.MEDIUM):
        rank -= 1
        factors.append(
            Factor(
                "customer_facing",
                f"raised to SEV{rank}",
                customer.span.quote if customer else "",
            )
        )

    if symptom is SymptomClass.SECURITY and rank > 2:
        rank = 2
        factors.append(Factor("security_floor", "raised to SEV2", "symptom: security"))

    workaround = _strong(extraction, ObservationKind.WORKAROUND)
    if workaround is not None and rank < 4 and symptom is not SymptomClass.SECURITY:
        rank += 1
        factors.append(
            Factor("workaround", f"lowered to SEV{rank}", workaround.span.quote)
        )

    if production is False and rank < 4:
        rank = 4
        factors.append(
            Factor("non_production_cap", "capped at SEV4", f"environment {environment}")
        )

    return SeverityAssessment(
        Severity.from_rank(rank), impact, production, tuple(factors)
    )
