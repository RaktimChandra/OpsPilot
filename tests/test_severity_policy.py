"""The severity matrix and the routing rules: deterministic, explained, arguable."""

from __future__ import annotations

import pytest

from opspilot.core.correlate import CorrelationVerdict, Fingerprint, SymptomClass
from opspilot.core.observation import Extraction, Observation, ObservationKind, Span
from opspilot.core.policy import Policy, Rule
from opspilot.core.severity import Impact, Severity, assess, impact_of, parse_percent


def obs(kind: ObservationKind, value: str, confidence: float = 0.9) -> Observation:
    return Observation(kind, value, Span(0, len(value), value), confidence)


def ex(*observations: Observation) -> Extraction:
    return Extraction(observations=observations)


def names(assessment: object) -> list[str]:
    return [f.name for f in assessment.factors]  # type: ignore[attr-defined]


class TestSeverity:
    def test_data_at_risk_dominates_in_production(self) -> None:
        result = assess(
            ex(obs(ObservationKind.DATA_AT_RISK, "yes")),
            SymptomClass.DEGRADED,
            "production",
        )
        assert result.severity is Severity.SEV1
        assert names(result) == ["data_at_risk"]

    def test_data_at_risk_outside_production_is_sev3(self) -> None:
        result = assess(
            ex(obs(ObservationKind.DATA_AT_RISK, "yes")), SymptomClass.DATA, "staging"
        )
        assert result.severity is Severity.SEV3

    def test_high_impact_customer_facing_is_sev1(self) -> None:
        result = assess(
            ex(
                obs(ObservationKind.USER_IMPACT, "all users"),
                obs(ObservationKind.CUSTOMER_FACING, "yes"),
            ),
            SymptomClass.UNAVAILABLE,
            "production",
        )
        assert result.severity is Severity.SEV1

    def test_workaround_lowers_one_level(self) -> None:
        base = ex(obs(ObservationKind.ERROR_RATE, "error rate 30%"))
        with_workaround = ex(
            *base.observations, obs(ObservationKind.WORKAROUND, "failover active")
        )
        assert assess(base, SymptomClass.ERRORS, "production").severity is Severity.SEV2
        assert (
            assess(with_workaround, SymptomClass.ERRORS, "production").severity
            is Severity.SEV3
        )

    def test_non_production_is_capped(self) -> None:
        result = assess(
            ex(obs(ObservationKind.USER_IMPACT, "all users")),
            SymptomClass.UNAVAILABLE,
            "staging",
        )
        assert result.severity is Severity.SEV4
        assert "non_production_cap" in names(result)

    def test_unknown_environment_is_not_capped_and_says_so(self) -> None:
        result = assess(
            ex(obs(ObservationKind.USER_IMPACT, "all users")),
            SymptomClass.ERRORS,
            "moon",
        )
        assert result.production is None
        assert result.severity is Severity.SEV2
        assert "environment_unrecognised" in names(result)

    def test_weak_evidence_does_not_raise_severity(self) -> None:
        weak = ex(obs(ObservationKind.USER_IMPACT, "all users", confidence=0.3))
        assert assess(weak, SymptomClass.ERRORS, "production").severity is Severity.SEV4

    def test_security_floor(self) -> None:
        assert (
            assess(ex(), SymptomClass.SECURITY, "production").severity is Severity.SEV2
        )

    def test_unavailable_floor_raises_unknown_impact(self) -> None:
        result = assess(ex(), SymptomClass.UNAVAILABLE, "production")
        assert result.impact is Impact.MEDIUM and result.severity is Severity.SEV3

    @pytest.mark.parametrize(
        ("text", "impact"),
        [
            ("error rate 40%", Impact.HIGH),
            ("7% of requests", Impact.MEDIUM),
            ("0.5% errors", Impact.LOW),
            ("2,000 customers", Impact.HIGH),
            ("120 users", Impact.MEDIUM),
            ("a few users", Impact.LOW),
            ("everyone", Impact.HIGH),
            ("it is weird", Impact.UNKNOWN),
        ],
    )
    def test_impact_parsing(self, text: str, impact: Impact) -> None:
        assert impact_of((obs(ObservationKind.USER_IMPACT, text),)) is impact

    def test_parse_percent_takes_the_largest(self) -> None:
        assert parse_percent("3% then 41%") == 41.0
        assert parse_percent("none") is None

    def test_rank_bounds(self) -> None:
        assert Severity.from_rank(0) is Severity.SEV1
        assert Severity.from_rank(9) is Severity.SEV4


FP_PROD = Fingerprint("checkout-api", "production", SymptomClass.UNAVAILABLE)


class TestPolicy:
    def test_sev1_pages_owner_and_incident_command(self) -> None:
        decision = Policy().decide(
            severity=Severity.SEV1, fingerprint=FP_PROD, verdict=CorrelationVerdict.NEW
        )
        assert decision.rule.name == "sev1_pages_owner_and_incident_command"
        assert decision.page_teams == ("payments", "incident-command")

    def test_non_production_never_pages_even_at_sev1(self) -> None:
        staging = Fingerprint("checkout-api", "staging", SymptomClass.UNAVAILABLE)
        decision = Policy().decide(
            severity=Severity.SEV1, fingerprint=staging, verdict=CorrelationVerdict.NEW
        )
        assert not decision.pages and decision.rule.name == "non_production_never_pages"

    def test_unowned_service_routes_to_triage(self) -> None:
        unowned = Fingerprint("mystery-svc", "production", SymptomClass.ERRORS)
        decision = Policy().decide(
            severity=Severity.SEV2, fingerprint=unowned, verdict=CorrelationVerdict.NEW
        )
        assert decision.team == "triage" and decision.page_teams == ("triage",)

    def test_unidentifiable_never_pages(self) -> None:
        decision = Policy().decide(
            severity=Severity.SEV1,
            fingerprint=FP_PROD,
            verdict=CorrelationVerdict.UNIDENTIFIABLE,
        )
        assert not decision.pages and decision.ticket_queue == "triage"

    def test_a_policy_without_a_catch_all_is_refused(self) -> None:
        with pytest.raises(ValueError, match="last rule"):
            Policy(
                rules=(Rule("only_sev1", "x", severities=frozenset({Severity.SEV1})),)
            )

    def test_duplicate_rule_names_are_refused(self) -> None:
        with pytest.raises(ValueError, match="unique"):
            Policy(rules=(Rule("a", "x"), Rule("a", "y")))

    def test_empty_policy_is_refused(self) -> None:
        with pytest.raises(ValueError):
            Policy(rules=())
