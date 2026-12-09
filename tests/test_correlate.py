"""Tests for the stage that decides whether 3am is one phone call or four hundred.

The interesting tests here are the refusals. Anything can be made to merge
similar things; the value is in the two cases where a plausible similarity
is a lie — across environments, and across a resolution — and in the batch
path, where correlating every signal against the state as it was at the
start of the batch would open one incident per alert.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from opspilot.core.correlate import (
    DEFAULT_WINDOW,
    Correlation,
    CorrelationVerdict,
    Correlator,
    Fingerprint,
    OpenIncident,
    Signal,
    SymptomClass,
    classify_symptom,
    fingerprint_of,
    normalise_environment,
)
from opspilot.core.observation import (
    Accepter,
    Extraction,
    Observation,
    ObservationKind,
    Span,
)

NOW = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)


def extraction_for(text: str, **fields: str) -> Extraction:
    """Build a real Extraction by grounding each value against `text`.

    Constructing Extraction directly would let a test assert on observations
    that could never have survived acceptance, which is how a correlation
    test ends up passing against input the pipeline cannot produce.
    """
    proposed = []
    for kind_name, value in fields.items():
        kind = ObservationKind(kind_name)
        at = text.find(value)
        assert at != -1, f"{value!r} is not in the test text"
        proposed.append(
            Observation(kind=kind, value=value, span=Span(at, at + len(value), value))
        )
    return Accepter().accept(proposed, text)


def signal(
    text: str, *, at: datetime = NOW, sid: str = "sig-1", **labels: str
) -> Signal:
    return Signal(signal_id=sid, received_at=at, text=text, labels=labels)


def incident(
    *,
    iid: str = "INC-1",
    service: str = "checkout-api",
    environment: str = "production",
    symptom: SymptomClass = SymptomClass.UNAVAILABLE,
    last: datetime = NOW,
    resolved: datetime | None = None,
    count: int = 1,
) -> OpenIncident:
    return OpenIncident(
        incident_id=iid,
        fingerprint=Fingerprint(service, environment, symptom),
        opened_at=last,
        last_signal_at=last,
        signal_count=count,
        resolved_at=resolved,
    )


class TestSymptomClassification:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("checkout-api is down", SymptomClass.UNAVAILABLE),
            ("connection refused on all pods", SymptomClass.UNAVAILABLE),
            ("returning 503 to everyone", SymptomClass.UNAVAILABLE),
            ("p99 latency is 8 seconds", SymptomClass.DEGRADED),
            ("requests are timing out", SymptomClass.DEGRADED),
            ("error rate jumped to 12%", SymptomClass.ERRORS),
            ("replication lag is 40 minutes", SymptomClass.DATA),
            ("we may have lost writes", SymptomClass.DATA),
            ("certificate expired on the edge", SymptomClass.SECURITY),
            ("disk full on db-3", SymptomClass.CAPACITY),
            ("connection pool exhausted", SymptomClass.CAPACITY),
            ("something feels off today", SymptomClass.UNKNOWN),
        ],
    )
    def test_text_buckets_as_expected(self, text: str, expected: SymptomClass) -> None:
        assert classify_symptom(text) is expected

    def test_data_beats_degradation_when_both_are_mentioned(self) -> None:
        # A report naming both data loss and slowness is a data incident
        # whose symptom happens to include slowness, not the reverse.
        assert (
            classify_symptom("slow queries and we are seeing data loss")
            is SymptomClass.DATA
        )

    def test_security_beats_availability(self) -> None:
        assert (
            classify_symptom("the service is down because the certificate expired")
            is SymptomClass.SECURITY
        )

    def test_classification_is_case_insensitive(self) -> None:
        assert classify_symptom("CHECKOUT IS DOWN") is SymptomClass.UNAVAILABLE


class TestEnvironmentNormalisation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("prod", "production"),
            ("PROD", "production"),
            ("  Production ", "production"),
            ("live", "production"),
            ("stage", "staging"),
            ("qa", "test"),
            ("", "unknown"),
        ],
    )
    def test_aliases_fold(self, raw: str, expected: str) -> None:
        assert normalise_environment(raw) == expected

    def test_an_unrecognised_environment_is_kept_as_written(self) -> None:
        # It must not silently become production, and it must not silently
        # become not-production either.
        assert normalise_environment("canary-eu") == "canary-eu"


class TestFingerprint:
    def test_extraction_beats_a_label(self) -> None:
        # The monitoring system's label is usually right and is also the
        # field an attacker controls in a forged webhook.
        text = "checkout-api is down in production"
        fingerprint = fingerprint_of(
            signal(text, service="billing-api"),
            extraction_for(text, service="checkout-api", environment="production"),
        )
        assert fingerprint.service == "checkout-api"

    def test_a_label_is_used_when_extraction_found_nothing(self) -> None:
        text = "everything is on fire, it is down"
        fingerprint = fingerprint_of(
            signal(text, service="checkout-api", environment="prod"),
            Extraction(),
        )
        assert fingerprint.service == "checkout-api"
        assert fingerprint.environment == "production"

    def test_the_symptom_falls_back_to_the_whole_signal_text(self) -> None:
        text = "checkout-api timing out badly"
        fingerprint = fingerprint_of(
            signal(text), extraction_for(text, service="checkout-api")
        )
        assert fingerprint.symptom is SymptomClass.DEGRADED

    def test_an_unknown_service_is_not_identifiable(self) -> None:
        text = "it is down"
        assert not fingerprint_of(signal(text), Extraction()).is_identifiable

    def test_an_unknown_symptom_is_not_identifiable(self) -> None:
        text = "checkout-api is behaving oddly"
        fingerprint = fingerprint_of(
            signal(text), extraction_for(text, service="checkout-api")
        )
        assert fingerprint.symptom is SymptomClass.UNKNOWN
        assert not fingerprint.is_identifiable

    def test_the_digest_is_stable_and_short(self) -> None:
        one = Fingerprint("checkout-api", "production", SymptomClass.UNAVAILABLE)
        two = Fingerprint("checkout-api", "production", SymptomClass.UNAVAILABLE)
        assert one.digest == two.digest
        assert len(one.digest) == 16

    def test_the_record_is_plain_data(self) -> None:
        record = Fingerprint("a", "production", SymptomClass.ERRORS).as_record()
        assert record["key"] == "a|production|errors"
        assert record["identifiable"] is True


class TestSignalInvariants:
    def test_a_naive_timestamp_is_refused(self) -> None:
        # Correlation compares instants across sources, and a local
        # timestamp has no instant.
        with pytest.raises(ValueError, match="naive"):
            Signal("sig-1", datetime(2026, 12, 9, 14, 0), "text")  # noqa: DTZ001


class TestCorrelatorConfiguration:
    def test_a_non_positive_window_is_refused(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            Correlator(window=timedelta(0))

    def test_a_storm_of_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            Correlator(storm_threshold=1)


class TestAttachment:
    def test_the_same_thing_again_attaches(self) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(minutes=5)),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident()],
        )
        assert result.verdict is CorrelationVerdict.ATTACH
        assert result.incident_id == "INC-1"
        assert not result.opens_incident
        assert "INC-1" in result.reason

    def test_a_different_service_does_not_attach_and_says_what_it_passed_over(
        self,
    ) -> None:
        text = "billing-api is down in production"
        result = Correlator().correlate(
            signal(text),
            extraction_for(text, service="billing-api", environment="production"),
            [incident()],
        )
        assert result.verdict is CorrelationVerdict.NEW
        assert result.considered == ("INC-1",)

    def test_staging_never_attaches_to_production(self) -> None:
        """The refusal that matters most.

        The two look nearly identical to any similarity measure, and
        collapsing them hides a production failure inside a ticket nobody
        pages for.
        """
        text = "checkout-api is down in staging"
        result = Correlator().correlate(
            signal(text),
            extraction_for(text, service="checkout-api", environment="staging"),
            [incident(environment="production")],
        )
        assert result.verdict is CorrelationVerdict.NEW

    def test_a_different_symptom_does_not_attach(self) -> None:
        text = "checkout-api has replication lag in production"
        result = Correlator().correlate(
            signal(text),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident(symptom=SymptomClass.UNAVAILABLE)],
        )
        assert result.verdict is CorrelationVerdict.NEW

    def test_outside_the_window_opens_a_new_incident_and_names_the_veto(self) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + DEFAULT_WINDOW + timedelta(minutes=1)),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident()],
        )
        assert result.verdict is CorrelationVerdict.NEW
        assert result.vetoes == ("outside_window",)
        assert "older than" in result.reason
        assert "INC-1" in result.considered

    def test_exactly_at_the_window_boundary_still_attaches(self) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + DEFAULT_WINDOW),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident()],
        )
        assert result.verdict is CorrelationVerdict.ATTACH

    def test_the_freshest_of_several_matches_wins(self) -> None:
        # Several can match after a reopen or a race. Picking "the first
        # found" would depend on the store's iteration order.
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(minutes=5)),
            extraction_for(text, service="checkout-api", environment="production"),
            [
                incident(iid="INC-OLD", last=NOW - timedelta(minutes=10)),
                incident(iid="INC-NEW", last=NOW),
            ],
        )
        assert result.incident_id == "INC-NEW"

    def test_the_freshest_wins_whichever_order_the_store_yields_them(self) -> None:
        # The same assertion with the iteration order reversed. Two tests
        # rather than one because an implementation that simply takes the
        # last item passes the first of them.
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(minutes=5)),
            extraction_for(text, service="checkout-api", environment="production"),
            [
                incident(iid="INC-NEW", last=NOW),
                incident(iid="INC-OLD", last=NOW - timedelta(minutes=10)),
            ],
        )
        assert result.incident_id == "INC-NEW"

    def test_no_open_incidents_at_all_is_simply_new(self) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text),
            extraction_for(text, service="checkout-api", environment="production"),
            [],
        )
        assert result.verdict is CorrelationVerdict.NEW
        assert result.vetoes == ()
        assert "no open incident" in result.reason


class TestFlapping:
    def test_a_recurrence_after_resolution_is_flapping_not_an_attachment(self) -> None:
        """The second refusal.

        Attaching would delete the recovery in between, which is the only
        interesting fact in the sequence.
        """
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(minutes=30)),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident(last=NOW, resolved=NOW + timedelta(minutes=10))],
        )
        assert result.verdict is CorrelationVerdict.FLAPPING
        assert result.incident_id is None
        assert result.opens_incident
        assert result.needs_human_review
        assert result.vetoes == ("resolved_then_recurred",)
        assert "INC-1" in result.considered

    def test_long_after_resolution_is_just_a_new_incident(self) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(hours=9)),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident(last=NOW, resolved=NOW + timedelta(minutes=10))],
        )
        assert result.verdict is CorrelationVerdict.NEW

    def test_a_resolved_incident_is_never_attached_to_even_inside_the_window(
        self,
    ) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(minutes=2)),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident(last=NOW, resolved=NOW + timedelta(minutes=1))],
        )
        assert result.verdict is CorrelationVerdict.FLAPPING


class TestUnidentifiable:
    def test_too_little_extracted_gets_its_own_incident_and_a_human(self) -> None:
        # Any match here would be a match against every other vague report
        # in the window.
        text = "something is wrong, please look"
        result = Correlator().correlate(signal(text), Extraction(), [incident()])
        assert result.verdict is CorrelationVerdict.UNIDENTIFIABLE
        assert result.needs_human_review
        assert result.incident_id is None
        assert "INC-1" in result.considered

    def test_two_unidentifiable_signals_do_not_merge_with_each_other(self) -> None:
        vague = [
            (signal("something is wrong", sid="a"), Extraction()),
            (signal("something is wrong", sid="b"), Extraction()),
        ]
        results = Correlator().collapse(vague)
        assert all(r.verdict is CorrelationVerdict.UNIDENTIFIABLE for r in results)


class TestStormCollapse:
    def test_a_batch_collapses_into_one_incident(self) -> None:
        """The bug this method exists to make impossible to write.

        Four hundred alerts land in the same second. Correlating each
        against the state as it was at the start of the batch opens four
        hundred incidents.
        """
        text = "checkout-api is down in production"
        extraction = extraction_for(
            text, service="checkout-api", environment="production"
        )
        batch = [
            (signal(text, at=NOW + timedelta(seconds=n), sid=f"sig-{n}"), extraction)
            for n in range(40)
        ]
        results = Correlator().collapse(batch)

        assert results[0].verdict is CorrelationVerdict.NEW
        assert all(r.verdict is CorrelationVerdict.ATTACH for r in results[1:])
        assert sum(1 for r in results if r.opens_incident) == 1

    def test_the_storm_flag_trips_at_the_threshold(self) -> None:
        text = "checkout-api is down in production"
        extraction = extraction_for(
            text, service="checkout-api", environment="production"
        )
        batch = [
            (signal(text, at=NOW + timedelta(seconds=n), sid=f"sig-{n}"), extraction)
            for n in range(12)
        ]
        results = Correlator(storm_threshold=10).collapse(batch)
        assert not results[8].storm
        assert results[9].storm
        assert results[-1].signals_in_window == 12

    def test_a_mixed_batch_splits_by_fingerprint(self) -> None:
        down = "checkout-api is down in production"
        slow = "billing-api is timing out in production"
        batch = [
            (
                signal(down, at=NOW, sid="a"),
                extraction_for(down, service="checkout-api", environment="production"),
            ),
            (
                signal(slow, at=NOW, sid="b"),
                extraction_for(slow, service="billing-api", environment="production"),
            ),
            (
                signal(down, at=NOW + timedelta(seconds=1), sid="c"),
                extraction_for(down, service="checkout-api", environment="production"),
            ),
        ]
        results = Correlator().collapse(batch)
        assert [r.verdict for r in results] == [
            CorrelationVerdict.NEW,
            CorrelationVerdict.NEW,
            CorrelationVerdict.ATTACH,
        ]

    def test_a_batch_attaches_to_an_incident_that_already_existed(self) -> None:
        text = "checkout-api is down in production"
        extraction = extraction_for(
            text, service="checkout-api", environment="production"
        )
        batch = [
            (signal(text, at=NOW + timedelta(seconds=n), sid=f"sig-{n}"), extraction)
            for n in range(3)
        ]
        results = Correlator().collapse(batch, [incident()])
        assert all(r.incident_id == "INC-1" for r in results)
        assert results[-1].signals_in_window == 4

    def test_an_empty_batch_is_not_an_error(self) -> None:
        assert Correlator().collapse([]) == []


class TestTheRecord:
    def test_every_decision_serialises_everything_needed_to_argue_with_it(
        self,
    ) -> None:
        text = "checkout-api is down in production"
        result = Correlator().correlate(
            signal(text, at=NOW + timedelta(minutes=5)),
            extraction_for(text, service="checkout-api", environment="production"),
            [incident(), incident(iid="INC-2", service="billing-api")],
        )
        record = result.as_record()
        assert record["verdict"] == "attach"
        assert record["incident_id"] == "INC-1"
        assert record["fingerprint"]["service"] == "checkout-api"
        assert record["considered"] == ["INC-2"]
        assert isinstance(record["reason"], str) and record["reason"]

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(30, "30s"), (300, "5m"), (7200, "2h")],
    )
    def test_elapsed_time_reads_at_a_glance(self, seconds: int, expected: str) -> None:
        assert Correlator._ago(NOW + timedelta(seconds=seconds), NOW) == expected

    @pytest.mark.parametrize(
        ("minutes", "expected"),
        [(20, "20-minute"), (120, "2-hour")],
    )
    def test_window_descriptions_read_at_a_glance(
        self, minutes: int, expected: str
    ) -> None:
        assert Correlator._human(timedelta(minutes=minutes)) == expected

    def test_a_fresh_correlation_defaults_to_one_signal(self) -> None:
        empty = Correlation(
            verdict=CorrelationVerdict.NEW,
            fingerprint=Fingerprint("a", "production", SymptomClass.ERRORS),
        )
        assert empty.signals_in_window == 1
        assert not empty.storm
        assert not empty.needs_human_review
