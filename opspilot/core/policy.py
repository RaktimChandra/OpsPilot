"""Who owns it, who hears about it, and how loudly — as rules, not judgement.

Routing is where an ops agent earns trust or loses it, and the loss is
asymmetric: one wrong 3am page costs more goodwill than a hundred correct
tickets earn. So routing is a list of rules evaluated in order, the first
match wins, and the name of the rule that matched is recorded on every
decision. A team that was paged wrongly is shown a rule, and a rule can be
changed in a pull request; "the agent decided" cannot.

Rules are plain data. A deployment loads its own from configuration, diffs
them in review and shows them to the teams they route to. Nothing in this
module consults a model, reads the signal text, or knows what an LLM is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from opspilot.core.correlate import CorrelationVerdict, Fingerprint, SymptomClass
from opspilot.core.severity import Severity

__all__ = [
    "DEFAULT_OWNERSHIP",
    "DEFAULT_RULES",
    "TRIAGE_TEAM",
    "Policy",
    "PolicyDecision",
    "Rule",
]

#: Where anything nobody owns lands. A named human queue, never a void.
TRIAGE_TEAM = "triage"


@dataclass(frozen=True, slots=True)
class Rule:
    """A condition over typed facts and what to do when it holds.

    Every condition field is a set; `None` means "any". Conditions are ANDed.
    That is the entire language. A rule language rich enough to express
    anything is one nobody can review, and these rules are read by the teams
    they page.
    """

    name: str
    describe: str
    severities: frozenset[Severity] | None = None
    environments: frozenset[str] | None = None
    symptoms: frozenset[SymptomClass] | None = None
    verdicts: frozenset[CorrelationVerdict] | None = None
    owned: bool | None = None
    """True: only services with an owner. False: only unowned services."""

    # -- outcome -----------------------------------------------------------
    page_owner: bool = False
    also_page: tuple[str, ...] = ()
    notify_channel: str = "#ops"
    open_ticket: bool = True
    ticket_queue: str | None = None
    """None means the owning team's queue."""

    def matches(
        self,
        *,
        severity: Severity,
        fingerprint: Fingerprint,
        verdict: CorrelationVerdict,
        owned: bool,
    ) -> bool:
        return (
            (self.severities is None or severity in self.severities)
            and (
                self.environments is None
                or fingerprint.environment in self.environments
            )
            and (self.symptoms is None or fingerprint.symptom in self.symptoms)
            and (self.verdicts is None or verdict in self.verdicts)
            and (self.owned is None or self.owned == owned)
        )

    def as_record(self) -> dict[str, Any]:
        return {"name": self.name, "describe": self.describe}


_NON_PROD = frozenset({"staging", "development", "test", "sandbox"})

DEFAULT_RULES: tuple[Rule, ...] = (
    Rule(
        name="unidentifiable_to_human_triage",
        describe="Nothing identifiable was extracted: a human reads it; no page.",
        verdicts=frozenset({CorrelationVerdict.UNIDENTIFIABLE}),
        notify_channel="#triage",
        ticket_queue=TRIAGE_TEAM,
    ),
    Rule(
        name="non_production_never_pages",
        describe="Staging, development, test and sandbox open tickets; never pages.",
        environments=_NON_PROD,
        notify_channel="#ops-nonprod",
    ),
    Rule(
        name="security_pages_security",
        describe="Any production security symptom pages the owner and security.",
        symptoms=frozenset({SymptomClass.SECURITY}),
        page_owner=True,
        also_page=("security",),
        notify_channel="#security-incidents",
    ),
    Rule(
        name="sev1_pages_owner_and_incident_command",
        describe="SEV1 pages the owning team and the incident commander rota.",
        severities=frozenset({Severity.SEV1}),
        page_owner=True,
        also_page=("incident-command",),
        notify_channel="#incidents",
    ),
    Rule(
        name="unowned_sev2_pages_triage",
        describe="A SEV2 on a service nobody owns pages the triage desk.",
        severities=frozenset({Severity.SEV2}),
        owned=False,
        also_page=(TRIAGE_TEAM,),
        notify_channel="#incidents",
        ticket_queue=TRIAGE_TEAM,
    ),
    Rule(
        name="sev2_pages_owner",
        describe="SEV2 pages the owning team's on-call.",
        severities=frozenset({Severity.SEV2}),
        page_owner=True,
        notify_channel="#incidents",
    ),
    Rule(
        name="sev3_tickets_and_informs",
        describe="SEV3 opens a ticket and informs the ops channel.",
        severities=frozenset({Severity.SEV3}),
        notify_channel="#ops",
    ),
    Rule(
        name="default_ticket_only",
        describe="Everything else: a ticket in the owner's queue.",
        notify_channel="#ops",
    ),
)

#: Invented defaults for the demo and the labelled set. A real deployment
#: loads its own service catalogue.
DEFAULT_OWNERSHIP: Mapping[str, str] = {
    "checkout-api": "payments",
    "payments-gateway": "payments",
    "auth-service": "identity",
    "orders-db": "data-platform",
    "search-api": "discovery",
    "notification-worker": "messaging",
    "ingest-pipeline": "data-platform",
}


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    rule: Rule
    team: str
    owned: bool
    page_teams: tuple[str, ...]
    notify_channel: str
    open_ticket: bool
    ticket_queue: str

    @property
    def pages(self) -> bool:
        return bool(self.page_teams)

    def as_record(self) -> dict[str, Any]:
        return {
            "rule": self.rule.name,
            "rule_describe": self.rule.describe,
            "team": self.team,
            "owned": self.owned,
            "page_teams": list(self.page_teams),
            "notify_channel": self.notify_channel,
            "open_ticket": self.open_ticket,
            "ticket_queue": self.ticket_queue,
        }


@dataclass(frozen=True, slots=True)
class Policy:
    rules: Sequence[Rule] = DEFAULT_RULES
    ownership: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_OWNERSHIP)
    )

    def __post_init__(self) -> None:
        if not self.rules:
            raise ValueError("a policy with no rules routes nothing")
        last = self.rules[-1]
        catch_all = (
            last.severities is None
            and last.environments is None
            and last.symptoms is None
            and last.verdicts is None
            and last.owned is None
        )
        if not catch_all:
            # Without a catch-all, some signal eventually matches nothing and
            # silently goes nowhere. Refused at load time, not discovered at 3am.
            raise ValueError("the last rule must match everything")
        names = [rule.name for rule in self.rules]
        if len(set(names)) != len(names):
            raise ValueError("rule names must be unique; they are the audit trail")

    def owner_of(self, service: str) -> tuple[str, bool]:
        team = self.ownership.get(service)
        return (team, True) if team else (TRIAGE_TEAM, False)

    def decide(
        self,
        *,
        severity: Severity,
        fingerprint: Fingerprint,
        verdict: CorrelationVerdict,
    ) -> PolicyDecision:
        team, owned = self.owner_of(fingerprint.service)
        for rule in self.rules:
            if not rule.matches(
                severity=severity, fingerprint=fingerprint, verdict=verdict, owned=owned
            ):
                continue
            page: list[str] = []
            if rule.page_owner and owned:
                page.append(team)
            page.extend(t for t in rule.also_page if t not in page)
            return PolicyDecision(
                rule=rule,
                team=team,
                owned=owned,
                page_teams=tuple(page),
                notify_channel=rule.notify_channel,
                open_ticket=rule.open_ticket,
                ticket_queue=rule.ticket_queue or team,
            )
        raise AssertionError(
            "unreachable: the last rule is a catch-all"
        )  # pragma: no cover
