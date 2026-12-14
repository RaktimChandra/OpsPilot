"""The demo organisation: services, on-call rotas and channels.

Invented, and labelled as such. A deployment replaces this with its own
service catalogue and paging schedule; the pipeline reads only the
`WorldView` it produces.
"""

from __future__ import annotations

from datetime import datetime

from opspilot.core.action import WorldView
from opspilot.core.policy import DEFAULT_OWNERSHIP

__all__ = ["CHANNELS", "ONCALL", "default_world"]

ONCALL: dict[str, tuple[str, ...]] = {
    "payments": ("priya", "sam"),
    "identity": ("ada",),
    "data-platform": ("lin", "omar"),
    "discovery": ("kai",),
    "messaging": ("zoe",),
    "security": ("mira",),
    "incident-command": ("ic-rota",),
    "triage": ("triage-desk",),
}

CHANNELS = frozenset(
    {"#incidents", "#ops", "#ops-nonprod", "#security-incidents", "#triage"}
)


def default_world(now: datetime) -> WorldView:
    return WorldView(
        now=now,
        services={name: {"team": team} for name, team in DEFAULT_OWNERSHIP.items()},
        oncall=dict(ONCALL),
        channels=CHANNELS,
    )
