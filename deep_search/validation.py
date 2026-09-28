"""Claim-scoped reliability and freshness scoring (book Chapter 6).

The model judges what kind of claim it is looking at; this module does the
arithmetic, so weights are explicit, auditable, and unit-testable.
"""
from __future__ import annotations

from datetime import date

from .schemas import Evidence

AUTHORITY: dict[str, float] = {
    "official_company_page": 1.0, "university_profile": 1.0,
    "personal_website": 0.85, "publication_database": 0.9,
    "professional_profile": 0.75, "code_profile": 0.75,
    "conference_page": 0.7, "news_interview": 0.65, "blog": 0.5,
    "social": 0.35, "aggregator": 0.3, "search_snippet": 0.1,
}

# Authority depends on the claim: a code profile is strong for projects, weak for jobs.
AUTHORITY_OVERRIDES: dict[tuple[str, str], float] = {
    ("code_profile", "project"): 0.95,
    ("code_profile", "current_role"): 0.45,
    ("personal_website", "current_role"): 0.9,
    ("publication_database", "publication"): 1.0,
    ("conference_page", "talk_or_media"): 0.9,
}

HALF_LIFE_DAYS: dict[str, int] = {
    "current_role": 180, "public_profile": 365, "talk_or_media": 730,
    "previous_role": 3650, "education": 3650, "publication": 3650, "project": 730,
}
NEVER_DECAYS = {"date_of_birth", "identity"}

WEIGHTS = {"authority": 0.45, "freshness": 0.30, "corroboration": 0.25}


def authority(ev: Evidence) -> float:
    return AUTHORITY_OVERRIDES.get((ev.source_type, ev.claim_type), AUTHORITY[ev.source_type])


def freshness(ev: Evidence, today: date) -> float:
    if ev.claim_type in NEVER_DECAYS:
        return 1.0
    reference = ev.event_date or ev.publication_date or ev.last_updated_date
    if reference is None:
        return 0.5                                     # unknown date: penalise, do not reject
    age_days = max((today - reference).days, 0)
    return 0.5 ** (age_days / HALF_LIFE_DAYS.get(ev.claim_type, 365))


def reliability(ev: Evidence, today: date, independent_domains: int) -> float:
    """0-1 score. Corroboration counts distinct domains, so copies count once."""
    corroboration = min(max(independent_domains, 1), 3) / 3
    score = (WEIGHTS["authority"] * authority(ev)
             + WEIGHTS["freshness"] * freshness(ev, today)
             + WEIGHTS["corroboration"] * corroboration)
    return round(score, 3)
