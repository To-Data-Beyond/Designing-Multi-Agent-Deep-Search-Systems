from datetime import date, timedelta

from conftest import make_evidence
from deep_search.validation import authority, freshness, reliability

TODAY = date.today()


def test_date_of_birth_never_decays():
    ev = make_evidence(claim_type="date_of_birth", publication_date=TODAY - timedelta(days=3650))
    assert freshness(ev, TODAY) == 1.0


def test_current_role_decays_with_half_life():
    ev = make_evidence(publication_date=TODAY - timedelta(days=180))
    assert abs(freshness(ev, TODAY) - 0.5) < 0.01


def test_unknown_date_is_penalised_not_rejected():
    assert freshness(make_evidence(publication_date=None), TODAY) == 0.5


def test_authority_is_claim_scoped():
    project = make_evidence(source_type="code_profile", claim_type="project")
    role = make_evidence(source_type="code_profile", claim_type="current_role")
    assert authority(project) > authority(role)


def test_official_recent_beats_old_aggregator():
    strong = make_evidence()
    weak = make_evidence(source_type="aggregator", publication_date=TODAY - timedelta(days=1500))
    assert reliability(strong, TODAY, 1) > reliability(weak, TODAY, 1)


def test_corroboration_is_capped():
    ev = make_evidence()
    assert reliability(ev, TODAY, 10) == reliability(ev, TODAY, 3)
