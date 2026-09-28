from datetime import date

from conftest import make_evidence
from deep_search.merging import canonical_key, deduplicate, render_markdown
from deep_search.schemas import DeepSearchAnswer, Finding


def test_rewordings_collapse_and_keep_all_sources():
    a = make_evidence(id="e1", claim="Jane Doe is an Applied Scientist at Company X.")
    b = make_evidence(id="e2", claim="Jane Doe works as Applied Scientist, Company X",
                      source_url="https://podcast.example.org/ep1", source_type="news_interview")
    merged = deduplicate([a, b])
    assert len(merged) == 1
    assert merged[0]["supporting_evidence_ids"] == ["e1", "e2"]
    assert merged[0]["independent_domains"] == 2
    assert merged[0]["canonical_source"] == "https://companyx.example.com/team"


def test_same_role_in_different_years_is_not_collapsed():
    old = make_evidence(id="e1", event_date=date(2021, 5, 1))
    new = make_evidence(id="e2", event_date=date(2025, 5, 1))
    assert canonical_key(old) != canonical_key(new)
    assert len(deduplicate([old, new])) == 2


def test_different_claims_stay_separate():
    a = make_evidence(id="e1")
    b = make_evidence(id="e2", claim="Jane Doe is a Research Scientist at University Y.")
    assert len(deduplicate([a, b])) == 2


def test_report_cites_sources():
    ev = make_evidence(id="e1")
    answer = DeepSearchAnswer(answer="Summary.", confidence="high", conflicts=[],
                              freshness_notes=[], open_questions=[],
                              key_findings=[Finding(field="current_role", statement="Applied Scientist",
                                                    confidence="high", time_status="current",
                                                    source_ids=["e1"])])
    report = render_markdown("Jane Doe", answer, [ev])
    assert "[e1]" in report and "companyx.example.com" in report
