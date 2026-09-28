import asyncio
import json

from deep_search.tools import extract_text, record_evidence, score_reliability


def _call(tool, args):
    return asyncio.run(tool.handler(args))


VALID = {"sub_question_id": "current_role", "claim_type": "current_role",
         "claim": "Jane Doe is an Applied Scientist at Company X.",
         "source_url": "https://companyx.example.com/team", "source_type": "official_company_page",
         "quote": "Jane Doe - Applied Scientist", "publication_date": "2026-01-10"}


def test_record_evidence_assigns_id_and_stores(workspace):
    result = _call(record_evidence, VALID)
    stored = json.loads(result["content"][0]["text"])["stored"]
    assert stored == "ev_current_role_001"
    assert workspace.all_evidence()[0].retrieval_date is not None


def test_record_evidence_rejects_missing_provenance(workspace):
    result = _call(record_evidence, {**VALID, "source_url": "nowhere"})
    assert result.get("isError") and "source_url" in result["content"][0]["text"]
    assert workspace.all_evidence() == []


def test_score_reliability_counts_domains(workspace):
    _call(record_evidence, VALID)
    _call(record_evidence, {**VALID, "source_url": "https://other.example.net/bio",
                            "source_type": "news_interview"})
    out = json.loads(_call(score_reliability, {"evidence_id": "ev_current_role_001"})["content"][0]["text"])
    assert out["independent_domains"] == 2 and 0 < out["score"] <= 1


def test_extract_text_drops_scripts_and_nav():
    title, text = extract_text("<html><title>Team</title><nav>Menu</nav>"
                               "<script>x()</script><p>Jane Doe &amp; team</p></html>")
    assert title == "Team" and text == "Jane Doe & team"
