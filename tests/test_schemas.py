import json

import pytest
from pydantic import ValidationError

from deep_search.schemas import DeepSearchAnswer, EvidenceInput, SearchPlan, VerdictList, inline_refs, output_format


@pytest.mark.parametrize("model", [SearchPlan, VerdictList, DeepSearchAnswer])
def test_output_format_has_no_refs(model):
    schema = output_format(model)["schema"]
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema


def test_inline_refs_does_not_mutate_input():
    original = SearchPlan.model_json_schema()
    inline_refs(original)
    assert "$defs" in original


def test_evidence_requires_provenance():
    with pytest.raises(ValidationError):
        EvidenceInput(sub_question_id="x", claim_type="current_role", claim="c",
                      source_url="not a url", source_type="blog", quote="q")


def test_quote_is_bounded():
    with pytest.raises(ValidationError):
        EvidenceInput(sub_question_id="x", claim_type="current_role", claim="c",
                      source_url="https://a.example.com", source_type="blog", quote="x" * 501)
