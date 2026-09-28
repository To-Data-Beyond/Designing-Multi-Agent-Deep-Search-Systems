"""Every contract passed between components (book Appendix A).

Pydantic models give two things at once: the JSON schema handed to the SDK
(tool inputs and ``output_format``) and validation of whatever comes back.
"""
from __future__ import annotations

import copy
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl

# --------------------------------------------------------------------- planning
Priority = Literal["high", "medium", "low"]
Freshness = Literal["current", "historical", "any"]


class SubQuestion(BaseModel):
    id: str = Field(description="Short slug, e.g. 'identity' or 'current_role'.")
    question: str
    dimension: Literal["entity", "claim", "time", "source_type", "criteria"]
    preferred_sources: list[str]
    required_evidence: str = Field(description="Decision criterion: what counts as enough.")
    priority: Priority
    freshness: Freshness


class SearchPlan(BaseModel):
    goal: str
    sub_questions: list[SubQuestion]
    queries: list[str] = Field(description="Concrete search queries for this round.")
    continue_conditions: list[str]
    stop_conditions: list[str]


class PlanDecision(BaseModel):
    decision: Literal["CONTINUE", "STOP"]
    unanswered: list[str] = Field(description="Sub-question ids that remain open.")
    reasons: list[str]
    next_queries: list[str] = Field(description="Targeted queries using discovered anchors.")


# --------------------------------------------------------------------- evidence
SourceType = Literal[
    "official_company_page", "university_profile", "personal_website",
    "professional_profile", "code_profile", "publication_database",
    "conference_page", "news_interview", "blog", "aggregator", "social",
    "search_snippet",
]

ClaimType = Literal[
    "identity", "current_role", "previous_role", "education", "publication",
    "project", "public_profile", "talk_or_media", "date_of_birth", "other",
]


class EvidenceInput(BaseModel):
    """What the executor supplies when it records a claim."""

    sub_question_id: str
    claim_type: ClaimType
    claim: str = Field(description="One factual statement about the subject.")
    source_url: HttpUrl
    source_type: SourceType
    title: str = ""
    publication_date: date | None = Field(None, description="When the source was published.")
    event_date: date | None = Field(None, description="When the described fact held.")
    last_updated_date: date | None = None
    quote: str = Field(max_length=500, description="The exact supporting snippet.")
    identity_signals: list[str] = Field(
        default_factory=list,
        description="Signals tying the source to the subject, e.g. 'links to janedoe.com'.",
    )


class Evidence(EvidenceInput):
    """A recorded claim; id and retrieval date are assigned by the tool, not the model."""

    id: str
    retrieval_date: date


class ExecutorReport(BaseModel):
    """The executor's return contract (book Chapter 9: isolate with a contract)."""

    evidence_ids: list[str]
    sources_tried: list[str]
    rejected_candidates: list[str] = Field(description="Look-alike people or pages, with reasons.")
    gaps: list[str]


# ------------------------------------------------------------------- validation
class ClaimVerdict(BaseModel):
    claim_id: str
    claim: str
    verdict: Literal["confirmed", "contradicted", "unverifiable", "outdated"]
    reliability: float = Field(ge=0.0, le=1.0)
    time_status: Literal["current", "historical", "unknown"]
    identity_match: Literal["high", "medium", "low"]
    supporting: list[str] = Field(description="Evidence ids that support the claim.")
    conflicts_with: list[str] = Field(description="Other claim ids this one conflicts with.")
    note: str


class VerdictList(BaseModel):
    verdicts: list[ClaimVerdict]


# ----------------------------------------------------------------- final answer
Confidence = Literal["high", "medium", "low"]


class Finding(BaseModel):
    field: str = Field(description="Target field name, e.g. 'current_role'.")
    statement: str
    confidence: Confidence
    time_status: Literal["current", "historical", "unknown"]
    source_ids: list[str] = Field(description="Evidence ids. Provenance is mandatory.")


class Conflict(BaseModel):
    field: str
    positions: list[str]
    resolution: Literal["accepted", "rejected", "time_separated", "unresolved"]
    reason: str


class DeepSearchAnswer(BaseModel):
    answer: str
    confidence: Confidence
    key_findings: list[Finding]
    conflicts: list[Conflict]
    freshness_notes: list[str]
    open_questions: list[str]


# ----------------------------------------------------------------------- memory
class Lesson(BaseModel):
    lesson_type: Literal["planning_rule", "source_reliability", "tool_choice",
                         "query_pattern", "failure_prevention"]
    lesson: str
    applies_to: str = "person_research"
    supporting_runs: int = 1
    created_at: date = Field(default_factory=date.today)
    contains_personal_data: bool = False


class LessonList(BaseModel):
    lessons: list[Lesson]


# ---------------------------------------------------------------------- helpers
def inline_refs(schema: dict) -> dict:
    """Inline Pydantic ``$defs``/``$ref`` so any structured-output backend accepts it."""
    schema = copy.deepcopy(schema)
    definitions = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(definitions[node["$ref"].split("/")[-1]])
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def output_format(model: type[BaseModel]) -> dict:
    """``ClaudeAgentOptions.output_format`` value for a Pydantic model."""
    return {"type": "json_schema", "schema": inline_refs(model.model_json_schema())}
