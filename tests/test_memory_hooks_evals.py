import asyncio
from datetime import date

from conftest import make_evidence
from deep_search.evals import field_accuracy, grade_run, selection_metrics
from deep_search.hooks import build_url_guard
from deep_search.memory import add_or_reinforce, load_lessons
from deep_search.schemas import DeepSearchAnswer, Finding, Lesson


def test_lesson_needs_two_runs_before_planner_sees_it(tmp_path):
    store = tmp_path / "lessons.jsonl"
    lesson = Lesson(lesson_type="source_reliability", lesson="Prefer official team pages.",
                    created_at=date.today())
    add_or_reinforce(lesson, store)
    assert load_lessons(store=store) == ""
    add_or_reinforce(lesson, store)
    assert "Prefer official team pages." in load_lessons(store=store)


def test_personal_lessons_are_never_stored(tmp_path):
    store = tmp_path / "lessons.jsonl"
    add_or_reinforce(Lesson(lesson_type="planning_rule", lesson="Jane works at X",
                            contains_personal_data=True), store)
    assert not store.exists()


def test_url_guard_blocks_domain_and_subdomains():
    guard = build_url_guard(("pastebin.com",))
    deny = asyncio.run(guard({"tool_input": {"url": "https://www.pastebin.com/x"}}, None, None))
    allow = asyncio.run(guard({"tool_input": {"url": "https://example.com"}}, None, None))
    assert deny["hookSpecificOutput"]["permissionDecision"] == "deny" and allow == {}


def test_graders():
    answer = DeepSearchAnswer(answer="s", confidence="high", conflicts=[], freshness_notes=[],
                              open_questions=[], key_findings=[
                                  Finding(field="current_role", statement="Applied Scientist at Company X",
                                          confidence="high", time_status="current", source_ids=["e1"])])
    acc = field_accuracy(answer, {"current_role": ["applied scientist"], "education": ["aalto"]})
    assert acc["completeness"] == 0.5 and acc["accuracy"] == 1.0
    assert selection_metrics({"a", "b"}, {"a"}) == {"precision": 0.5, "recall": 1.0}
    graded = grade_run(answer, [make_evidence(id="e1")], {"spent_usd": 1.0}, 2,
                       {"truth": {"current_role": ["applied scientist"]}})
    assert graded["citation_validity"] == 1.0 and graded["rounds_ok"]
