"""Long-term lessons memory (book Chapter 8).

Stores reusable lessons, not personal data. A lesson reaches the planner only
after it has held across ``min_runs`` runs, a guard against learning the wrong
lesson from one bad run.
"""
from __future__ import annotations

import json
from pathlib import Path

from .schemas import Lesson, LessonList, PlanDecision, ClaimVerdict

DEFAULT_STORE = Path("memory/lessons.jsonl")

EXTRACTOR_PROMPT = """You extract reusable lessons from one person-research run.
Return 0-5 lessons about planning rules, source reliability, tool choice, query
patterns, or failure prevention that would help research OTHER people.
Never include names, employers, or any fact about the subject; set
contains_personal_data=true if a lesson cannot be written without them."""


def _load(store: Path) -> list[Lesson]:
    if not store.exists():
        return []
    return [Lesson.model_validate_json(line) for line in store.read_text().splitlines() if line.strip()]


def load_lessons(task_type: str = "person_research", min_runs: int = 2,
                 store: Path = DEFAULT_STORE) -> str:
    usable = [l for l in _load(store) if l.applies_to == task_type
              and l.supporting_runs >= min_runs and not l.contains_personal_data]
    return "\n".join(f"- ({l.lesson_type}) {l.lesson}" for l in usable)


def add_or_reinforce(new: Lesson, store: Path = DEFAULT_STORE) -> None:
    if new.contains_personal_data:                        # guardrail: never store personal data
        return
    lessons = _load(store)
    for existing in lessons:
        if existing.lesson.strip().lower() == new.lesson.strip().lower() \
                and existing.applies_to == new.applies_to:
            existing.supporting_runs += 1
            break
    else:
        lessons.append(new)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("".join(l.model_dump_json() + "\n" for l in lessons))


def record_round(run_root: Path, round_no: int, decision: PlanDecision,
                 verdicts: list[ClaimVerdict], new_evidence: int) -> None:
    entry = {"round": round_no, "decision": decision.model_dump(), "new_evidence": new_evidence,
             "verdicts": {v: sum(1 for x in verdicts if x.verdict == v)
                          for v in ("confirmed", "contradicted", "unverifiable", "outdated")}}
    with (run_root / "rounds.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


async def extract_lessons(ctx, store: Path = DEFAULT_STORE) -> list[Lesson]:
    from .runner import run_structured

    rounds = (ctx.workspace.root / "rounds.jsonl").read_text(encoding="utf-8")
    steps = json.dumps([{"step": s.name, "tools": s.tool_calls, "subtype": s.subtype}
                        for s in ctx.steps], indent=1)
    result = await run_structured(ctx, "lesson_extractor",
                                  f"Round records:\n{rounds}\n\nSteps and tool calls:\n{steps}",
                                  LessonList, model=ctx.settings.fast_model,
                                  system_prompt=EXTRACTOR_PROMPT)
    for lesson in result.lessons:
        add_or_reinforce(lesson, store)
    return result.lessons
