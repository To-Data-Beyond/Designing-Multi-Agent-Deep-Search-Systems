"""Code-driven orchestration (book Chapter 8): Python owns rounds, budget, and stopping.

plan -> review -> parallel executors -> dedupe -> validate -> evaluate -> (repeat) -> merge
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .agents import execute, validate
from .config import Settings
from .memory import extract_lessons, load_lessons, record_round
from .merging import deduplicate, merge, render_markdown
from .planning import create_plan, evaluate_plan, review_plan
from .runner import BudgetExceeded, RunContext, run_dir
from .schemas import DeepSearchAnswer
from .tools import tool_catalogue
from .workspace import Workspace, set_workspace


def _log(message: str) -> None:
    print(f"  {message}", flush=True)


async def run_deep_search(subject: str, anchors: str, target_fields: dict[str, str], *,
                          settings: Settings | None = None, runs_dir: Path = Path("runs"),
                          learn: bool = True) -> tuple[DeepSearchAnswer, Path]:
    settings = settings or Settings()
    root = run_dir(runs_dir, subject)
    workspace = Workspace(root, subject)
    set_workspace(workspace)
    ctx = RunContext(settings=settings, workspace=workspace, subject=subject)
    catalogue, lessons = tool_catalogue(settings.search_backend), load_lessons()
    workspace.write_json("inputs.json", {"subject": subject, "anchors": anchors,
                                         "target_fields": target_fields,
                                         "settings": settings.__dict__})
    semaphore = asyncio.Semaphore(settings.max_parallel_executors)

    async def bounded_execute(question, share):
        async with semaphore:
            try:
                return await execute(ctx, question, anchors, budget_cap=share)
            except BudgetExceeded:
                raise
            except Exception as error:                 # one failed executor must not sink the round
                _log(f"executor {question.id} failed: {error}")
                return None

    _log(f"run directory: {root}")
    plan = await create_plan(ctx, catalogue, target_fields, lessons=lessons)
    plan = await review_plan(ctx, plan, catalogue, lessons)
    verdicts, claims, stale_rounds = [], [], 0

    try:
        for round_no in range(1, settings.max_rounds + 1):
            workspace.write_json(f"plan_round_{round_no}.json", plan.model_dump())
            _log(f"round {round_no}: {len(plan.sub_questions)} sub-questions "
                 f"(spent ${ctx.spent:.2f})")
            before = len(workspace.all_evidence())
            # executors get an equal share of what is left after the merger reserve,
            # keeping ~30% of it for validation and evaluation in this round
            share = max((ctx.remaining - ctx.reserve) * 0.7 / len(plan.sub_questions), 0.02)
            reports = await asyncio.gather(*(bounded_execute(q, share) for q in plan.sub_questions))
            workspace.write_json(f"executor_reports_round_{round_no}.json",
                                 [r.model_dump() for r in reports if r])
            evidence = workspace.all_evidence()
            new_count = len(evidence) - before
            stale_rounds = stale_rounds + 1 if new_count == 0 else 0
            _log(f"round {round_no}: +{new_count} evidence items ({len(evidence)} total)")

            claims = deduplicate(evidence)
            verdicts = await validate(ctx, claims)
            workspace.write_json(f"verdicts_round_{round_no}.json", [v.model_dump() for v in verdicts])

            state = json.dumps({"subject": subject, "target_fields": target_fields,
                                "plan": plan.model_dump(), "round": round_no,
                                "verdicts": [v.model_dump() for v in verdicts]})
            decision = await evaluate_plan(ctx, state, round_no=round_no,
                                           rounds_without_new_evidence=stale_rounds)
            record_round(root, round_no, decision, verdicts, new_count)
            _log(f"round {round_no}: {decision.decision} — {'; '.join(decision.reasons)[:160]}")
            if decision.decision == "STOP":
                break
            findings = json.dumps({"confirmed": [v.claim for v in verdicts if v.verdict == "confirmed"],
                                   "open": decision.unanswered, "reasons": decision.reasons,
                                   "next_queries": decision.next_queries})
            plan = await review_plan(
                ctx, await create_plan(ctx, catalogue, target_fields, findings, lessons),
                catalogue, lessons)
    except BudgetExceeded as error:
        _log(f"stopping early: {error}")
        claims = deduplicate(workspace.all_evidence())

    answer = await merge(ctx, verdicts, claims, target_fields)
    workspace.write_json("answer.json", answer.model_dump())
    (root / "report.md").write_text(render_markdown(subject, answer, workspace.all_evidence()),
                                    encoding="utf-8")
    if learn:
        try:
            await extract_lessons(ctx)
        except Exception as error:
            _log(f"lesson extraction skipped: {error}")
    workspace.write_json("trace.json", ctx.trace())
    _log(f"done: ${ctx.spent:.2f} across {len(ctx.steps)} steps -> {root / 'report.md'}")
    return answer, root
