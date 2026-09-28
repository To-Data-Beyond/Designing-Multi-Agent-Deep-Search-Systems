"""The planning layer (book Chapter 4): creator, reviewer, evaluator.

The creator and evaluator are structured calls, so the loop always receives a
valid plan or a valid decision. Hard limits are checked in code before the
evaluator model is ever asked.
"""
from __future__ import annotations

import json

from claude_agent_sdk import AgentDefinition

from .runner import RunContext, run_structured
from .schemas import PlanDecision, SearchPlan

PLANNER_PROMPT = """You plan public-source research about one person.
Decompose the request into 4-8 answerable sub-questions covering identity, current
role, career history, public profiles, work (projects, publications, talks), and
conflicts. ALWAYS include an identity sub-question with id "identity".
For every sub-question give preferred sources, a decision criterion (what counts as
enough evidence), a priority, and a freshness requirement.
Write concrete search queries that combine the name with the known anchors.
Only rely on tools that appear in the tool catalogue.
On later rounds, target what is missing; never repeat completed work."""

REVIEWER_PROMPT = """You review a person-research plan before it is executed.
Fix: vague or overlapping sub-questions; a missing identity check; missing freshness
requirements; queries without identity anchors; tools not in the catalogue; missing
stop criteria. Add source categories suited to the subject (publications for
academics, company registries for founders). Remove work already completed in
earlier rounds. Return the corrected plan in full."""

EVALUATOR_PROMPT = """Decide whether person research should continue.
CONTINUE if a high-priority sub-question is unanswered, sources disagree on a key
claim, evidence is stale for a time-sensitive field, only low-authority sources
support a key claim, or identity confidence is low.
STOP if key claims have reliable support, conflicts are resolved or documented,
freshness requirements are met, and the last round added no new evidence.
When continuing, propose next_queries that use anchors discovered so far."""

# The same reviewer as a subagent, for the model-driven lead agent (orchestrator.py).
plan_reviewer = AgentDefinition(
    description="Critiques the research plan. Use immediately after writing workspace/plan.md.",
    prompt=REVIEWER_PROMPT + "\nEdit workspace/plan.md in place and reply with a list of changes.",
    tools=["Read", "Edit"],
    model="sonnet",
    background=False,
)


async def create_plan(ctx: RunContext, tool_catalogue: list[dict],
                      target_fields: dict[str, str], findings: str = "",
                      lessons: str = "") -> SearchPlan:
    prompt = (f"Subject: {ctx.subject}\n\n"
              f"Tool catalogue:\n{json.dumps(tool_catalogue, indent=2)}\n\n"
              f"Target fields and priorities:\n{json.dumps(target_fields, indent=2)}\n\n"
              f"Lessons from earlier runs:\n{lessons or 'none'}\n\n"
              f"Findings from previous rounds:\n{findings or 'none (first round)'}")
    plan = await run_structured(ctx, "plan_creator", prompt, SearchPlan,
                                model=ctx.settings.planner_model, system_prompt=PLANNER_PROMPT)
    if not 1 <= len(plan.sub_questions) <= 10:
        raise ValueError(f"plan has {len(plan.sub_questions)} sub-questions; expected 1-10")
    return plan


async def review_plan(ctx: RunContext, plan: SearchPlan, tool_catalogue: list[dict],
                      lessons: str = "") -> SearchPlan:
    prompt = (f"Subject: {ctx.subject}\n\nPlan:\n{plan.model_dump_json(indent=2)}\n\n"
              f"Tool catalogue: {[t['name'] for t in tool_catalogue]}\n\n"
              f"Lessons from earlier runs:\n{lessons or 'none'}")
    try:
        return await run_structured(ctx, "plan_reviewer", prompt, SearchPlan,
                                    model=ctx.settings.worker_model, system_prompt=REVIEWER_PROMPT)
    except Exception:                                   # a failed review must not sink the run
        return plan


async def evaluate_plan(ctx: RunContext, state: str, *, round_no: int,
                        rounds_without_new_evidence: int) -> PlanDecision:
    limits = []
    if round_no >= ctx.settings.max_rounds:
        limits.append(f"reached max_rounds={ctx.settings.max_rounds}")
    if ctx.remaining < 0.35 * ctx.settings.max_budget_usd:
        limits.append("not enough budget left for another round")
    if rounds_without_new_evidence >= 2:
        limits.append("two rounds added no new evidence")
    if limits:
        return PlanDecision(decision="STOP", unanswered=[], next_queries=[],
                            reasons=[f"hard limit: {', '.join(limits)}"])
    return await run_structured(ctx, "plan_evaluator", state, PlanDecision,
                                model=ctx.settings.worker_model, system_prompt=EVALUATOR_PROMPT)
