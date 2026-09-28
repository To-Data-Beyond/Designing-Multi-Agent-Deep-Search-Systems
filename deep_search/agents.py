"""Executor and validator (book Chapters 5 and 6).

Both exist in two forms:
- a standalone structured step (``execute`` / ``validate``) used by the code-driven loop;
- an ``AgentDefinition`` subagent used by the model-driven lead agent.
The prompts, tool lists, and return contracts are shared, so both paths behave alike.
"""
from __future__ import annotations

import json

from claude_agent_sdk import AgentDefinition

from .runner import RunContext, run_structured
from .schemas import ClaimVerdict, ExecutorReport, SubQuestion, VerdictList
from .tools import mcp

EXECUTOR_PROMPT = """You execute ONE sub-question of person research.
1. Search with the identity anchors you are given (never the bare name alone).
2. Pick at most 3 promising URLs, preferring official and recent sources.
3. Read them, then call record_evidence once per distinct claim, with the exact quote,
   the source type, every date you can see, and the identity signals that tie the page
   to the subject. Never record a claim you did not read on the page.
4. Use think when results look like a different person or sources conflict.
Return: evidence ids recorded, sources tried, rejected candidates (and why), gaps."""

VALIDATOR_PROMPT = """You validate claims about one person. Check ONLY the claims you are given.
For each claim:
- judge identity_match: does the evidence concern the subject and not a namesake?
- call score_reliability for its supporting evidence ids and use the best score;
- compare publication date with event date to set time_status;
- treat copied or syndicated wording on several sites as ONE source;
- set verdict: confirmed, contradicted, unverifiable, or outdated.
Never pick a winner silently: list every conflicting claim id in conflicts_with.
Do not search for new sources."""


def executor_tools(search_backend: str) -> tuple[list[str], list[str]]:
    """(built-in tools, custom MCP tools) the executor may call."""
    common = [mcp("record_evidence"), mcp("think"), mcp("fetch_page")]
    if search_backend == "tavily":
        return [], [mcp("search_discovery"), *common]
    return ["WebSearch", "WebFetch"], common


async def execute(ctx: RunContext, question: SubQuestion, anchors: str,
                  budget_cap: float | None = None) -> ExecutorReport:
    builtin, custom = executor_tools(ctx.settings.search_backend)
    prompt = (f"Subject: {ctx.subject}\nIdentity anchors: {anchors or 'none beyond the name'}\n\n"
              f"Sub-question id: {question.id}\nQuestion: {question.question}\n"
              f"Preferred sources: {', '.join(question.preferred_sources)}\n"
              f"Evidence required: {question.required_evidence}\n"
              f"Freshness: {question.freshness}\n\n"
              f"Use sub_question_id='{question.id}' in every record_evidence call.")
    return await run_structured(ctx, f"executor:{question.id}", prompt, ExecutorReport,
                                model=ctx.settings.worker_model, system_prompt=EXECUTOR_PROMPT,
                                builtin_tools=builtin, mcp_tools=custom,
                                max_turns=ctx.settings.executor_max_turns, budget_cap=budget_cap)


async def validate(ctx: RunContext, claims: list[dict]) -> list[ClaimVerdict]:
    if not claims:
        return []
    prompt = (f"Subject: {ctx.subject}\n\nClaims to validate "
              f"(claim_id, claim, supporting evidence ids, sources):\n"
              f"{json.dumps(claims, indent=2, default=str)}")
    result = await run_structured(ctx, "validator", prompt, VerdictList,
                                  model=ctx.settings.worker_model, system_prompt=VALIDATOR_PROMPT,
                                  mcp_tools=[mcp("score_reliability"), mcp("think")], max_turns=20)
    return result.verdicts


def subagents(search_backend: str, model: str = "sonnet") -> dict[str, AgentDefinition]:
    builtin, custom = executor_tools(search_backend)
    return {
        "executor": AgentDefinition(
            description="Executes ONE sub-question: searches, reads pages, records evidence. "
                        "Never writes the final answer.",
            prompt=EXECUTOR_PROMPT, tools=builtin + custom, model=model, background=False),
        "validator": AgentDefinition(
            description="Validates supplied claims for identity, reliability, freshness, and "
                        "conflicts. Does not search. Reply with JSON verdicts.",
            prompt=VALIDATOR_PROMPT + "\nReply with a JSON list of verdict objects only.",
            tools=[mcp("score_reliability"), mcp("think")], model=model, background=False),
    }
