"""Model-driven orchestration (book Chapter 3): a lead agent delegates to subagents.

Compare with loop.py, where Python owns the loop. Here the lead model decides when
to plan, delegate, and stop; limits and permissions still bound what it can do.
"""
from __future__ import annotations

from pathlib import Path

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient,
                              ResultMessage, ToolUseBlock)

from .agents import subagents
from .config import Settings
from .hooks import default_hooks
from .planning import plan_reviewer
from .merging import deduplicate, merge, render_markdown
from .runner import RunContext, StepRecord, run_dir
from .tools import SERVER_NAME, build_server
from .workspace import Workspace, set_workspace

LEAD_PROMPT = """You are the lead deep-search agent researching: {subject}
Identity anchors supplied by the user: {anchors}

1. Write a research plan to workspace/plan.md (sub-questions with priorities,
   always starting with identity). Ask plan-reviewer to critique it.
2. Send EACH sub-question to the executor agent, independent ones in parallel.
   Tell every executor the anchors and the sub_question_id to use.
3. Summarise recorded evidence in workspace/research_notes.md, one claim per line
   with its evidence ids. Send the claims to the validator agent.
4. If key fields are unconfirmed, run one more targeted round; otherwise stop.
5. Write the profile to workspace/final_report.md: summary, findings with evidence
   ids, conflicts, freshness notes, open questions. Then reply with it.

Run every subagent synchronously: never set run_in_background, and wait for each
agent's final message before moving on. You are not finished until
workspace/final_report.md exists and contains the profile."""

REPAIR_PROMPT = """workspace/final_report.md does not exist yet, so the task is not complete.
Wait for any running agents, read the recorded evidence (workspace/evidence/*.jsonl),
validate it, and write workspace/final_report.md now. Do not start new broad research."""


def _report_ok(path: Path) -> bool:
    return path.exists() and len(path.read_text(encoding="utf-8").strip()) > 200


async def run_lead_agent(subject: str, anchors: str, *, settings: Settings | None = None,
                         runs_dir: Path = Path("runs")) -> tuple[str, Path, dict]:
    settings = settings or Settings()
    root = run_dir(runs_dir, subject)
    workspace = Workspace(root, subject)
    set_workspace(workspace)

    options = ClaudeAgentOptions(
        model=settings.planner_model,
        system_prompt=LEAD_PROMPT.format(subject=subject, anchors=anchors or "none"),
        agents={"plan-reviewer": plan_reviewer,
                **subagents(settings.search_backend, settings.worker_model)},
        mcp_servers={SERVER_NAME: build_server(settings.search_backend)},
        strict_mcp_config=True,
        setting_sources=[],
        tools=["Agent", "Read", "Write", "Edit", "WebSearch", "WebFetch"],
        allowed_tools=["Agent", "Read", "Write", "Edit", "WebSearch", "WebFetch",
                       f"mcp__{SERVER_NAME}__*"],
        permission_mode="dontAsk",
        max_turns=60,
        max_budget_usd=0.8 * settings.max_budget_usd,       # 20% reserved to finalise
        cwd=str(root),
        hooks=default_hooks(settings.blocked_domains, workspace.checkpoints),
    )

    trace = {"tool_calls": [], "cost_usd": 0.0, "turns": 0, "session_id": None, "queries": 0}
    report = workspace.dir / "final_report.md"
    result_text = ""

    async def ask(client: ClaudeSDKClient, prompt: str) -> None:
        nonlocal result_text
        trace["queries"] += 1
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                scope = "lead" if message.parent_tool_use_id is None else "subagent"
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        trace["tool_calls"].append({"scope": scope, "tool": block.name})
                        print(f"  [{scope}] {block.name}", flush=True)
            elif isinstance(message, ResultMessage):
                result_text = message.result or ""
                trace.update(cost_usd=trace["cost_usd"] + (message.total_cost_usd or 0.0),
                             turns=trace["turns"] + message.num_turns,
                             session_id=message.session_id, subtype=message.subtype)

    async with ClaudeSDKClient(options=options) as client:
        await ask(client, f"Build a verified public profile of {subject}.")
        # Completion contract: check the artifact on disk instead of trusting the reply.
        for _ in range(2):
            if _report_ok(report) or trace["cost_usd"] >= 0.7 * settings.max_budget_usd:
                break
            await ask(client, REPAIR_PROMPT)

    trace["report_by"] = "lead" if _report_ok(report) else None
    if not _report_ok(report) and workspace.all_evidence():
        # Fallback: finalise from the evidence store with the same merger as loop mode.
        ctx = RunContext(settings=settings, workspace=workspace, subject=subject)
        ctx.steps.append(StepRecord(name="lead_session", model=settings.planner_model,
                                    cost_usd=trace["cost_usd"], turns=trace["turns"], seconds=0,
                                    tool_calls=[], subtype=trace.get("subtype", "")))
        print("  lead did not write the report; finalising from the evidence store", flush=True)
        claims = deduplicate(workspace.all_evidence())
        answer = await merge(ctx, [], claims, {"profile": "high"})
        workspace.write_json("answer.json", answer.model_dump())
        report.write_text(render_markdown(subject, answer, workspace.all_evidence()), encoding="utf-8")
        trace.update(report_by="finaliser", cost_usd=ctx.spent)

    trace["report_written"] = report.exists()
    workspace.write_json("trace.json", trace)
    if report.exists():
        result_text = report.read_text(encoding="utf-8")
    return result_text, root, trace
