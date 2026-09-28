"""One place where every model call is configured, budgeted, and traced.

Each step runs as a standalone ``query()`` with:
- an explicit tool list and ``permission_mode="dontAsk"`` (unlisted tools are denied);
- ``strict_mcp_config`` and ``setting_sources=[]`` so nothing from the developer's own
  Claude Code configuration leaks into the run;
- a per-call ``max_budget_usd`` equal to what is left of the run budget;
- the guardrail and compaction hooks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ResultMessage,
                              ToolUseBlock, query)
from pydantic import BaseModel

from .config import Settings
from .hooks import default_hooks
from .schemas import output_format
from .tools import SERVER_NAME, build_server
from .workspace import Workspace

T = TypeVar("T", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    pass


class StepFailed(RuntimeError):
    pass


@dataclass
class StepRecord:
    name: str
    model: str
    cost_usd: float
    turns: int
    seconds: float
    tool_calls: list[str]
    subtype: str


@dataclass
class RunContext:
    settings: Settings
    workspace: Workspace
    subject: str
    steps: list[StepRecord] = field(default_factory=list)
    server: dict | None = None

    def __post_init__(self) -> None:
        self.server = build_server(self.settings.search_backend)

    @property
    def spent(self) -> float:
        return round(sum(s.cost_usd for s in self.steps), 4)

    @property
    def remaining(self) -> float:
        return self.settings.max_budget_usd - self.spent

    @property
    def reserve(self) -> float:
        """Held back so the merger can always run, even when research hits the budget."""
        return 0.15 * self.settings.max_budget_usd

    def trace(self) -> dict:
        return {"subject": self.subject, "spent_usd": self.spent,
                "steps": [s.__dict__ for s in self.steps]}


def options_for(ctx: RunContext, *, model: str, system_prompt: str,
                builtin_tools: list[str] | None = None, mcp_tools: list[str] | None = None,
                schema: type[BaseModel] | None = None, max_turns: int = 6,
                budget_cap: float | None = None, final: bool = False) -> ClaudeAgentOptions:
    """``final=True`` may spend the reserve (merger); ``budget_cap`` splits the budget
    between parallel calls so they cannot each spend everything that is left."""
    builtin_tools = builtin_tools or []
    mcp_tools = mcp_tools or []
    available = ctx.remaining if final else ctx.remaining - ctx.reserve
    if available <= 0.01:
        raise BudgetExceeded(f"run budget of ${ctx.settings.max_budget_usd:.2f} is spent")
    if budget_cap is not None:
        available = min(available, budget_cap)
    return ClaudeAgentOptions(
        model=model,
        system_prompt=system_prompt,
        tools=builtin_tools,                              # [] = no built-in tools at all
        allowed_tools=builtin_tools + mcp_tools,
        mcp_servers={SERVER_NAME: ctx.server} if mcp_tools else {},
        strict_mcp_config=True,
        setting_sources=[],
        permission_mode="dontAsk",
        max_turns=max_turns,
        max_budget_usd=max(available, 0.02),
        output_format=output_format(schema) if schema else None,
        cwd=str(ctx.workspace.root),
        env={"ENABLE_TOOL_SEARCH": "false"},              # small catalogue: preload schemas
        hooks=default_hooks(ctx.settings.blocked_domains, ctx.workspace.checkpoints),
    )


async def _run(ctx: RunContext, name: str, prompt: str, options: ClaudeAgentOptions) -> ResultMessage:
    started, tool_calls, result = time.monotonic(), [], None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            tool_calls += [b.name for b in message.content if isinstance(b, ToolUseBlock)]
        elif isinstance(message, ResultMessage):
            result = message
    if result is None:
        raise StepFailed(f"{name}: no result message")
    ctx.steps.append(StepRecord(name=name, model=options.model or "", turns=result.num_turns,
                                cost_usd=result.total_cost_usd or 0.0,
                                seconds=round(time.monotonic() - started, 1),
                                tool_calls=tool_calls, subtype=result.subtype))
    return result


async def run_structured(ctx: RunContext, name: str, prompt: str, schema: type[T], **kwargs) -> T:
    """Run one step whose final answer must satisfy ``schema``; validate it again in Python."""
    options = options_for(ctx, schema=schema, **kwargs)
    result = await _run(ctx, name, prompt, options)
    if result.structured_output is None:
        raise StepFailed(f"{name}: no structured output ({result.subtype}): {result.result}")
    return schema.model_validate(result.structured_output)


async def run_text(ctx: RunContext, name: str, prompt: str, **kwargs) -> str:
    result = await _run(ctx, name, prompt, options_for(ctx, **kwargs))
    return result.result or ""


def run_dir(base: Path, subject: str) -> Path:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in subject)[:40].strip("-")
    path = base / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    path.mkdir(parents=True, exist_ok=True)
    return path
