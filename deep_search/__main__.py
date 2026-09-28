"""Command-line entry point.

    python -m deep_search plan     "Jane Doe" --anchors "Company X"      # planner only, cheap
    python -m deep_search research "Jane Doe" --anchors "Company X"      # code-driven loop
    python -m deep_search research "Jane Doe" --anchors "Company X" --mode lead
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import Settings
from .loop import run_deep_search
from .orchestrator import run_lead_agent
from .planning import create_plan, review_plan
from .runner import RunContext, run_dir
from .tools import tool_catalogue
from .workspace import Workspace, set_workspace

DEFAULT_FIELDS = Path(__file__).resolve().parent.parent / "examples" / "person_fields.json"


def _settings(args) -> Settings:
    settings = Settings()
    if args.cheap:                                    # workshop-friendly: every agent on haiku
        settings.planner_model = settings.merger_model = "haiku"
        settings.worker_model = settings.fast_model = "haiku"
    if args.rounds:
        settings.max_rounds = args.rounds
    if args.budget:
        settings.max_budget_usd = args.budget
    if args.backend:
        settings.search_backend = args.backend
        settings.__post_init__()
    return settings


async def _plan_only(args) -> None:
    settings = _settings(args)
    root = run_dir(Path(args.runs_dir), args.subject)
    workspace = Workspace(root, args.subject)
    set_workspace(workspace)
    ctx = RunContext(settings=settings, workspace=workspace,
                     subject=f"{args.subject} ({args.anchors})" if args.anchors else args.subject)
    fields = json.loads(Path(args.fields).read_text())
    catalogue = tool_catalogue(settings.search_backend)
    plan = await create_plan(ctx, catalogue, fields)
    if not args.no_review:
        plan = await review_plan(ctx, plan, catalogue)
    workspace.write_json("plan.json", plan.model_dump())
    workspace.write_json("trace.json", ctx.trace())
    print(plan.model_dump_json(indent=2))
    print(f"\ncost ${ctx.spent:.3f} -> {root}")


async def _research(args) -> None:
    settings = _settings(args)
    if args.mode == "lead":
        text, root, trace = await run_lead_agent(args.subject, args.anchors, settings=settings,
                                                 runs_dir=Path(args.runs_dir))
        print(text)
        print(f"\ncost ${trace['cost_usd']:.2f} -> {root}")
        return
    fields = json.loads(Path(args.fields).read_text())
    answer, root = await run_deep_search(args.subject, args.anchors, fields, settings=settings,
                                         runs_dir=Path(args.runs_dir), learn=not args.no_learn)
    print((root / "report.md").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(prog="deep_search", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "research"):
        p = sub.add_parser(name)
        p.add_argument("subject", help="Full name of the person to research")
        p.add_argument("--anchors", default="", help="Known identity anchors: employer, title, city, URL")
        p.add_argument("--fields", default=str(DEFAULT_FIELDS), help="Target fields JSON {field: priority}")
        p.add_argument("--rounds", type=int, help="Max search rounds (default 3)")
        p.add_argument("--budget", type=float, help="Max spend in USD for the run (default 5)")
        p.add_argument("--backend", choices=["builtin", "tavily"])
        p.add_argument("--runs-dir", default="runs")
        p.add_argument("--cheap", action="store_true", help="Run every agent on haiku (about $1-2 per round)")
    sub.choices["plan"].add_argument("--no-review", action="store_true")
    sub.choices["research"].add_argument("--mode", choices=["loop", "lead"], default="loop")
    sub.choices["research"].add_argument("--no-learn", action="store_true")
    args = parser.parse_args()
    asyncio.run(_plan_only(args) if args.command == "plan" else _research(args))


if __name__ == "__main__":
    main()
