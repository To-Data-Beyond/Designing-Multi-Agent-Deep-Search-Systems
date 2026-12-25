# Deep Search Agent — a multi-agent PoC with the Claude Agent SDK

> Reference code for the book *Designing Multi-Agent Deep Search Systems: Architecture,
> Validation, and Iterative Research Workflows* (Youssef Hosni, To Data & Beyond).
> Each module maps to a chapter; see the code map below.

> **More at [To Data & Beyond](https://todatabeyond.com)**: [articles](https://todatabeyond.com/blog), [books](https://todatabeyond.com/books) and [courses](https://todatabeyond.com/courses) on AI, LLMs and data science from the author of this repository. The book is a free ebook with its own page there: [Designing Multi-Agent Deep Search Systems](https://todatabeyond.com/books/designing-multi-agent-deep-search-systems). There is also a [video course](https://todatabeyond.com/courses/designing-multi-agent-deep-search-systems).

Companion code for the workshop **Building a Multi-Agent Deep Search System** and the
book **Designing Multi-Agent Deep Search Systems**. It researches a person from public
sources and returns a structured, cited profile, using the architecture from the
workshop:

```
user query ─► PLANNER (creator → reviewer) ─► EXECUTORS (one per sub-question, in parallel)
                 ▲                                   │ record_evidence → evidence store
                 │ CONTINUE + next queries           ▼
             EVALUATOR ◄── VALIDATOR (reliability, identity, time, conflicts) ◄── dedupe
                 │ STOP
                 ▼
              MERGER ─► answer.json + report.md (every finding cites evidence ids)
```

It is a proof of concept: small enough to read in an afternoon, complete enough to run
end to end, and structured so each module matches one chapter of the book.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Authenticate once: either export ANTHROPIC_API_KEY=..., or run `claude login`
# (the SDK reuses the Claude Code login).

pytest -q                                              # 24 offline tests, no API calls

python -m deep_search plan "Jane Doe" --anchors "Applied Scientist, Company X" --cheap
python -m deep_search research "Guido van Rossum" \
    --anchors "creator of the Python programming language" --rounds 1 --cheap
```

Every run writes a folder under `runs/`. See `examples/sample_run/` for real output from
the second command (no API call needed to inspect it).

## Commands

| Command | What it does | Typical cost |
|---|---|---|
| `plan SUBJECT` | Plan creator + reviewer only; prints the structured plan | ~$0.05 with `--cheap` |
| `research SUBJECT` | Code-driven loop: plan → execute → validate → evaluate → merge | ~$1.5 per round with `--cheap`; more on opus/sonnet |
| `research SUBJECT --mode lead` | Model-driven: a lead agent delegates to subagents; if it does not write the report itself, a finaliser writes it from the evidence store | ~$1.3 with `--cheap --budget 1.5` |
| `python -m deep_search.evals RUN_DIR CASE.json` | Deterministic graders against a hand-built case | free |

Useful flags: `--anchors` (employer, title, city, profile URL; the most important input
for avoiding namesakes), `--rounds`, `--budget` (USD cap for the whole run), `--cheap`
(every agent on haiku), `--backend tavily`, `--fields` (target fields JSON), `--no-learn`.

## Output of a run

```
runs/<timestamp>-<subject>/
  inputs.json                  subject, anchors, target fields, settings
  plan_round_N.json            the reviewed plan for each round
  executor_reports_round_N.json  each executor's return contract (ids, sources, rejected, gaps)
  verdicts_round_N.json        validator verdicts per claim
  rounds.jsonl                 evaluator decision per round (feeds the learning layer)
  answer.json                  DeepSearchAnswer: findings with source_ids, conflicts, open questions
  report.md                    human-readable profile with citations
  trace.json                   cost, model, turns, seconds, and tool calls per step
  workspace/                   scratchpad, evidence/*.jsonl, artifacts/ (fetched pages), checkpoints/
```

## Code map (module → book chapter)

| Module | Responsibility | Chapter |
|---|---|---|
| `schemas.py` | Every contract: plan, evidence, verdict, answer, lesson; `output_format()` helper | App. A |
| `config.py` | Models per role, budgets, rounds, search backend | 2, 10 |
| `runner.py` | One place that builds `ClaudeAgentOptions`, enforces budgets, and traces each step | 3 |
| `orchestrator.py` | Model-driven lead agent with `AgentDefinition` subagents and scope-tagged tracing | 3 |
| `planning.py` | Plan creator, reviewer, evaluator (typed CONTINUE/STOP + hard limits in code) | 4 |
| `tools.py` | In-process MCP server: `record_evidence`, `think`, `score_reliability`, `fetch_page`, optional `search_discovery` | 5 |
| `agents.py` | Executor and validator: structured steps and subagent definitions | 5, 6 |
| `validation.py` | Claim-scoped authority, per-claim-type freshness, corroboration by domain | 6 |
| `merging.py` | Deterministic dedup, schema-enforced merger, markdown report | 7 |
| `loop.py` | Code-driven iterative loop with parallel executors | 8 |
| `memory.py` | Lessons memory with promotion threshold and no personal data | 8 |
| `workspace.py` | Scratchpad files, evidence store, artifacts | 9 |
| `hooks.py` | `PreToolUse` URL guard, `PreCompact` transcript checkpoint | 9, 10 |
| `evals.py` | Completeness, accuracy, citation validity, source selection, rounds | 10 |

## Design decisions worth noticing

- **Contracts everywhere.** Every model step returns a Pydantic model through
  `output_format`, and is validated again in Python. The merger refuses findings
  without `source_ids`.
- **The model never invents ids or dates.** `record_evidence` assigns the evidence id
  and retrieval date; the model only supplies what it read.
- **Bounded return contracts.** `fetch_page` saves the page to disk and returns a path
  and a 400-character preview; the built-in `WebFetch` returns processed content.
- **Isolation by default.** Each executor is a separate `query()` with its own context,
  running one sub-question; only its `ExecutorReport` comes back.
- **Fail closed.** `permission_mode="dontAsk"`, explicit tool lists, `strict_mcp_config`,
  and `setting_sources=[]`, so your own Claude Code settings and MCP servers never leak
  into a run.
- **Budgets in code.** Per-run USD cap, a 15% reserve so the merger always runs, per-executor
  budget shares, max rounds, and "two rounds without new evidence" all stop the loop
  without asking a model.
- **Completion contract (lead mode).** The lead runs subagents synchronously and gets 80%
  of the budget. The code checks for `workspace/final_report.md` on disk instead of trusting
  the reply; if it is missing, it asks once more, then falls back to the loop-mode merger.
- **Model tiering.** Opus for the planner and merger, Sonnet for workers, Haiku for
  lesson extraction; override per role with `DS_*_MODEL`, or use `--cheap`.

## Search backends

- `builtin` (default): the SDK's `WebSearch` and `WebFetch` tools. No extra key.
- `tavily`: the custom `search_discovery` tool (`DS_SEARCH_BACKEND=tavily`,
  `TAVILY_API_KEY`). Use it to show how a custom search tool plugs in; swap in any
  provider by editing that one function.

## Evaluating runs

Copy `eval_data/case_template.json`, fill `truth` with values you verified by hand, then:

```bash
python -m deep_search.evals runs/<run-dir> eval_data/my_case.json
```

The workshop's production system used 50 hand-researched subjects and accepted a new
version only if quality improved, or held while cost or latency fell.

## Workshop exercises

1. **Tighten a tool description.** Remove the "do not use for discovery" sentence from
   `fetch_page` and compare the tool calls in `trace.json`.
2. **Ablate the reviewer.** Run `plan` with and without `--no-review` and diff the plans.
3. **Tune reliability.** Change `AUTHORITY` or `HALF_LIFE_DAYS` in `validation.py`, add a
   test, and re-grade a saved run.
4. **Model tiering.** Move the executor to `haiku` (`DS_WORKER_MODEL=haiku`) and compare
   cost and accuracy against your benchmark case.
5. **Model- vs code-driven.** Run the same subject with `--mode lead` and `--mode loop`;
   compare `trace.json` cost and the scope of tool calls.
6. **Add a tool.** Implement a publication-search tool in `tools.py`, add it to the
   executor's tool list, and describe it well enough that the planner uses it.

## Responsible use

This project collects **publicly available** information about people. Use it only for a
legitimate, stated purpose; respect data-protection law and platform terms; do not
research private individuals without a lawful basis; and review high-stakes claims
(founder status, awards, anything negative) by hand before acting on them. The lessons
memory is designed to store reusable lessons, not personal data.

## Requirements

Python 3.11+, `claude-agent-sdk` ≥ 0.2.140 (tested on 0.2.140), `pydantic` 2, `httpx`.
