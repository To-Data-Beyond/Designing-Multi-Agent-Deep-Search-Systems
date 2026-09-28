"""Run settings. Everything tunable lives here; override with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # Model tiering (book Chapter 2): strongest model where the system creates,
    # small fast models where it executes and checks.
    planner_model: str = field(default_factory=lambda: _env("DS_PLANNER_MODEL", "opus"))
    merger_model: str = field(default_factory=lambda: _env("DS_MERGER_MODEL", "opus"))
    worker_model: str = field(default_factory=lambda: _env("DS_WORKER_MODEL", "sonnet"))
    fast_model: str = field(default_factory=lambda: _env("DS_FAST_MODEL", "haiku"))

    # Hard limits (book Chapters 4 and 10): enforced in code, never left to a model.
    max_rounds: int = field(default_factory=lambda: int(_env("DS_MAX_ROUNDS", "3")))
    max_budget_usd: float = field(default_factory=lambda: float(_env("DS_MAX_BUDGET_USD", "5.0")))
    max_parallel_executors: int = field(default_factory=lambda: int(_env("DS_MAX_PARALLEL", "4")))
    executor_max_turns: int = 25

    # "builtin" uses the SDK's WebSearch/WebFetch tools and needs no extra key.
    # "tavily" uses the custom search_discovery tool (needs TAVILY_API_KEY).
    search_backend: str = field(default_factory=lambda: _env("DS_SEARCH_BACKEND", "builtin"))

    blocked_domains: tuple[str, ...] = ("pastebin.com",)

    def __post_init__(self) -> None:
        if self.search_backend not in {"builtin", "tavily"}:
            raise ValueError("DS_SEARCH_BACKEND must be 'builtin' or 'tavily'")
        if self.search_backend == "tavily" and not os.environ.get("TAVILY_API_KEY"):
            raise ValueError("DS_SEARCH_BACKEND=tavily requires TAVILY_API_KEY")
