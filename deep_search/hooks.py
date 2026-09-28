"""Control points (book Chapters 9 and 10): guardrails before tool calls, and a
checkpoint of the transcript before automatic compaction rewrites it."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from claude_agent_sdk import HookMatcher

URL_TOOLS = "WebFetch|mcp__research__fetch_page"


def build_url_guard(blocked_domains: tuple[str, ...]):
    blocked = {d.lower() for d in blocked_domains}

    async def check_url(input_data, tool_use_id, context):
        url = (input_data.get("tool_input") or {}).get("url", "")
        host = (urlparse(url).hostname or "").lower()
        if any(host == d or host.endswith("." + d) for d in blocked):
            return {"hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": f"{host} is not an allowed research source",
            }}
        return {}

    return check_url


def build_precompact_hook(checkpoint_dir: Path):
    async def archive_before_compaction(input_data, tool_use_id, context):
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        source = Path(input_data.get("transcript_path", ""))
        if source.is_file():
            shutil.copy2(source, checkpoint_dir / f"{stamp}-{input_data.get('trigger', 'auto')}.jsonl")
        return {}

    return archive_before_compaction


def default_hooks(blocked_domains: tuple[str, ...], checkpoint_dir: Path) -> dict:
    return {
        "PreToolUse": [HookMatcher(matcher=URL_TOOLS, hooks=[build_url_guard(blocked_domains)])],
        "PreCompact": [HookMatcher(hooks=[build_precompact_hook(checkpoint_dir)])],
    }
