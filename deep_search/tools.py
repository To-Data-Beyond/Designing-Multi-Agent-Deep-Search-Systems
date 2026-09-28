"""Custom tools exposed through an in-process MCP server (book Chapter 5).

Design rules applied here:
- every tool has a routing description: when to use it, what it returns, what it is not for;
- every return contract is bounded (heavy content goes to disk, a path comes back);
- errors are returned to the model with isError, never raised into the loop.
"""
from __future__ import annotations

import html
import json
import os
import re
from datetime import date
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx
from claude_agent_sdk import ToolAnnotations, create_sdk_mcp_server, tool
from pydantic import ValidationError

from . import workspace as ws
from .merging import canonical_key
from .schemas import Evidence, EvidenceInput, inline_refs
from .validation import reliability

SERVER_NAME = "research"


def ok(payload) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(payload, default=str)}]}


def fail(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "isError": True}


# ----------------------------------------------------------------- recording
@tool(
    "record_evidence",
    "Store ONE claim about the subject with its source URL, source type, dates, the "
    "exact supporting quote, and identity signals. Call once per claim after reading "
    "a page. Records without provenance are rejected with the fields to fix. "
    "Returns the evidence id to cite later.",
    inline_refs(EvidenceInput.model_json_schema()),
    annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=False, openWorldHint=False),
)
async def record_evidence(args: dict) -> dict:
    try:
        item = EvidenceInput.model_validate(args)
    except ValidationError as error:                   # tell the model exactly what to fix
        return fail(f"Evidence rejected. Fix these fields and call again:\n{error}")
    workspace = ws.current()
    evidence = Evidence(**item.model_dump(), id=workspace.next_evidence_id(item.sub_question_id),
                        retrieval_date=date.today())
    workspace.append_evidence(evidence)
    return ok({"stored": evidence.id})


@tool(
    "think",
    "Pause and reason in writing: what is known, what is missing, which candidate "
    "identities remain, and what to do next. Use it when results look like other "
    "people or sources conflict. Has no side effects.",
    {"thought": str},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)
async def think(args: dict) -> dict:
    return ok({"noted": True})


# ----------------------------------------------------------------- validation
@tool(
    "score_reliability",
    "Score ONE recorded evidence item from 0 to 1 using claim-scoped source authority, "
    "freshness for its claim type, and the number of independent domains that carry "
    "the same claim. Use during validation, never to decide identity.",
    {"evidence_id": str},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)
async def score_reliability(args: dict) -> dict:
    workspace = ws.current()
    evidence = workspace.evidence_by_id(args.get("evidence_id", ""))
    if evidence is None:
        return fail(f"unknown evidence id: {args.get('evidence_id')}")
    key = canonical_key(evidence)[:2]
    domains = {e.source_url.host for e in workspace.all_evidence() if canonical_key(e)[:2] == key}
    return ok({"evidence_id": evidence.id,
               "score": reliability(evidence, date.today(), len(domains)),
               "independent_domains": len(domains)})


# ---------------------------------------------------------- scraping (optional)
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg", "form"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        self._in_title = tag == "title"

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data.strip()
        elif not self._skip and data.strip():
            self.parts.append(data.strip())


def extract_text(raw_html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(raw_html)
    text = html.unescape(re.sub(r"\s+", " ", " ".join(parser.parts)))
    return parser.title, text


@tool(
    "fetch_page",
    "Fetch ONE selected URL, strip navigation and scripts, save the clean text to the "
    "workspace, and return only its path, title, character count, and a 400-character "
    "preview. Use after choosing a URL from search results; do not use for discovery.",
    {"type": "object",
     "properties": {"url": {"type": "string", "minLength": 8}},
     "required": ["url"], "additionalProperties": False},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
async def fetch_page(args: dict) -> dict:
    url = args["url"]
    if urlparse(url).scheme not in {"http", "https"}:
        return fail("only http(s) URLs can be fetched")
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True,
                                     headers={"User-Agent": "deep-search-poc/0.1"}) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as error:
        return fail(f"could not fetch {url}: {error}")
    title, text = extract_text(response.text)
    path = ws.current().save_artifact(urlparse(url).netloc, f"URL: {url}\nTITLE: {title}\n\n{text}")
    return ok({"path": str(path), "title": title, "characters": len(text), "preview": text[:400]})


# ------------------------------------------------------- search (tavily backend)
@tool(
    "search_discovery",
    "Find candidate pages for ONE sub-question. Returns titles, URLs, short snippets, "
    "and dates only, never page content. Include identity anchors (company, location, "
    "username) in the query whenever known. Use before fetch_page.",
    {"type": "object",
     "properties": {"query": {"type": "string", "minLength": 3},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 8}},
     "required": ["query", "max_results"], "additionalProperties": False},
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
async def search_discovery(args: dict) -> dict:
    payload = {"api_key": os.environ.get("TAVILY_API_KEY", ""), "query": args["query"],
               "max_results": args["max_results"], "include_answer": False}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post("https://api.tavily.com/search", json=payload)
            response.raise_for_status()
    except httpx.HTTPError as error:
        return fail(f"search failed: {error}")
    hits = response.json().get("results", [])
    return ok([{"title": h.get("title"), "url": h.get("url"),
                "date": h.get("published_date"), "snippet": (h.get("content") or "")[:200]}
               for h in hits])


# --------------------------------------------------------------------- server
def build_server(search_backend: str):
    tools = [record_evidence, think, score_reliability, fetch_page]
    if search_backend == "tavily":
        tools.append(search_discovery)
    return create_sdk_mcp_server(name=SERVER_NAME, version="0.1.0", tools=tools)


def mcp(name: str) -> str:
    return f"mcp__{SERVER_NAME}__{name}"


def tool_catalogue(search_backend: str) -> list[dict]:
    """What the planner sees: names and descriptions of every tool the executor can call."""
    catalogue = [{"name": "WebSearch", "description": "Built-in web search; returns result titles and URLs."},
                 {"name": "WebFetch", "description": "Built-in fetch; reads a URL and returns processed content."}]
    if search_backend == "tavily":
        catalogue = [{"name": "search_discovery", "description": search_discovery.description}]
    catalogue += [{"name": t.name, "description": t.description}
                  for t in (fetch_page, record_evidence, think)]
    return catalogue
