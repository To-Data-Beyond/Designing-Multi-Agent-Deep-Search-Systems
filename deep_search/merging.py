"""Deduplication, the merger, and report rendering (book Chapter 7).

Deduplication is deterministic code (cheap, testable). Synthesis across
conflicting evidence is where the strongest model earns its cost.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date

from .schemas import ClaimVerdict, DeepSearchAnswer, Evidence
from .validation import authority

TIME_SENSITIVE = {"current_role", "previous_role", "talk_or_media", "public_profile"}
STOPWORDS = {"is", "an", "a", "the", "at", "as", "with", "works", "listed", "of", "and",
             "currently", "he", "she", "they", "their", "his", "her"}

MERGER_PROMPT = """Merge validated claims about ONE person into a profile.
Rules:
- every finding cites evidence ids in source_ids; drop anything without provenance;
- use only claims whose verdict is confirmed, or mark others clearly as low confidence;
- keep current and historical roles separate (time_status);
- never merge evidence about different people;
- keep unresolved conflicts visible and give a reason for every resolution;
- founder, executive, award, or negative claims need two independent sources.
The answer field is a 2-4 sentence summary a reader can trust."""


def canonical_key(ev: Evidence) -> tuple:
    text = re.sub(r"\bversion\s+", "v", ev.claim.lower())
    tokens = sorted({t.strip(".") for t in re.findall(r"[a-z0-9.]+", text)} - STOPWORDS - {""})
    reference = ev.event_date or ev.publication_date
    year = reference.year if (reference and ev.claim_type in TIME_SENSITIVE) else None
    return (ev.claim_type, " ".join(tokens), year)


def deduplicate(records: list[Evidence]) -> list[dict]:
    """Group repeated claims; keep every source, quote, and distinct time period."""
    groups: dict[tuple, list[Evidence]] = defaultdict(list)
    for ev in records:
        groups[canonical_key(ev)].append(ev)
    merged = []
    for n, ((claim_type, _, year), group) in enumerate(groups.items(), start=1):
        best = max(group, key=lambda e: (authority(e), e.publication_date or date.min))
        merged.append({
            "claim_id": f"claim_{n:03d}",
            "claim": best.claim,
            "claim_type": claim_type,
            "evidence_year": year,
            "canonical_source": str(best.source_url),
            "supporting_evidence_ids": [e.id for e in group],
            "sources": sorted({f"{e.source_type}: {e.source_url}" for e in group}),
            "independent_domains": len({e.source_url.host for e in group}),
            "dates": sorted({str(d) for e in group for d in (e.publication_date, e.event_date) if d}),
            "identity_signals": sorted({s for e in group for s in e.identity_signals}),
            "quotes": [e.quote for e in group],
        })
    return merged


async def merge(ctx, verdicts: list[ClaimVerdict], claims: list[dict],
                target_fields: dict[str, str]) -> DeepSearchAnswer:
    from .runner import run_structured                    # local import avoids a cycle

    usable = [v.model_dump() for v in verdicts if v.verdict != "contradicted"]
    if not verdicts:                                      # e.g. lead-mode finaliser: unvalidated claims
        usable = [{"note": "no validator verdicts; judge authority, dates, and identity from the "
                           "claims and mark confidence accordingly"}]
    prompt = (f"Subject: {ctx.subject}\nTarget fields: {json.dumps(target_fields)}\n\n"
              f"Validated verdicts:\n{json.dumps(usable, indent=2)}\n\n"
              f"Deduplicated claims with sources:\n{json.dumps(claims, indent=2, default=str)}")
    answer = await run_structured(ctx, "merger", prompt, DeepSearchAnswer,
                                  model=ctx.settings.merger_model, system_prompt=MERGER_PROMPT,
                                  final=True)
    unsupported = [f.statement for f in answer.key_findings if not f.source_ids]
    if unsupported:                                       # prompts express policy; code enforces it
        raise ValueError(f"merger produced findings without provenance: {unsupported}")
    return answer


def render_markdown(subject: str, answer: DeepSearchAnswer, evidence: list[Evidence]) -> str:
    by_id = {e.id: e for e in evidence}
    lines = [f"# Research profile: {subject}", "",
             f"**Overall confidence:** {answer.confidence}", "", answer.answer, "",
             "## Key findings", ""]
    for f in answer.key_findings:
        cites = ", ".join(f"[{sid}]" for sid in f.source_ids)
        lines.append(f"- **{f.field}** ({f.confidence}, {f.time_status}): {f.statement} {cites}")
    if answer.conflicts:
        lines += ["", "## Conflicts", ""]
        lines += [f"- **{c.field}** — {c.resolution}: {' / '.join(c.positions)}. {c.reason}"
                  for c in answer.conflicts]
    for title, items in (("Freshness notes", answer.freshness_notes),
                         ("Open questions", answer.open_questions)):
        if items:
            lines += ["", f"## {title}", ""] + [f"- {item}" for item in items]
    cited = [sid for f in answer.key_findings for sid in f.source_ids]
    lines += ["", "## Sources", ""]
    for sid in dict.fromkeys(cited):
        ev = by_id.get(sid)
        lines.append(f"- [{sid}] {ev.source_type} — {ev.source_url} (retrieved {ev.retrieval_date})"
                     if ev else f"- [{sid}] (not found in evidence store)")
    return "\n".join(lines) + "\n"
