"""Deterministic graders (book Chapter 10). No LLM judge: set arithmetic and string checks.

Usage:
    python -m deep_search.evals runs/<run-dir> eval_data/<case>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .schemas import DeepSearchAnswer, Evidence


def selection_metrics(selected: set[str], gold: set[str]) -> dict:
    hits = len(selected & gold)
    return {"precision": round(hits / len(selected), 3) if selected else 0.0,
            "recall": round(hits / len(gold), 3) if gold else 1.0}


def field_accuracy(answer: DeepSearchAnswer, truth: dict[str, list[str]]) -> dict:
    found: dict[str, str] = {}
    for f in answer.key_findings:
        found[f.field] = (found.get(f.field, "") + " " + f.statement).lower()
    filled = [k for k in truth if k in found]
    correct = [k for k in filled if any(v.lower() in found[k] for v in truth[k])]
    return {"completeness": round(len(filled) / len(truth), 3) if truth else 1.0,
            "accuracy": round(len(correct) / len(filled), 3) if filled else 0.0,
            "wrong_fields": [k for k in filled if k not in correct],
            "missing_fields": [k for k in truth if k not in found]}


def grade_run(answer: DeepSearchAnswer, evidence: list[Evidence], trace: dict,
              rounds: int, case: dict) -> dict:
    known = {e.id for e in evidence}
    cited = {sid for f in answer.key_findings for sid in f.source_ids}
    domains = {e.source_url.host or "" for e in evidence}
    gold_domains = set(case.get("gold_source_domains", []))
    return {
        **field_accuracy(answer, case.get("truth", {})),
        "conflicts_surfaced": len(answer.conflicts) >= case.get("min_conflicts", 0),
        "citation_validity": round(len(cited & known) / max(len(cited), 1), 3),
        "unsupported_findings": [f.statement for f in answer.key_findings if not f.source_ids],
        "source_selection": selection_metrics(
            {d for d in domains if any(d.endswith(g) for g in gold_domains)}, gold_domains)
            if gold_domains else None,
        "rounds_ok": case.get("min_rounds", 1) <= rounds <= case.get("max_rounds", 10),
        "cost_usd": trace.get("spent_usd", trace.get("cost_usd")),
    }


def grade_directory(run_root: Path, case_path: Path) -> dict:
    answer = DeepSearchAnswer.model_validate_json((run_root / "answer.json").read_text())
    evidence = [Evidence.model_validate_json(line)
                for path in sorted((run_root / "workspace" / "evidence").glob("*.jsonl"))
                for line in path.read_text().splitlines() if line.strip()]
    trace = json.loads((run_root / "trace.json").read_text())
    rounds_file = run_root / "rounds.jsonl"
    rounds = len(rounds_file.read_text().splitlines()) if rounds_file.exists() else 0
    return grade_run(answer, evidence, trace, rounds, json.loads(case_path.read_text()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m deep_search.evals <run-dir> <case.json>")
    print(json.dumps(grade_directory(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
