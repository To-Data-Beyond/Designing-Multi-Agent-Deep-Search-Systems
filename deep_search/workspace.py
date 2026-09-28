"""The research scratchpad and evidence store (book Chapter 9: Write).

The workspace is curated, durable state. It is not the session transcript:
files hold conclusions, pointers, and open work, never copied conversations.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from .schemas import Evidence

WORKSPACE_FILES = {
    "plan.md": "# Research Plan\n\n## Subject\n{subject}\n\n"
               "## Sub-questions\n\n## Completed\n\n## Outstanding\n",
    "research_notes.md": "# Research Notes\nOne claim per entry: claim, evidence id, "
                         "source URL, time status, contradiction if any.\n",
    "open_questions.md": "# Open Questions\nWhat is unresolved and what evidence "
                         "would settle it.\n",
}

_lock = threading.Lock()
_current: "Workspace | None" = None


class Workspace:
    """One run's directory: scratchpad files, evidence, artifacts, checkpoints."""

    def __init__(self, root: Path, subject: str):
        self.root = root
        self.dir = root / "workspace"
        self.evidence_dir = self.dir / "evidence"
        self.artifacts = self.dir / "artifacts"
        self.checkpoints = self.dir / "checkpoints"
        for path in (self.evidence_dir, self.artifacts, self.checkpoints):
            path.mkdir(parents=True, exist_ok=True)
        for name, template in WORKSPACE_FILES.items():
            target = self.dir / name
            if not target.exists():                    # idempotent: resume-safe
                target.write_text(template.format(subject=subject), encoding="utf-8")

    # -------------------------------------------------------------- evidence
    def append_evidence(self, evidence: Evidence) -> None:
        path = self.evidence_dir / f"{_safe(evidence.sub_question_id)}.jsonl"
        with _lock:                                    # parallel executors share the store
            with path.open("a", encoding="utf-8") as handle:
                handle.write(evidence.model_dump_json() + "\n")

    def all_evidence(self) -> list[Evidence]:
        records: list[Evidence] = []
        for path in sorted(self.evidence_dir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(Evidence.model_validate_json(line))
        return records

    def evidence_by_id(self, evidence_id: str) -> Evidence | None:
        return next((e for e in self.all_evidence() if e.id == evidence_id), None)

    def next_evidence_id(self, sub_question_id: str) -> str:
        with _lock:
            count = sum(1 for e in self.all_evidence() if e.sub_question_id == sub_question_id)
        return f"ev_{_safe(sub_question_id)}_{count + 1:03d}"

    # ------------------------------------------------------------ artifacts
    def save_artifact(self, name: str, text: str) -> Path:
        path = self.artifacts / f"{datetime.now():%H%M%S%f}-{_safe(name)[:60]}.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def write_json(self, name: str, payload) -> Path:
        path = self.root / name
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name) or "item"


def set_workspace(workspace: Workspace) -> None:
    """Tools are module-level functions; they write into the active run's workspace."""
    global _current
    _current = workspace


def current() -> Workspace:
    if _current is None:
        raise RuntimeError("No active workspace: call set_workspace() before running tools")
    return _current
