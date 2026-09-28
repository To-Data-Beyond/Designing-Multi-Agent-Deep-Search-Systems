import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deep_search.schemas import Evidence  # noqa: E402
from deep_search.workspace import Workspace, set_workspace  # noqa: E402


@pytest.fixture
def workspace(tmp_path):
    ws = Workspace(tmp_path / "run", "Jane Doe")
    set_workspace(ws)
    return ws


def make_evidence(**overrides) -> Evidence:
    base = dict(id="ev_current_role_001", sub_question_id="current_role",
                claim_type="current_role",
                claim="Jane Doe is an Applied Scientist at Company X.",
                source_url="https://companyx.example.com/team",
                source_type="official_company_page",
                publication_date=date.today() - timedelta(days=30),
                retrieval_date=date.today(), quote="Jane Doe - Applied Scientist")
    base.update(overrides)
    return Evidence(**base)
