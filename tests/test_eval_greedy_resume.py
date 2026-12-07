import json
from pathlib import Path

import pytest

from eval.evaluate_agent import load_resume_records


def make_row(i):
    return {"id": f"q{i}", "db_id": "db", "db_path": "/db.sqlite",
            "question": f"Question {i}", "gold_sql": "select 1"}


def make_record(i):
    return {**make_row(i), "correct": True, "valid": True, "usage": {},
            "finish_reason": "answer_submitted", "sql_executes": 1,
            "prompt_sha256": "abc", "infrastructure_error": False,
            "segments": [], "tool_events": []}


def test_resume_accepts_ordered_complete_prefix(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(make_record(0)) + "\n")
    assert load_resume_records(path, [make_row(0), make_row(1)]) == [make_record(0)]


def test_resume_rejects_wrong_order_or_torn_tail(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(make_record(1)) + "\n")
    with pytest.raises(ValueError, match="differs from input"):
        load_resume_records(path, [make_row(0), make_row(1)])
    path.write_text(json.dumps(make_record(0)))
    with pytest.raises(ValueError, match="torn journal"):
        load_resume_records(path, [make_row(0)])


def test_resume_rejects_infrastructure_error(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps({**make_record(0), "infrastructure_error": True}) + "\n")
    with pytest.raises(ValueError, match="infrastructure error"):
        load_resume_records(path, [make_row(0)])
