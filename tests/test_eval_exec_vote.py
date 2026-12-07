import importlib.util
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest


SPEC = importlib.util.spec_from_file_location("exec_vote", Path(__file__).resolve().parents[1] / "scripts/eval_exec_vote.py")
vote_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vote_module)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "data.sqlite"
    with sqlite3.connect(path) as con:
        con.execute("create table numbers (x integer)")
        con.executemany("insert into numbers values (?)", [(1,), (1,), (2,)])
    return str(path)


def row(sql, executed=0):
    return {"final_sql": sql, "sql_executes": executed}


def test_votes_by_distinct_unordered_results_and_filters_invalid(db):
    selected = vote_module.vote(db, [row("select x from numbers where x = 1"),
                                    row("select distinct cast(x as real) from numbers where x = 1", 1),
                                    row("select x from numbers where x = 2"),
                                    row("select x from missing")])
    assert selected["selected_index"] == 1
    assert selected["bucket_size"] == 2
    assert selected["failed_candidates"] == 1
    assert not selected["fallback"]


def test_nonempty_bucket_precedes_empty(db):
    selected = vote_module.vote(db, [row("select x from numbers where x < 0"),
                                    row("select x from numbers where x < -1"),
                                    row("select 2")])
    assert selected["selected_index"] == 2


def test_all_fail_falls_back_and_mutation_is_denied(db):
    selected = vote_module.vote(db, [row("delete from numbers"), row("select * from missing")])
    assert selected["fallback"] and selected["selected_index"] == 0
    assert selected["failed_candidates"] == 2
    with sqlite3.connect(db) as con:
        assert con.execute("select count(*) from numbers").fetchone()[0] == 3


def test_tie_prefers_verified_then_shorter(db):
    selected = vote_module.vote(db, [row("select 1"), row("select 2", 1),
                                    row("select 2 + 0", 1), row("select 1 + 0")])
    assert selected["selected_index"] == 1


def test_final_test_is_blocked_without_confirmation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "CONFIRM"}
    result = subprocess.run([sys.executable, "-I", str(SPEC.origin),
                             "--data", str(root / "data/processed/bird_agent/test.jsonl"),
                             "--g8", "missing", "--greedy", "missing", "--out", str(tmp_path / "out.json")],
                            capture_output=True, text=True, env=env)
    assert result.returncode != 0 and "CONFIRM=1" in result.stderr


def test_infra_reward_bounds_and_rescoring(db):
    rollouts = [dict(row('select 1', 1), correct=True, infrastructure_error=False) for _ in range(8)]
    rollouts[0]['infrastructure_error'] = True
    result = vote_module.evaluate_question(
        {'id':'q', 'db_id':'db', 'gold_sql':'select 1', 'n':8, 'rollouts':rollouts},
        {'db_id':'db', 'db_path':db, 'gold_sql':'select 1'},
        {'db_id':'db', 'correct':True}, 10)
    assert result['correct'] and result['selected_original_correct'] is None
    assert result['pass@1_bounds'] == [7/8, 1.0]
    assert result['pass@8_bounds'] == [True, True]
    assert result['infrastructure_errors'] == 1
