import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "scripts" / "stage5_analyze_g8.py"
    spec = importlib.util.spec_from_file_location("stage5_analyze_g8", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rollout(index, correct, tools):
    return {
        "rollout": index,
        "seed": index,
        "final_sql": "SELECT 1",
        "correct": correct,
        "valid": correct,
        "error_type": None if correct else "no_such_column",
        "finish_reason": "answer_submitted",
        "tool_calls": tools,
        "schema_lookups": max(tools - 1, 0),
        "sql_executes": 1 if tools else 0,
        "rounds": tools + 1,
        "invalid_actions": 0,
        "response_tokens": 100,
        "observation_tokens": 50,
        "infrastructure_error": False,
        "latency_ms": 1000.0,
    }


def question(question_id, db_id, successes, n=2):
    rollouts = [rollout(i, i < successes, 3 if i < successes else 1)
                for i in range(n)]
    return {
        "id": question_id,
        "question_id": question_id,
        "db_id": db_id,
        "n": n,
        "successes": successes,
        "pass@1": successes / n,
        "pass@4": successes / n,
        "pass@8": successes / n,
        "rollouts": rollouts,
    }


def write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                    encoding="utf-8")


def test_summarize_and_paired_compare(tmp_path):
    module = load_module()
    ref_rows = [
        question("q1", "db_a", 0),
        question("q2", "db_a", 1),
        question("q3", "db_b", 2),
        question("q4", "db_b", 0),
    ]
    cand_rows = [
        question("q1", "db_a", 1),
        question("q2", "db_a", 1),
        question("q3", "db_b", 2),
        question("q4", "db_b", 0),
    ]
    ref_path, cand_path = tmp_path / "ref.jsonl", tmp_path / "cand.jsonl"
    write(ref_path, ref_rows)
    write(cand_path, cand_rows)

    n = module.validate_run("ref", module.read_jsonl(ref_path))
    assert n == 2
    summary, entries = module.summarize_run(
        "ref", ref_path, module.read_jsonl(ref_path), n)
    assert summary["questions"] == 4
    assert summary["pass@1"] == pytest.approx(0.375)
    assert summary["pass@8"] == pytest.approx(0.5)
    assert summary["questions_all_wrong"] == 2
    assert summary["questions_all_correct"] == 1
    assert summary["zero_variance_ratio"] == pytest.approx(0.75)
    assert summary["mean_tool_calls"] == pytest.approx(1.75)
    assert summary["depth_correct"]["mean_tool_calls"] == 3.0
    assert summary["depth_wrong"]["mean_tool_calls"] == 1.0
    assert summary["per_db"]["db_a"]["questions"] == 2

    cand_summary, cand_entries = module.summarize_run(
        "cand", cand_path, module.read_jsonl(cand_path), n)
    assert cand_summary["pass@1"] == pytest.approx(0.5)
    paired = module.paired_compare("ref", entries, "cand", cand_entries,
                                   n, seed=0, samples=200)
    assert paired["any_success_only_reference"] == 0
    assert paired["any_success_only_candidate"] == 1
    assert paired["any_success_net"] == 1
    assert paired["any_success_mcnemar_p"] == pytest.approx(1.0)
    assert paired["pass@1_diff"] == pytest.approx(0.125)
    assert paired["pass@1_diff_question_ci"][0] <= paired["pass@1_diff"]
    assert paired["pass@1_diff_question_ci"][1] >= paired["pass@1_diff"]
    assert paired["n_db"] == 2


def test_validation_rejects_duplicate_and_inconsistent_n(tmp_path):
    module = load_module()
    duplicate = [question("q1", "db_a", 0), question("q1", "db_a", 0)]
    with pytest.raises(SystemExit, match="duplicate id"):
        module.validate_run("dup", duplicate)

    inconsistent = [question("q1", "db_a", 0), question("q2", "db_a", 0, n=4)]
    with pytest.raises(SystemExit, match="inconsistent n"):
        module.validate_run("bad", inconsistent)


def test_validation_rejects_rollout_count_mismatch(tmp_path):
    module = load_module()
    row = question("q1", "db_a", 0)
    row["rollouts"] = row["rollouts"][:1]
    with pytest.raises(SystemExit, match="has 1 rollouts"):
        module.validate_run("short", [row])
