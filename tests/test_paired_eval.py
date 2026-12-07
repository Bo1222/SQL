import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_analyzer():
    path = ROOT / "scripts" / "stage5_analyze_paired.py"
    spec = importlib.util.spec_from_file_location("analyze_paired_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def record(qid, db_id, correct, valid=True, finish="answer_submitted", tools=2):
    return {
        "id": qid,
        "db_id": db_id,
        "correct": correct,
        "valid": valid,
        "finish_reason": finish,
        "tool_calls": tools,
        "response_tokens": 100,
        "latency_ms": 1000,
        "infrastructure_error": False,
    }


def test_summaries_reports_headline_metrics():
    analyzer = load_analyzer()
    records = {
        "q1": record("q1", "db_a", True),
        "q2": record("q2", "db_a", False, valid=False, finish="max_rounds"),
    }
    summary = analyzer.summaries(records)
    assert summary["n"] == 2
    assert summary["ex"] == 0.5
    assert summary["valid"] == 0.5
    assert summary["no_answer"] == 0.5
    assert summary["mean_tool_calls"] == 2.0
    assert summary["dbs"] == 1


def test_compare_counts_transitions_and_pairs_on_question_id():
    analyzer = load_analyzer()
    reference = {
        "q1": record("q1", "db_a", True),
        "q2": record("q2", "db_a", False),
        "q3": record("q3", "db_b", True),
        "q4": record("q4", "db_b", False),
    }
    candidate = {
        "q1": record("q1", "db_a", False),
        "q2": record("q2", "db_a", True),
        "q3": record("q3", "db_b", True),
        "q4": record("q4", "db_b", False),
    }
    result = analyzer.compare(reference, candidate, seed=0, samples=200)
    assert result["n"] == 4
    assert result["gained"] == 1
    assert result["lost"] == 1
    assert result["net"] == 0
    assert result["ex_delta"] == 0.0
    assert result["mcnemar_p"] == 1.0
    assert result["transitions"]["base_ok__arm_bad"] == 1
    assert result["transitions"]["base_bad__arm_ok"] == 1
    assert result["transitions"]["base_ok__arm_ok"] == 1
    assert result["transitions"]["base_bad__arm_bad"] == 1
    assert result["per_db"]["db_a"] == {
        "n": 2, "reference_ex": 0.5, "candidate_ex": 0.5, "net": 0}
    low, high = result["delta_question_ci"]
    assert low <= 0.0 <= high


def test_compare_rejects_mismatched_question_sets():
    analyzer = load_analyzer()
    reference = {"q1": record("q1", "db_a", True)}
    candidate = {"q2": record("q2", "db_a", True)}
    with pytest.raises(SystemExit):
        analyzer.compare(reference, candidate, seed=0, samples=10)


def test_mcnemar_small_nonzero_probability_is_preserved():
    analyzer = load_analyzer()
    reference = {f'q{i}': record(f'q{i}', 'db_a', True) for i in range(30)}
    candidate = {f'q{i}': record(f'q{i}', 'db_a', False) for i in range(30)}
    result = analyzer.compare(reference, candidate, seed=0, samples=10)
    assert 0 < result['mcnemar_p'] < 1e-6


def test_read_records_rejects_duplicate_ids(tmp_path):
    analyzer = load_analyzer()
    path = tmp_path / "run.jsonl"
    write_jsonl(path, [record("q1", "db_a", True), record("q1", "db_a", False)])
    with pytest.raises(SystemExit):
        analyzer.read_records(path)


def test_main_writes_report_and_pairs_against_reference(tmp_path, monkeypatch):
    analyzer = load_analyzer()
    base = tmp_path / "base.jsonl"
    arm = tmp_path / "arm.jsonl"
    write_jsonl(base, [record("q1", "db_a", True), record("q2", "db_a", False)])
    write_jsonl(arm, [record("q1", "db_a", False), record("q2", "db_a", True)])
    out = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", [
        "stage5_analyze_paired.py",
        "--run", f"base={base}",
        "--run", f"arm={arm}",
        "--reference", "base,arm",
        "--dataset", "test1534",
        "--out", str(out),
        "--bootstrap-samples", "100",
    ])
    assert analyzer.main() == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["dataset"] == "test1534"
    assert report["references"] == ["base", "arm"]
    assert report["runs"]["base"]["ex"] == 0.5
    assert report["runs"]["arm"]["ex"] == 0.5
    assert [(p["reference"], p["candidate"]) for p in report["pairs"]] == [
        ("base", "arm"), ("arm", "base")]
    assert report["pairs"][0]["gained"] == 1
    assert report["pairs"][0]["lost"] == 1
    assert report["pairs"][1]["delta_db_ci"]
    assert report["runs"]["base"]["sha256"]
