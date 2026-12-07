import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_renderer():
    path = ROOT / "scripts" / "stage5_render_report.py"
    spec = importlib.util.spec_from_file_location("render_test1534_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_summary(n, ex, valid=1.0, no_answer=0.0, infra=0, tools=2.0,
                tokens=100.0, latency=1000.0):
    return {
        "n": n, "ex": ex, "valid": valid, "no_answer": no_answer,
        "infra": infra, "mean_tool_calls": tools,
        "mean_response_tokens": tokens, "mean_latency_ms": latency,
        "dbs": 1, "path": "run.jsonl", "sha256": "abc",
    }


def pair(reference, candidate, gained, lost, both_wrong, both_right,
         reference_ex, candidate_ex, n=2):
    net = gained - lost
    return {
        "reference": reference, "candidate": candidate, "n": n,
        "gained": gained, "lost": lost, "net": net,
        "ex_delta": net / n,
        "mcnemar_p": 1.0,
        "delta_question_ci": [-0.5, 0.5],
        "delta_db_ci": [-0.5, 0.5],
        "transitions": {
            "base_bad__arm_bad": both_wrong,
            "base_bad__arm_ok": gained,
            "base_ok__arm_bad": lost,
            "base_ok__arm_ok": both_right,
        },
        "per_db": {"db_a": {"n": n, "reference_ex": reference_ex,
                            "candidate_ex": candidate_ex, "net": net}},
    }


def report_fixture():
    return {
        "dataset": "test1534",
        "references": ["base", "arm1", "arm2"],
        "runs": {
            "base": run_summary(2, 0.5),
            "arm1": run_summary(2, 0.5, valid=0.5),
            "arm2": run_summary(2, 1.0, tools=3.0),
        },
        "pairs": [
            pair("base", "arm1", 1, 1, 0, 0, 0.5, 0.5),
            pair("base", "arm2", 1, 0, 0, 1, 0.5, 1.0),
            pair("arm1", "base", 1, 1, 0, 0, 0.5, 0.5),
            pair("arm1", "arm2", 1, 0, 0, 0, 0.5, 1.0),
            pair("arm2", "base", 0, 1, 0, 1, 1.0, 0.5),
            pair("arm2", "arm1", 0, 1, 0, 0, 1.0, 0.5),
        ],
    }


def test_headline_table_formats_each_arm():
    renderer = load_renderer()
    text = renderer.headline_table(report_fixture()["runs"])
    assert "| base | 2 | 50.00% | 100.00% | 0.00% | 0 | 2.00 | 100.0 | 1.0s |" in text
    assert "| arm1 | 2 | 50.00% | 50.00% | 0.00% | 0 | 2.00 | 100.0 | 1.0s |" in text


def test_pair_table_uses_run_order_and_one_row_per_unordered_pair():
    renderer = load_renderer()
    fixture = report_fixture()
    text = renderer.pair_table(fixture["runs"], fixture["pairs"])
    rows = [line for line in text.splitlines() if line.startswith("| ") and "→" in line]
    assert [row.split(" | ")[0] for row in rows] == [
        "| base → arm1", "| base → arm2", "| arm1 → arm2"]
    base_arm2 = rows[1]
    assert "+50.00pt" in base_arm2
    assert "| 1 / 0 | 0 | 1 | 1.000 |" in base_arm2
    assert "[-50.00%, 50.00%]" in base_arm2
    # arm2 → arm1 stored reversed is not used; the row direction follows run order.
    assert "arm2 → arm1" not in text


def test_per_db_table_across_all_arms():
    renderer = load_renderer()
    fixture = report_fixture()
    text = renderer.per_db_table(fixture["runs"], fixture["pairs"])
    assert "| DB | n | base | arm1 | arm2 | Δ(arm2−base) |" in text
    assert "| db_a | 2 | 50.0% | 50.0% | 100.0% | +50.0pt |" in text


def test_render_includes_source_sha_and_fails_without_pair(tmp_path):
    renderer = load_renderer()
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps(report_fixture()), encoding="utf-8")
    text = renderer.render(json.loads(analysis.read_text(encoding="utf-8")), str(analysis))
    assert "sha256" in text.splitlines()[0]
    assert "### 3.1 四臂 headline" in text
    assert "### 3.3 逐 DB（EX）" in text

    broken = report_fixture()
    broken["pairs"] = []
    with pytest.raises(SystemExit):
        renderer.render(broken)
