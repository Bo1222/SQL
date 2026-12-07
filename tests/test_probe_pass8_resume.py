import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location("probe_resume", Path(__file__).resolve().parents[1] / "scripts/stage5_probe_pass8.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def rollout(qid, index):
    return {"id": qid, "db_id": "db", "rollout": index,
            "seed": probe.stable_seed(f"{qid}|{index}|0"), "final_sql": "select 1",
            "correct": True, "valid": True, "error_type": None, "finish_reason": "answer_submitted",
            "tool_calls": 1, "schema_lookups": 0, "sql_executes": 1, "rounds": 2,
            "invalid_actions": 0, "response_tokens": 5, "observation_tokens": 3,
            "infrastructure_error": False, "latency_ms": 1, "prompt_sha256": "abc",
            "action_end_tokens": [151645]}


def test_partial_question_is_resumable_without_seed_reuse(tmp_path):
    path = tmp_path / "rollouts.jsonl"
    entries = [rollout("q0", i) for i in range(3)]
    path.write_text("".join(json.dumps(x) + "\n" for x in entries))
    assert probe.load_resume_rollouts(path, [{"id": "q0", "db_id": "db"}], 8, 0) == entries


def test_torn_and_wrong_seed_are_rejected(tmp_path):
    path = tmp_path / "rollouts.jsonl"
    record = rollout("q0", 0)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="torn rollout"):
        probe.load_resume_rollouts(path, [{"id": "q0", "db_id": "db"}], 8, 0)
    record["seed"] += 1
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="journal mismatch"):
        probe.load_resume_rollouts(path, [{"id": "q0", "db_id": "db"}], 8, 0)


def test_actions_without_eos_are_rejected(monkeypatch):
    record = {"segments": [{"kind": "action", "ids": [1, 151645]}],
              "final_sql": "select 1", "finish_reason": "answer_submitted", "tool_calls": 1,
              "schema_lookups": 0, "sql_executes": 1, "rounds": 1, "invalid_actions": 0,
              "infrastructure_error": False, "latency_ms": 1}
    monkeypatch.setattr(probe, "episode_to_record", lambda state, _: record)
    assert probe.rollout_summary({}, {"correct": True, "ok": True}, 1, 0)["action_end_tokens"] == [151645]
    record["segments"][0]["ids"] = [1, 2]
    with pytest.raises(ValueError, match="required EOS"):
        probe.rollout_summary({}, {"correct": True, "ok": True}, 1, 0)


def test_interrupted_probe_reuses_first_three_rollouts(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights.safetensors").write_bytes(b"fixture")
    (model / "config.json").write_text("{}")
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"tables": []}')
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"id": "q0", "db_id": "db", "db_path": "/unused",
                                "metadata_path": str(metadata), "question": "q", "gold_sql": "select 1"}) + "\n")
    trace, out = tmp_path / "trace", tmp_path / "out.json"
    args = ["probe", "--data", str(data), "--model", str(model), "--out", str(out),
            "--trace-dir", str(trace), "--resume-trace"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: SimpleNamespace(pad_token_id=1))))
    class Engine:
        def __init__(self, *args, **kwargs): pass
        def reset(self, seed): pass
    monkeypatch.setattr(probe, "SamplingVLLMEngine", Engine)
    monkeypatch.setattr(probe, "load_store", lambda *args: SimpleNamespace(table_names=[]))
    monkeypatch.setattr(probe, "build_eval_prompt", lambda *args, **kwargs:
                        ("prompt", {"prompt_sha256": "abc", "prompt_version": "fixture", "prompt_mode": "query"}))
    monkeypatch.setattr(probe, "build_backend", lambda *args, **kwargs: None)
    monkeypatch.setattr(probe, "SQLExecuteTool", lambda *args, **kwargs: None)
    monkeypatch.setattr(probe, "score_sql", lambda *args, **kwargs: {"correct": True, "ok": True})
    monkeypatch.setattr(probe, "rollout_summary", lambda state, scored, seed, i:
                        {k: v for k, v in rollout("q0", i).items() if k not in {"id", "db_id"}})
    calls = []
    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("simulated interruption")
        return {}
    monkeypatch.setattr(probe, "run_episode", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        probe.main()
    journal = trace / "rollouts.jsonl"
    assert len(journal.read_text().splitlines()) == 3
    calls.clear()
    monkeypatch.setattr(probe, "run_episode", lambda *args, **kwargs: calls.append(1) or {})
    probe.main()
    assert len(calls) == 5
    assert len(journal.read_text().splitlines()) == 8
    assert len(json.loads(out.with_suffix(".jsonl").read_text())["rollouts"]) == 8
    data.write_text(data.read_text().replace('"question": "q"', '"question": "changed"'))
    with pytest.raises(SystemExit, match="resume provenance mismatch"):
        probe.main()
    assert len(journal.read_text().splitlines()) == 8
