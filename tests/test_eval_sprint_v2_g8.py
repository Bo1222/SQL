import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("sprint_g8", Path(__file__).resolve().parents[1] / "scripts/stage5_eval_g8.py")
g8 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g8)


def test_expected_partition_rejects_duplicates(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps({"id": str(i)}) + "\n" for i in range(9)))
    assert g8.expected_ids(data) == [{"0", "4", "8"}, {"1", "5"}, {"2", "6"}, {"3", "7"}]
    data.write_text(data.read_text() + '{"id":"0"}\n')
    with pytest.raises(ValueError, match="unique"):
        g8.expected_ids(data)


def test_shard_resume_validates_provenance_and_coverage(tmp_path):
    path = tmp_path / "shard_0.json"
    model = tmp_path / "model"
    model.mkdir()
    info = {"model": str(model), "data_sha256": "abc"}
    summary = {"runtime_contract": g8.CONTRACT, "model": str(model), "data_sha256": "abc",
               "shard_index": 0, "num_shards": 4, "n": 8, "seed": 0,
               "temperature": 1.0, "top_p": 1.0, "questions": 1}
    path.write_text(json.dumps(summary))
    records = [{"id": "q0", "n": 8, "rollouts": [{"action_end_tokens": [151645]} for _ in range(8)]}]
    path.with_suffix(".jsonl").write_text(json.dumps(records[0]) + "\n")
    assert g8.complete_shard(path, info, 0, {"q0"})
    assert not g8.complete_shard(path, info, 0, {"other"})
    records[0]["rollouts"][0]["action_end_tokens"] = [42]
    path.with_suffix(".jsonl").write_text(json.dumps(records[0]) + "\n")
    assert not g8.complete_shard(path, info, 0, {"q0"})
    records[0]["rollouts"][0]["action_end_tokens"] = [151645]
    path.with_suffix(".jsonl").write_text(json.dumps(records[0]) + "\n")
    summary["data_sha256"] = "different"
    path.write_text(json.dumps(summary))
    assert not g8.complete_shard(path, info, 0, {"q0"})
