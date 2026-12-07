import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/stage5_eval_test1534.sh"


def run(tmp_path, extra, *args):
    env = {k: v for k, v in os.environ.items() if k not in {"CONFIRM", "OVERWRITE", "EVAL_DIR", "DATA"}}
    fake_env = tmp_path / "empty_env.sh"
    fake_env.write_text("")
    data = tmp_path / "fake.jsonl"
    data.write_text('{"id":"fake"}\n')
    env.update({"SQLRL_VERL_ENV": str(fake_env), "DATA": str(data), "EVAL_DIR": str(tmp_path / "out"),
                "CARDS": "0,1,2,3", "NUM_SHARDS": "4", "DRY_RUN": "1", **extra})
    return subprocess.run(["bash", "--noprofile", "--norc", str(SCRIPT), *args],
                          cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)


def test_requires_confirmation_before_environment_or_data(tmp_path):
    result = run(tmp_path, {}, "base")
    assert result.returncode != 0 and "without CONFIRM=1" in result.stderr


def test_fake_data_dry_run_does_not_evaluate(tmp_path):
    result = run(tmp_path, {"CONFIRM": "1"}, "base")
    assert result.returncode == 0
    assert result.stdout.count("[dry-run]") == 4
    assert not list((tmp_path / "out").glob("*.jsonl"))


def test_grpo_v2_requires_valid_frozen_manifest(tmp_path):
    result = run(tmp_path, {"CONFIRM": "1", "GRPO_V2_MANIFEST": str(tmp_path / "missing.json")}, "grpo_v2")
    assert result.returncode != 0 and "missing.json" in result.stderr


def test_final_test_refuses_overwrite(tmp_path):
    result = run(tmp_path, {"CONFIRM": "1", "OVERWRITE": "1"}, "base")
    assert result.returncode != 0 and "refusing to overwrite" in result.stderr


def test_v2_cannot_rerun_baseline_arms(tmp_path):
    result = run(tmp_path, {"CONFIRM": "1"}, "grpo_v2", "base")
    assert result.returncode != 0 and "must be run alone" in result.stderr
