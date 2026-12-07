import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SPEC = importlib.util.spec_from_file_location("sprint_training_summary", Path(__file__).resolve().parents[1] / "scripts/stage5_summarize_training.py")
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)

LOG = """step:1 - ds/underfilled:True - ds/underfilled_batches:1 - ds/generated_tokens:100 - op_inject/groups_injected:1
step:1 - ds/underfilled:False - ds/underfilled_batches:1 - ds/generated_tokens:200 - actor/entropy:0.04 - actor/kl_loss:0.01 - actor/kl_coef:0.001 - actor/grad_norm:0.5 - ds/filter_rate:0.5 - op_inject/groups_injected:2
step:2 - ds/underfilled:False - ds/underfilled_batches:1 - ds/generated_tokens:300 - actor/entropy:0.03 - actor/kl_loss:0.02 - actor/kl_coef:0.001 - actor/grad_norm:0.6 - ds/filter_rate:0.4 - op_inject/groups_injected:0
"""


def test_distinguishes_retry_from_same_step_update():
    updates, retries = training.parse_events(LOG)
    result = training.summarize(updates, retries, 2)
    assert result["optimizer_updates"] == 2
    assert result["underfilled_attempts"] == 1
    assert result["sampling_tokens_all_attempts"] == 600
    assert result["injected_groups_in_successful_sampling_attempts"] == 2
    assert result["injected_groups_underfilled_attempts"] == 1


def test_duplicate_update_and_missing_retry_fail():
    with pytest.raises(ValueError, match="duplicate"):
        training.parse_events(LOG + LOG.splitlines()[1] + "\n")
    updates, retries = training.parse_events(LOG)
    with pytest.raises(ValueError, match="retry count mismatch"):
        training.summarize(updates, [], 2)


def test_cli_smoke(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(LOG)
    output = tmp_path / "out"
    subprocess.run([sys.executable, "-I", str(SPEC.origin), "--log", str(log),
                    "--out-dir", str(output), "--expected-steps", "2"],
                   check=True, text=True, capture_output=True)
    assert json.loads((output / "training_summary.json").read_text())["underfilled_attempts"] == 1
    assert len((output / "training_updates.csv").read_text().splitlines()) == 3


def test_appended_restart_resets_counter_even_without_a_decrease():
    header = 'ALGO=dapo TRAINER=dapo_ds MODEL=example STEPS=250\n'
    resumed = (
        'step:3 - ds/underfilled:True - ds/underfilled_batches:1\n'
        'step:3 - ds/underfilled:False - ds/underfilled_batches:1 - actor/entropy:0.04 - actor/kl_loss:0.01 - actor/kl_coef:0.001 - actor/grad_norm:0.5 - ds/filter_rate:0.5\n'
        'step:4 - ds/underfilled:False - ds/underfilled_batches:1 - actor/entropy:0.04 - actor/kl_loss:0.01 - actor/kl_coef:0.001 - actor/grad_norm:0.5 - ds/filter_rate:0.5\n'
    )
    updates, retries = training.parse_events(header + LOG + header + resumed)
    result = training.summarize(updates, retries, 4)
    assert result['underfilled_attempts'] == 2
    assert result['underfilled_attempts_by_session'] == {0: 1, 1: 1}
    assert [r['session'] for r in retries] == [0, 1]


def test_restart_missing_retry_is_not_hidden_by_counter_reset():
    header = 'ALGO=dapo TRAINER=dapo_ds MODEL=example\n'
    resumed = 'step:3 - ds/underfilled:False - ds/underfilled_batches:1 - actor/entropy:0.04 - actor/kl_loss:0.01 - actor/kl_coef:0.001 - actor/grad_norm:0.5 - ds/filter_rate:0.5\n'
    updates, retries = training.parse_events(header + LOG + header + resumed)
    with pytest.raises(ValueError, match='retry count mismatch.*session=1'):
        training.summarize(updates, retries, 3)


def test_expected_250_steps_across_restart(tmp_path):
    header = 'ALGO=dapo TRAINER=dapo_ds MODEL=example\n'
    line = 'step:{} - ds/underfilled:False - ds/underfilled_batches:0 - actor/entropy:0.04 - actor/kl_loss:0.01 - actor/kl_coef:0.001 - actor/grad_norm:0.5 - ds/filter_rate:0.5\n'
    log = tmp_path / 'resumed.log'
    log.write_text(header + ''.join(line.format(i) for i in range(1, 151)) + header + ''.join(line.format(i) for i in range(151, 251)))
    output = tmp_path / 'out'
    subprocess.run([sys.executable, '-I', str(SPEC.origin), '--log', str(log), '--out-dir', str(output),
                    '--expected-steps', '250'], check=True, capture_output=True, text=True)
    summary = json.loads((output / 'training_summary.json').read_text())
    assert summary['optimizer_updates'] == 250 and summary['last_step'] == 250
