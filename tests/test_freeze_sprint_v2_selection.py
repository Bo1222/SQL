import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("frozen_v2", Path(__file__).resolve().parents[1] / "scripts/stage5_freeze_selection.py")
frozen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frozen)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    out = tmp_path / "eval"
    run = tmp_path / "run"
    val = tmp_path / "val.jsonl"
    baseline = tmp_path / "baseline/eval"
    for path in (out, baseline):
        path.mkdir(parents=True)
    monkeypatch.setattr(frozen, "EVAL", out)
    monkeypatch.setattr(frozen, "RUN", run)
    monkeypatch.setattr(frozen, "VAL", val)
    monkeypatch.setattr(frozen, "BASELINE", baseline)
    model = run / "global_step_50/actor/huggingface"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"checkpoint")
    val.write_text("{}\n")
    greedy = out / "grpo_v2_step50_val300_greedy.jsonl"
    g8 = out / "grpo_v2_step50_val300_g8.jsonl"
    candidate = out / "grpo_v2_step50_candidate177_g8.jsonl"
    base_greedy = baseline / "standard_step200_val300_greedy.jsonl"
    base_g8 = baseline / "standard_step200_val300_g8.jsonl"
    base_candidate = baseline.parent / "opd/candidate_g8_step300/candidate_g8_step300.jsonl"
    base_candidate.parent.mkdir(parents=True)
    for p in (greedy, g8, candidate, base_greedy, base_g8, base_candidate):
        p.write_text(p.name + "\n")
    selection = {"status": "selected", "selected_step": 50,
                 "ranked_checkpoints": [{"step": 50, "greedy_path": str(greedy), "g8_path": str(g8), "greedy_sha256": frozen.sha(greedy),
                                          "g8_sha256": frozen.sha(g8)}]}
    (out / "selection_final.json").write_text(json.dumps(selection))
    monkeypatch.setattr(frozen.selector, "select", lambda *args, **kwargs: selection)
    pair = {"dataset": "Val300", "runs": {"grpo_v1": {"n": 300, "sha256": frozen.sha(base_greedy)},
                                           "grpo_v2": {"n": 300, "sha256": frozen.sha(greedy)}}}
    (out / "val300_paired.json").write_text(json.dumps(pair))
    for name, reference, size, b, v in (("val300_g8_behavior.json", "grpo_v1", 300, base_g8, g8),
                                         ("candidate177_paired.json", "step300", 177, base_candidate, candidate)):
        content = {"reference": reference, "runs": [{"name": reference, "questions": size, "sha256": frozen.sha(b)},
                                                    {"name": "grpo_v2", "questions": size, "sha256": frozen.sha(v)}]}
        (out / name).write_text(json.dumps(content))
    vote = {"questions": 300, "inputs": {str(greedy.resolve()): frozen.sha(greedy),
                                          str(g8.resolve()): frozen.sha(g8), str(val.resolve()): frozen.sha(val)},
            "code_sha256": {name: frozen.sha(frozen.ROOT / name) for name in
                            ("scripts/eval_exec_vote.py", "tools/sql_worker.py", "tools/sql_execute.py", "reward/bird_ex_reward.py")}}
    (out / "exec_vote_val300.json").write_text(json.dumps(vote))
    (out / "val300_sql_behavior.json").write_text("{}")
    return out, model


def test_freeze_and_verify_detect_checkpoint_change(evidence, tmp_path):
    out, model = evidence
    manifest = tmp_path / "freeze.json"
    frozen.freeze(manifest, "Compared Val300 greedy, G8 and v1 baseline.")
    assert frozen.verify(manifest) == str(model.resolve())
    with pytest.raises(FileExistsError):
        frozen.freeze(manifest, "Reviewed comparison")
    (model / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checkpoint files changed"):
        frozen.verify(manifest)


def test_freeze_requires_review_and_complete_evidence(evidence, tmp_path):
    out, _ = evidence
    with pytest.raises(ValueError, match="reason"):
        frozen.freeze(tmp_path / "freeze.json", " ")
    (out / "candidate177_paired.json").unlink()
    with pytest.raises(ValueError, match="evidence missing"):
        frozen.freeze(tmp_path / "freeze.json", "Reviewed comparison")


def test_frozen_record_changes_are_rejected(evidence, tmp_path):
    out, _ = evidence
    manifest = tmp_path / "freeze.json"
    frozen.freeze(manifest, "Reviewed comparison")
    with (out / "grpo_v2_step50_val300_g8.jsonl").open("a") as handle:
        handle.write("changed\n")
    with pytest.raises(ValueError, match="evidence changed"):
        frozen.verify(manifest)


def test_relative_cli_paths_pass_real_selection_and_freeze(evidence, tmp_path, monkeypatch):
    """Relative CLI inputs survive both selector recomputation and vote evidence lookup."""
    import subprocess
    import sys

    out, model = evidence
    val, baseline = frozen.VAL, frozen.BASELINE
    greedy = out / 'grpo_v2_step50_val300_greedy.jsonl'
    g8 = out / 'grpo_v2_step50_val300_g8.jsonl'
    base_g8 = baseline / 'standard_step200_val300_g8.jsonl'
    vote = out / 'exec_vote_val300.json'
    data = [{'id': str(i), 'db_id': 'db', 'gold_sql': 'select 1', 'db_path': 'unused'} for i in range(300)]
    def write_rows(path, rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_rows(val, data)
    write_rows(greedy, [{**r, 'correct': True, 'sql_executes': 1,
                         'segments': [{'kind': 'action', 'ids': [151645]}]} for r in data])
    rollouts = [{'correct': True, 'sql_executes': 1, 'infrastructure_error': False,
                 'final_sql': 'select 1'} for _ in range(8)]
    write_rows(g8, [{**r, 'n': 8, 'rollouts': rollouts} for r in data])
    base_g8.write_bytes(g8.read_bytes())
    base_g8.with_suffix('.json').write_text(json.dumps({'sha256': frozen.sha(base_g8)}))
    data_hash = frozen.sha(val)
    greedy.with_suffix('.json').write_text(json.dumps({'model': str(model), 'data_sha256': data_hash,
                                                        'runtime_contract': 'A-e1.2-typed-v1', 'score_mode': 'bird_set'}))
    g8.with_suffix('.json').write_text(json.dumps({'provenance': {'model': str(model), 'data_sha256': data_hash,
                                                                   'contract': 'A-e1.2-typed-v1'}}))

    vote_spec = importlib.util.spec_from_file_location('test_vote_cli', frozen.ROOT / 'scripts/eval_exec_vote.py')
    vote_module = importlib.util.module_from_spec(vote_spec); vote_spec.loader.exec_module(vote_module)
    def fake_question(group, data_row, greedy_row, timeout):
        return {'id': group['id'], 'correct': True, 'greedy_correct': True,
                'pass@1_bounds': [1.0, 1.0], 'pass@8_bounds': [True, True],
                'infrastructure_errors': 0, 'fallback': False, 'failed_candidates': 0,
                'scoring_disagreement': False}
    monkeypatch.setattr(vote_module, 'evaluate_question', fake_question)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['eval_exec_vote.py', '--data', 'val.jsonl',
                                     '--greedy', str(greedy.relative_to(tmp_path)),
                                     '--g8', str(g8.relative_to(tmp_path)), '--out', str(vote.relative_to(tmp_path))])
    vote_module.main()
    vote_report = json.loads(vote.read_text())
    assert set(vote_report['inputs']) == {str(p.resolve()) for p in (val, greedy, g8)}

    selector_path = frozen.ROOT / 'scripts/stage5_select_checkpoint.py'
    selection_path = out / 'selection_final.json'
    subprocess.run([sys.executable, '-I', str(selector_path), '--data', 'val.jsonl',
                    '--greedy', f'50={greedy.relative_to(tmp_path)}', '--g8', f'50={g8.relative_to(tmp_path)}',
                    '--vote', f'50={vote.relative_to(tmp_path)}', '--baseline-g8', str(base_g8.relative_to(tmp_path)),
                    '--out', str(selection_path.relative_to(tmp_path))], check=True, capture_output=True, text=True)
    selection = json.loads(selection_path.read_text())
    assert selection['data'] == str(val.resolve()) and selection['baseline_g8'] == str(base_g8.resolve())
    ranked = selection['ranked_checkpoints'][0]
    assert [ranked[k] for k in ('greedy_path', 'g8_path', 'vote_path')] == [str(p.resolve()) for p in (greedy, g8, vote)]

    pair_path = out / 'val300_paired.json'
    pair = json.loads(pair_path.read_text()); pair['runs']['grpo_v2']['sha256'] = frozen.sha(greedy)
    pair_path.write_text(json.dumps(pair))
    grouped_path = out / 'val300_g8_behavior.json'
    grouped = json.loads(grouped_path.read_text())
    for run in grouped['runs']:
        run['sha256'] = frozen.sha(base_g8 if run['name'] == 'grpo_v1' else g8)
    grouped_path.write_text(json.dumps(grouped))
    selector_spec = importlib.util.spec_from_file_location('real_selector', selector_path)
    real_selector = importlib.util.module_from_spec(selector_spec); selector_spec.loader.exec_module(real_selector)
    monkeypatch.setattr(frozen, 'selector', real_selector)
    manifest = tmp_path / 'relative_freeze.json'
    frozen.freeze(manifest, 'Reviewed synthetic relative-path evidence')
    assert frozen.verify(manifest) == str(model.resolve())
