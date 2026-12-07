"""CPU-only checks for the SFT checkpoint/resume helpers.

These cover the pure helpers that decide which checkpoint to resume, where in
the data stream to restart, and how old training states are rotated away.
"""
import json

import pytest

from e1_alignment.train_full import (
    find_resume_checkpoint,
    plan_resume,
    prune_training_states,
    read_checkpoint_meta,
)


def make_ckpt(root, name, step=None, state=False, hf=False, meta=None):
    path = root / name
    path.mkdir(parents=True)
    if state:
        (path / "training_state.pt").write_bytes(b"fp32")
    if hf:
        (path / "hf_model").mkdir()
        (path / "hf_model" / "config.json").write_text("{}", encoding="utf-8")
    if meta is not None:
        (path / "checkpoint_meta.json").write_text(
            json.dumps(meta), encoding="utf-8")
    return path


def test_read_checkpoint_meta_missing_or_broken(tmp_path):
    assert read_checkpoint_meta(tmp_path / "nope") == {}
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "checkpoint_meta.json").write_text("{not json", encoding="utf-8")
    assert read_checkpoint_meta(broken) == {}


def test_read_checkpoint_meta_roundtrip(tmp_path):
    path = make_ckpt(tmp_path, "epoch_1", step=10,
                     meta={"step": 10, "epoch": 1})
    assert read_checkpoint_meta(path)["step"] == 10


def test_find_resume_checkpoint_empty(tmp_path):
    assert find_resume_checkpoint(tmp_path / "missing") == (None, False)
    assert find_resume_checkpoint(tmp_path) == (None, False)
    # A directory with neither a state nor a complete HF export is ignored.
    make_ckpt(tmp_path, "epoch_1")
    (tmp_path / "epoch_2" / "hf_model").mkdir(parents=True)
    assert find_resume_checkpoint(tmp_path) == (None, False)


def test_find_resume_checkpoint_prefers_state_over_newer_hf(tmp_path):
    # An exact fp32 state wins over a later HF-only mid-run export, because
    # resuming from it restores the optimizer and the exact data position.
    state = make_ckpt(tmp_path, "epoch_1", step=225, state=True, hf=True,
                      meta={"step": 225, "epoch": 1})
    make_ckpt(tmp_path, "step_0325", step=325, hf=True,
              meta={"step": 325, "epoch": 2})
    assert find_resume_checkpoint(tmp_path) == (state, True)


def test_find_resume_checkpoint_newest_state_wins(tmp_path):
    make_ckpt(tmp_path, "epoch_1", step=225, state=True,
              meta={"step": 225, "epoch": 1})
    newest = make_ckpt(tmp_path, "epoch_2", step=450, state=True,
                       meta={"step": 450, "epoch": 2})
    assert find_resume_checkpoint(tmp_path) == (newest, True)


def test_find_resume_checkpoint_hf_fallback(tmp_path):
    only_hf = make_ckpt(tmp_path, "epoch_1", step=100, hf=True,
                        meta={"step": 100, "epoch": 1})
    assert find_resume_checkpoint(tmp_path) == (only_hf, False)


def test_find_resume_checkpoint_tolerates_unreadable_step(tmp_path):
    path = make_ckpt(tmp_path, "epoch_1", state=True,
                     meta={"step": None, "epoch_index": 0,
                           "batches_in_epoch": 10})
    assert find_resume_checkpoint(tmp_path) == (path, True)


def test_plan_resume_noop_when_epoch_boundary(tmp_path):
    ckpt = tmp_path / "epoch_1"
    meta = {"step": 100, "epoch_index": 0, "batches_in_epoch": 225}
    assert plan_resume(ckpt, meta, 225) == (1, 0, 100)


def test_plan_resume_mid_epoch_keeps_offset(tmp_path):
    ckpt = tmp_path / "epoch_1"
    meta = {"step": 18, "epoch_index": 1, "batches_in_epoch": 37}
    assert plan_resume(ckpt, meta, 225) == (1, 37, 18)


def test_plan_resume_legacy_epoch_checkpoint(tmp_path):
    ckpt = tmp_path / "epoch_2"
    assert plan_resume(ckpt, {"step": 450, "epoch": 2}, 225) == (2, 0, 450)


def test_plan_resume_legacy_mid_epoch_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        plan_resume(tmp_path / "step_0100", {"step": 100}, 225)


def test_plan_resume_unreadable_position_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        plan_resume(tmp_path / "epoch_1",
                    {"epoch_index": None, "batches_in_epoch": 3}, 225)


def test_plan_resume_zero_length_epoch(tmp_path):
    meta = {"step": 0, "epoch_index": 0, "batches_in_epoch": 0}
    assert plan_resume(tmp_path / "epoch_1", meta, 0) == (0, 0, 0)


def test_prune_training_states_keeps_only_newest(tmp_path):
    for name, step in (("epoch_1", 225), ("epoch_2", 450), ("epoch_3", 675)):
        make_ckpt(tmp_path, name, step=step, state=True, hf=True,
                  meta={"step": step})
    stale_tmp = tmp_path / "epoch_2" / "training_state.pt.tmp"
    stale_tmp.write_bytes(b"partial")
    prune_training_states(tmp_path, tmp_path / "epoch_3")
    assert not (tmp_path / "epoch_1" / "training_state.pt").exists()
    assert not (tmp_path / "epoch_2" / "training_state.pt").exists()
    assert (tmp_path / "epoch_3" / "training_state.pt").is_file()
    assert not stale_tmp.exists()
    # HF exports survive rotation: they are the evaluation checkpoints.
    for name in ("epoch_1", "epoch_2", "epoch_3"):
        assert (tmp_path / name / "hf_model" / "config.json").is_file()
