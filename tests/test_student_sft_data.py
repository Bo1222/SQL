import json
from pathlib import Path

import pytest
import torch

from e1_alignment.provenance import (
    GOLD_CONSTRUCTED,
    RAW_SUCCESS,
    TEACHER_OPD,
    TEACHER_VERIFIED,
    build_provenance,
)
from e1_alignment.rebuild.training_math import backward_window, supervised_tokens
from e1_alignment.dataset import (
    SFTDataError,
    StudentDataset,
    extract_ids_and_mask,
    load_examples,
    validate_example,
)


def provenance():
    return build_provenance(
        source=RAW_SUCCESS,
        generation_mode="n1_greedy",
        model_path="m",
        model_fingerprint="f" * 64,
        runtime_fingerprint="r" * 64,
        retrieval_version="E1.1",
        prompt_mode="query",
        observation_mode="compact",
        split="sft_train",
        final_ex=True,
        final_ex_source="gold_scoring",
    )


def pilot_provenance():
    return build_provenance(
        source=GOLD_CONSTRUCTED,
        generation_mode="synthetic_schema_linking",
        model_path=None,
        model_fingerprint=None,
        runtime_fingerprint="r" * 64,
        retrieval_version="E1.2",
        prompt_mode="query",
        observation_mode="compact_v2",
        split="sft_pilot_train",
        final_ex=True,
        final_ex_source="gold_scoring",
        gold_used_for_construction=True,
        pilot_authorized=True,
        pilot_name="schema-linking-100",
        origin_source="synthetic_gold_schema_linking",
    )


def teacher_provenance():
    return build_provenance(
        source=TEACHER_VERIFIED,
        generation_mode="teacher_trace",
        model_path="WAIC-GLM-5.3-Flash",
        model_fingerprint="",
        runtime_fingerprint="r" * 64,
        retrieval_version="E1.2",
        prompt_mode="query",
        observation_mode="compact_v2",
        split="teacher_pilot_train",
        final_ex=True,
        final_ex_source="gold_scoring",
        pilot_authorized=True,
        pilot_name="teacher-sft-pilot-113",
        teacher_model="WAIC-GLM-5.3-Flash",
        teacher_trace_id="q1#s0",
    )


def teacher_record():
    record = new_record()
    record.update({
        "verified": True,
        "training_eligible": False,
        "training_only": True,
        "pilot_eligible": True,
        "audit_status": "train_eligible",
        "label_status": "label_clean",
        "label_disposition": "train_eligible",
        "label_rule": None,
        "label_evidence_conflicts": [],
        "original_label_modified": False,
        "contamination_clear": True,
        "runtime_contract": "A-e1.2-typed-v1",
        "teacher_model": "WAIC-GLM-5.3-Flash",
    })
    record["provenance"] = teacher_provenance()
    return record


def new_record():
    return {
        "id": "q1",
        "final_ex": True,
        "final_sql": "SELECT 1",
        "provenance": provenance(),
        "trajectory": {
            "input_ids": [1, 2, 3, 4, 5, 6],
            "loss_mask": [0, 0, 1, 1, 0, 1],
            "segments": [
                {"kind": "prompt", "ids": [1, 2], "text": "p"},
                {"kind": "action", "ids": [3, 4], "text": "a1"},
                {"kind": "observation", "ids": [5], "text": "o"},
                {"kind": "action", "ids": [6], "text": "a2"},
            ],
        },
    }


def segment_record():
    return {
        "id": "old",
        "final_ex": True,
        "trajectory": {
            "segments": [
                {"kind": "prompt", "ids": [1, 2], "text": "p", "supervise": False},
                {"kind": "action", "ids": [3], "text": "failed", "supervise": False},
                {"kind": "observation", "ids": [4], "text": "o", "supervise": False},
                {"kind": "action", "ids": [5, 6], "text": "ok", "supervise": True},
            ]
        },
    }


def test_stored_loss_mask_is_used():
    ids, mask, source = extract_ids_and_mask(new_record())
    assert source == "trajectory.loss_mask"
    assert ids == [1, 2, 3, 4, 5, 6]
    assert mask == [0, 0, 1, 1, 0, 1]


def test_segment_fallback_never_supervises_all_actions():
    ids, mask, source = extract_ids_and_mask(segment_record())
    assert source == "segment.supervise"
    assert mask == [0, 0, 0, 0, 1, 1]


def test_validate_example_preserves_mask():
    row = validate_example(new_record(), max_context=10)
    assert row["mask_source"] == "trajectory.loss_mask"
    assert row["supervised_tokens"] == 3


def test_rejects_prompt_supervision():
    record = new_record()
    record["trajectory"]["loss_mask"][0] = 1
    with pytest.raises(SFTDataError):
        validate_example(record, max_context=10)


def test_rejects_all_zero_mask():
    record = new_record()
    record["trajectory"]["loss_mask"] = [0] * 6
    with pytest.raises(SFTDataError):
        validate_example(record, max_context=10)


def test_rejects_length_mismatch():
    record = new_record()
    record["trajectory"]["loss_mask"] = [0, 0, 1]
    with pytest.raises(SFTDataError):
        validate_example(record, max_context=10)


def test_rejects_mask_disagreeing_with_segment_supervision():
    record = segment_record()
    record["trajectory"]["segments"][1]["supervise"] = True
    # The fallback mask follows segment supervision, so this is consistent;
    # construct a stored-mask record that contradicts a known supervise flag.
    record["trajectory"]["input_ids"] = [1, 2, 3, 4, 5, 6]
    record["trajectory"]["loss_mask"] = [0, 0, 0, 0, 1, 1]
    with pytest.raises(SFTDataError):
        validate_example(record, max_context=10)


def test_rejects_gold_when_trainable_required():
    record = new_record()
    record["provenance"]["source"] = "gold_constructed"
    record["provenance"]["trainable"] = False
    record["provenance"]["final_ex_source"] = "inherited_legacy"
    record["provenance"]["generation_mode"] = "legacy_replay"
    record["provenance"]["split"] = None
    with pytest.raises(Exception):
        validate_example(record, max_context=10, require_trainable=True)


def test_pilot_gold_record_needs_explicit_gate():
    record = new_record()
    record.update({"synthetic": True, "training_only": True, "label_status": "label_clean"})
    record["provenance"] = pilot_provenance()
    with pytest.raises(Exception):
        validate_example(record, max_context=10, require_trainable=True)
    row = validate_example(record, max_context=10, require_trainable=True,
                           allow_pilot_gold=True)
    assert row["provenance_source"] == GOLD_CONSTRUCTED


def test_teacher_pilot_record_needs_explicit_gate():
    record = teacher_record()
    with pytest.raises(Exception):
        validate_example(record, max_context=10, require_trainable=True)
    row = validate_example(record, max_context=10, require_trainable=True,
                           allow_teacher_pilot=True)
    assert row["provenance_source"] == TEACHER_VERIFIED
    assert row["supervised_tokens"] == 3


def test_teacher_gate_does_not_admit_gold_constructed(tmp_path):
    record = new_record()
    record.update({"synthetic": True, "training_only": True, "label_status": "label_clean"})
    record["provenance"] = pilot_provenance()
    with pytest.raises(Exception):
        validate_example(record, max_context=10, require_trainable=True,
                         allow_teacher_pilot=True)


def test_load_examples_teacher_gate(tmp_path):
    path = tmp_path / "teacher.jsonl"
    path.write_text(json.dumps(teacher_record()) + "\n", encoding="utf-8")
    rows, excluded = load_examples(path, max_context=10, require_trainable=True,
                                   allow_teacher_pilot=True)
    assert len(rows) == 1 and not excluded
    rows, excluded = load_examples(path, max_context=10, require_trainable=True)
    assert not rows and len(excluded) == 1


def test_pilot_gate_still_rejects_raw_failure(tmp_path):
    bad = new_record()
    bad["id"] = "failure"
    bad["provenance"] = build_provenance(
        source="raw_failure", generation_mode="n4_sample", model_path="m",
        model_fingerprint="f" * 64, runtime_fingerprint="r" * 64,
        retrieval_version="E1.1", prompt_mode="query", observation_mode="compact",
        split="sft_train", final_ex=False, final_ex_source="gold_scoring")
    good = new_record()
    good.update({"synthetic": True, "training_only": True, "label_status": "label_clean"})
    good["provenance"] = pilot_provenance()
    path = tmp_path / "mixed.jsonl"
    path.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    rows, excluded = load_examples(path, max_context=10, require_trainable=True,
                                   allow_pilot_gold=True)
    assert len(rows) == 1
    assert [item["id"] for item in excluded] == ["failure"]
    rows, excluded = load_examples(path, max_context=10, require_trainable=True)
    assert not rows and len(excluded) == 2


def test_dataset_labels_hide_masked_tokens():
    row = validate_example(new_record(), max_context=10)
    dataset = StudentDataset([row])
    item = dataset[0]
    assert item["labels"].tolist() == [-100, -100, 3, 4, -100, 6]


def test_backward_window_is_token_weighted():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(2.0))

    def loss_fn(model, batch):
        return model.w * batch["x"]

    batches = [
        {"labels": torch.tensor([[0, 1, 1]]), "x": torch.tensor(3.0)},
        {"labels": torch.tensor([[0, -100, 1]]), "x": torch.tensor(5.0)},
    ]
    counts = [supervised_tokens(b) for b in batches]
    assert counts == [2, 1]
    model = Tiny()
    loss, total = backward_window(model, batches, loss_fn)
    weighted_x = (2 / 3) * 3.0 + (1 / 3) * 5.0
    assert total == 3
    assert abs(loss - 2.0 * weighted_x) < 1e-6
    assert abs(float(model.w.grad) - weighted_x) < 1e-6


def test_load_examples_reports_exclusions(tmp_path):
    good = new_record()
    bad = new_record()
    bad["id"] = "bad"
    bad["trajectory"]["loss_mask"] = [0] * 6
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    rows, excluded = load_examples(path, max_context=10)
    assert len(rows) == 1
    assert len(excluded) == 1
    assert excluded[0]["id"] == "bad"


def test_backward_window_loss_scale():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(2.0))

    def loss_fn(model, batch):
        return model.w * batch["x"]

    batches = [
        {"labels": torch.tensor([[0, 1, 1]]), "x": torch.tensor(3.0)},
        {"labels": torch.tensor([[0, -100, 1]]), "x": torch.tensor(5.0)},
    ]
    model = Tiny()
    loss, total = backward_window(model, batches, loss_fn, loss_scale=2.0)
    weighted_x = (2 / 3) * 3.0 + (1 / 3) * 5.0
    assert total == 3
    assert abs(float(model.w.grad) - 2.0 * weighted_x) < 1e-6
    assert abs(loss - 2.0 * 2.0 * weighted_x) < 1e-6


def teacher_opd_record():
    return {
        "id": "q1#r0#a1",
        "question_id": "q1",
        "supervision_policy": "teacher_opd",
        "teacher_final_sql": "SELECT 1",
        "token_count": 5,
        "supervised_tokens": 2,
        "training_eligible": True,
        "training_only": True,
        "audit_status": "train_eligible",
        "trajectory": {"input_ids": [1, 2, 3, 4, 5],
                       "loss_mask": [0, 0, 0, 1, 1]},
        "provenance": {"source": TEACHER_OPD,
                       "generation_mode": "teacher_opd",
                       "trainable": False},
    }


def test_teacher_opd_record_needs_explicit_gate():
    record = teacher_opd_record()
    with pytest.raises(Exception):
        validate_example(record, max_context=10, require_trainable=True)
    row = validate_example(record, max_context=10, require_trainable=True,
                           allow_teacher_opd=True)
    assert row["provenance_source"] == TEACHER_OPD
    assert row["supervised_tokens"] == 2
    assert row["input_ids"] == [1, 2, 3, 4, 5]
    assert row["loss_mask"] == [0, 0, 0, 1, 1]


def test_teacher_opd_gate_rejects_unaudited_row(tmp_path):
    path = tmp_path / "opd.jsonl"
    record = teacher_opd_record()
    record["training_eligible"] = False
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    rows, excluded = load_examples(path, max_context=10, require_trainable=True,
                                   allow_teacher_opd=True)
    assert not rows and len(excluded) == 1
    assert "training_eligible" in excluded[0]["reason"]
