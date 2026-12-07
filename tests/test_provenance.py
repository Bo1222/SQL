import copy
import json
from pathlib import Path

import pytest

from e1_alignment.provenance import (
    GOLD_CONSTRUCTED,
    LEGACY_MODEL_REPLAY,
    RAW_FAILURE,
    RAW_SUCCESS,
    SELF_REPAIR_FAILURE,
    SELF_REPAIR_SUCCESS,
    TEACHER_OPD,
    TEACHER_VERIFIED,
    ProvenanceError,
    audit_records,
    build_legacy_provenance,
    build_provenance,
    ensure_pilot_trainable,
    ensure_teacher_opd_trainable,
    ensure_teacher_pilot_trainable,
    ensure_trainable,
    finalize_provenance,
)


def make_provenance(source=RAW_SUCCESS, **overrides):
    payload = dict(
        source=source,
        generation_mode="n1_greedy",
        model_path="artifacts/checkpoints/step_600_merged",
        model_fingerprint="m" * 64,
        runtime_fingerprint="r" * 64,
        retrieval_version="E1",
        prompt_mode="query",
        observation_mode="compact",
        split="sft_train",
        final_ex=True,
        final_ex_source="gold_scoring",
        sample_index=0,
        parent_trajectory_id=None,
        repair_round=0,
        gold_used_for_construction=False,
        tool_replay=False,
    )
    payload.update(overrides)
    return build_provenance(**payload)


def make_record(provenance, final_ex=True, final_sql="SELECT 1"):
    return {"id": "q1", "final_ex": final_ex, "final_sql": final_sql,
            "provenance": provenance}


def make_pilot_provenance(**overrides):
    payload = dict(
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
    payload.update(overrides)
    return build_provenance(**payload)


def make_pilot_record(provenance):
    return {"id": "pilot1", "final_ex": True, "final_sql": "SELECT 1",
            "synthetic": True, "training_only": True, "label_status": "label_clean",
            "provenance": provenance}


def make_teacher_provenance(**overrides):
    payload = dict(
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
        gold_used_for_construction=False,
        pilot_authorized=True,
        pilot_name="teacher-sft-pilot-113",
        teacher_model="WAIC-GLM-5.3-Flash",
        teacher_trace_id="q1#s0",
    )
    payload.update(overrides)
    return build_provenance(**payload)


def make_teacher_record(provenance=None, **overrides):
    record = {
        "id": "q1#s0#step1",
        "final_ex": True,
        "final_sql": None,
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
        "provenance": provenance or make_teacher_provenance(),
    }
    record.update(overrides)
    return record


def test_raw_success_is_trainable():
    prov = make_provenance()
    assert prov["trainable"] is True
    ensure_trainable(make_record(prov))


def test_raw_success_rejects_false_final_ex():
    with pytest.raises(ProvenanceError):
        make_provenance(final_ex=False)


def test_self_repair_requires_parent_and_round():
    with pytest.raises(ProvenanceError):
        make_provenance(source=SELF_REPAIR_SUCCESS)
    prov = make_provenance(source=SELF_REPAIR_SUCCESS,
                           generation_mode="prefix_repair",
                           parent_trajectory_id="parent-1", repair_round=1)
    assert prov["trainable"] is True


def test_gold_constructed_is_not_trainable():
    prov = make_provenance(source=GOLD_CONSTRUCTED, generation_mode="legacy_replay",
                           final_ex_source="inherited_legacy", split=None,
                           model_path=None, model_fingerprint=None,
                           runtime_fingerprint=None, prompt_mode="legacy",
                           observation_mode="legacy", retrieval_version="legacy",
                           final_ex=None)
    assert prov["trainable"] is False
    with pytest.raises(ProvenanceError):
        ensure_trainable(make_record(prov))


def test_pilot_gate_accepts_authorized_gold_trace():
    prov = make_pilot_provenance()
    assert prov["trainable"] is False
    ensure_pilot_trainable(make_pilot_record(prov))
    with pytest.raises(ProvenanceError):
        ensure_trainable(make_pilot_record(prov))


@pytest.mark.parametrize("field,value", [
    ("pilot_authorized", False),
    ("pilot_name", None),
    ("gold_used_for_construction", False),
    ("generation_mode", "n4_sample"),
    ("trainable", True),
])
def test_pilot_gate_rejects_missing_authorization(field, value):
    prov = make_pilot_provenance()
    prov[field] = value
    with pytest.raises(ProvenanceError):
        ensure_pilot_trainable(make_pilot_record(prov))


def test_pilot_gate_rejects_regular_success():
    with pytest.raises(ProvenanceError):
        ensure_pilot_trainable(make_record(make_provenance()))


def test_pilot_gate_rejects_non_clean_label():
    record = make_pilot_record(make_pilot_provenance())
    record["label_status"] = "ambiguous"
    with pytest.raises(ProvenanceError):
        ensure_pilot_trainable(record)


def test_teacher_pilot_gate_accepts_verified_trace():
    record = make_teacher_record()
    assert record["provenance"]["trainable"] is False
    ensure_teacher_pilot_trainable(record)
    with pytest.raises(ProvenanceError):
        ensure_trainable(record)


@pytest.mark.parametrize("field,value", [
    ("verified", False),
    ("training_eligible", True),
    ("training_only", False),
    ("pilot_eligible", False),
    ("audit_status", "rejected"),
    ("contamination_clear", False),
    ("runtime_contract", "A-e1.2-typed-v0"),
    ("teacher_model", ""),
    ("original_label_modified", True),
    ("label_disposition", "eval_only_conflict"),
    ("label_status", "dead"),
    ("final_ex", False),
])
def test_teacher_pilot_gate_rejects_bad_record_fields(field, value):
    record = make_teacher_record()
    record[field] = value
    with pytest.raises(ProvenanceError):
        ensure_teacher_pilot_trainable(record)


@pytest.mark.parametrize("field,value", [
    ("pilot_authorized", False),
    ("pilot_name", None),
    ("generation_mode", "n1_greedy"),
    ("teacher_model", None),
    ("trainable", True),
])
def test_teacher_pilot_gate_rejects_bad_provenance(field, value):
    provenance = make_teacher_provenance()
    provenance[field] = value
    with pytest.raises(ProvenanceError):
        ensure_teacher_pilot_trainable(make_teacher_record(provenance=provenance))


def test_teacher_pilot_gate_accepts_rule_downgraded_label():
    record = make_teacher_record(
        label_status="ambiguous",
        label_disposition="train_eligible_by_rule",
        label_rule="order_mismatch: bird_set_scoring_is_order_insensitive",
    )
    ensure_teacher_pilot_trainable(record)


def test_teacher_pilot_gate_rejects_unexplained_ambiguity():
    record = make_teacher_record(
        label_status="ambiguous",
        label_disposition="train_eligible_by_rule")
    with pytest.raises(ProvenanceError):
        ensure_teacher_pilot_trainable(record)


def test_teacher_pilot_gate_rejects_ambiguous_with_evidence_conflict():
    record = make_teacher_record(
        label_status="ambiguous",
        label_disposition="train_eligible_by_rule",
        label_rule="order_mismatch: bird_set_scoring_is_order_insensitive",
        label_evidence_conflicts=["evidence_filter_value_not_in_gold"])
    with pytest.raises(ProvenanceError):
        ensure_teacher_pilot_trainable(record)


def test_teacher_pilot_gate_rejects_plain_ambiguous_disposition():
    record = make_teacher_record(label_status="ambiguous",
                                 label_disposition="train_eligible")
    with pytest.raises(ProvenanceError):
        ensure_teacher_pilot_trainable(record)


def test_teacher_pilot_gate_rejects_regular_success():
    with pytest.raises(ProvenanceError):
        ensure_teacher_pilot_trainable(make_record(make_provenance()))


def test_tool_replay_is_rejected_for_success_source():
    with pytest.raises(ProvenanceError):
        make_provenance(tool_replay=True)
    replay = build_legacy_provenance(origin="model_rollout_replay")
    assert replay["trainable"] is False
    with pytest.raises(ProvenanceError):
        ensure_trainable(make_record(replay))


def test_finalize_normalises_failure_to_success():
    prov = make_provenance(source=RAW_FAILURE, final_ex=False,
                           final_ex_source="unscored")
    finalize_provenance(prov, final_ex=True, final_sql="SELECT 1")
    assert prov["source"] == RAW_SUCCESS
    assert prov["trainable"] is True
    assert prov["final_ex_source"] == "gold_scoring"


def test_finalize_keeps_failure_audit_only():
    prov = make_provenance(source=SELF_REPAIR_FAILURE, final_ex=False,
                           final_ex_source="unscored",
                           generation_mode="prefix_repair",
                           parent_trajectory_id="parent-1", repair_round=1)
    finalize_provenance(prov, final_ex=False, final_sql="SELECT bad")
    assert prov["source"] == SELF_REPAIR_FAILURE
    assert prov["trainable"] is False


def test_finalize_rejects_success_without_sql():
    prov = make_provenance(source=RAW_FAILURE, final_ex=False,
                           final_ex_source="unscored")
    with pytest.raises(ProvenanceError):
        finalize_provenance(prov, final_ex=True, final_sql=None)


def test_score_error_is_audit_only():
    prov = make_provenance(source=RAW_FAILURE, final_ex=False,
                           final_ex_source="unscored")
    finalize_provenance(prov, final_ex=False, final_sql="SELECT 1",
                        final_ex_source="score_error")
    assert prov["final_ex_source"] == "score_error"
    assert prov["trainable"] is False


def test_legacy_classification():
    gold = build_legacy_provenance(origin="constructed_recovery_gold")
    replay = build_legacy_provenance(origin="model_rollout_replay")
    assert gold["source"] == GOLD_CONSTRUCTED
    assert replay["source"] == LEGACY_MODEL_REPLAY
    assert gold["trainable"] is False
    assert replay["trainable"] is False


def test_audit_records_counts_and_join(tmp_path):
    legacy = [
        {"trajectory_id": "t1", "question_id": "q1", "source_type": "autonomous_success",
         "final_ex": True},
        {"trajectory_id": "t2", "question_id": "q2", "source_type": "autonomous_recovery",
         "final_ex": True},
    ]
    source = {"q1": {"id": "q1", "provenance": {"origin": "model_rollout_replay"}},
              "q2": {"id": "q2", "provenance": {"origin": "constructed_recovery_gold"}}}
    result = audit_records(legacy, provenance_source=source)
    assert result["total"] == 2
    assert result["matched_legacy_provenance"] == 2
    assert result["source_counts"][LEGACY_MODEL_REPLAY] == 1
    assert result["source_counts"][GOLD_CONSTRUCTED] == 1
    assert result["trainable_total"] == 0
    assert result["invalid_count"] == 0


def test_audit_records_flags_unmarked():
    result = audit_records([{"final_ex": True}])
    assert result["source_counts"]["unmarked"] == 1
    assert result["trainable_total"] == 0


def make_teacher_opd_record(**overrides):
    record = {
        "id": "q1#r0#a1",
        "question_id": "q1",
        "supervision_policy": "teacher_opd",
        "teacher_final_sql": "SELECT 1",
        "token_count": 3,
        "supervised_tokens": 1,
        "training_eligible": True,
        "training_only": True,
        "audit_status": "train_eligible",
        "trajectory": {"input_ids": [1, 2, 3], "loss_mask": [0, 0, 1]},
        "provenance": {"source": TEACHER_OPD,
                       "generation_mode": "teacher_opd",
                       "trainable": False},
    }
    record.update(overrides)
    return record


def test_teacher_opd_gate_accepts_audited_row():
    ensure_teacher_opd_trainable(make_teacher_opd_record())


def test_teacher_opd_gate_requires_audit_flag():
    record = make_teacher_opd_record(training_eligible=False)
    with pytest.raises(ProvenanceError, match="training_eligible=True"):
        ensure_teacher_opd_trainable(record)


def test_teacher_opd_gate_rejects_trainable_provenance():
    record = make_teacher_opd_record()
    record["provenance"]["trainable"] = True
    with pytest.raises(ProvenanceError, match="trainable=False"):
        ensure_teacher_opd_trainable(record)


def test_teacher_opd_gate_rejects_masked_context():
    record = make_teacher_opd_record()
    record["trajectory"]["loss_mask"] = [1, 0, 1]
    with pytest.raises(ProvenanceError, match="context must be unsupervised"):
        ensure_teacher_opd_trainable(record)


def test_teacher_opd_gate_rejects_length_mismatch():
    record = make_teacher_opd_record()
    record["trajectory"]["loss_mask"] = [0, 1]
    with pytest.raises(ProvenanceError, match="length mismatch"):
        ensure_teacher_opd_trainable(record)


def test_teacher_opd_gate_rejects_bad_token_count():
    record = make_teacher_opd_record(token_count=9)
    with pytest.raises(ProvenanceError, match="token_count mismatch"):
        ensure_teacher_opd_trainable(record)


def test_teacher_opd_gate_requires_audit_status():
    record = make_teacher_opd_record()
    record.pop("audit_status")
    with pytest.raises(ProvenanceError, match="data audit"):
        ensure_teacher_opd_trainable(record)
