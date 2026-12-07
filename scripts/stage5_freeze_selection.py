#!/usr/bin/env python3
"""Freeze or verify an evidence-bound GRPO v2 checkpoint selection.

This utility never reads or evaluates Test1534. It requires all planned
pre-test analyses to exist before a checkpoint can be frozen.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "reports/m6/sprint_v2/eval"
RUN = ROOT / "outputs/m6_08m/sprint_v2_train_20261205_155203"
FORMAT = "sqlrl-sprint-v2-frozen-v1"
EVIDENCE = ("selection_final.json", "val300_paired.json", "val300_g8_behavior.json",
            "candidate177_paired.json", "exec_vote_val300.json", "val300_sql_behavior.json")
VAL = ROOT / "artifacts/datasets/val300.jsonl"
BASELINE = ROOT / "reports/m6/refplan_20261127/eval"
spec = importlib.util.spec_from_file_location("sprint_selector", ROOT / "scripts/stage5_select_checkpoint.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(model):
    model = Path(model).resolve()
    weights = sorted(model.glob("*.safetensors"))
    if not weights or not (model / "config.json").is_file():
        raise ValueError(f"incomplete checkpoint: {model}")
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json")
    return {"model": str(model),
            "files": {name: sha(model / name) for name in names if (model / name).is_file()},
            "weights": [{"name": p.name, "size": p.stat().st_size, "sha256": sha(p)}
                        for p in weights]}


def collect_evidence(step):
    paths = [EVAL / name for name in EVIDENCE]
    paths += [EVAL / f"grpo_v2_step{step}_val300_greedy.jsonl",
              EVAL / f"grpo_v2_step{step}_val300_g8.jsonl",
              EVAL / f"grpo_v2_step{step}_candidate177_g8.jsonl"]
    if any(not p.is_file() for p in paths):
        missing = [str(p) for p in paths if not p.is_file()]
        raise ValueError(f"pre-test evidence missing: {missing}")
    return {str(p.resolve()): sha(p) for p in paths}


def validate_evidence_content(step, evidence):
    selection = json.loads((EVAL / "selection_final.json").read_text(encoding="utf-8"))
    if selection.get("status") != "selected" or selection.get("selected_step") != step:
        raise ValueError("selection report is inconsistent")
    ranked_rows = selection.get("ranked_checkpoints", [])
    greedy_paths = {r["step"]: Path(r["greedy_path"]) for r in ranked_rows}
    g8_paths = {r["step"]: Path(r["g8_path"]) for r in ranked_rows if "g8_path" in r}
    vote_paths = {r["step"]: Path(r["vote_path"]) for r in ranked_rows if "vote_path" in r}
    if selector.select(VAL, greedy_paths, g8_paths, BASELINE / "standard_step200_val300_g8.jsonl", votes=vote_paths) != selection:
        raise ValueError("selection no longer matches the current evaluation records")
    ranked = [row for row in selection.get("ranked_checkpoints", []) if row.get("step") == step]
    greedy = (EVAL / f"grpo_v2_step{step}_val300_greedy.jsonl").resolve()
    g8 = (EVAL / f"grpo_v2_step{step}_val300_g8.jsonl").resolve()
    candidate = (EVAL / f"grpo_v2_step{step}_candidate177_g8.jsonl").resolve()
    if (len(ranked) != 1 or ranked[0].get("greedy_sha256") != evidence[str(greedy)]
            or ranked[0].get("g8_sha256") != evidence[str(g8)]):
        raise ValueError("selected records differ from the selection report")
    pair = json.loads((EVAL / "val300_paired.json").read_text(encoding="utf-8"))
    runs = pair.get("runs", {})
    baseline_greedy = BASELINE / "standard_step200_val300_greedy.jsonl"
    if (pair.get("dataset") != "Val300" or not {"grpo_v1", "grpo_v2"} <= set(runs)
            or runs["grpo_v2"].get("n") != 300 or runs["grpo_v1"].get("n") != 300
            or runs["grpo_v2"].get("sha256") != evidence[str(greedy)]
            or runs["grpo_v1"].get("sha256") != sha(baseline_greedy)):
        raise ValueError("paired v1/v2 comparison is missing or inconsistent")
    def validate_grouped(name, reference, n, v2_path, reference_path):
        report = json.loads((EVAL / name).read_text(encoding="utf-8"))
        runs = {row.get("name"): row for row in report.get("runs", [])}
        if (report.get("reference") != reference or not {reference, "grpo_v2"} <= set(runs)
                or runs[reference].get("questions") != n or runs["grpo_v2"].get("questions") != n
                or runs[reference].get("sha256") != sha(reference_path)
                or runs["grpo_v2"].get("sha256") != evidence[str(v2_path)]):
            raise ValueError(f"inconsistent grouped comparison: {name}")
    validate_grouped("val300_g8_behavior.json", "grpo_v1", 300, g8,
                     BASELINE / "standard_step200_val300_g8.jsonl")
    validate_grouped("candidate177_paired.json", "step300", 177, candidate,
                     BASELINE.parent / "opd/candidate_g8_step300/candidate_g8_step300.jsonl")
    vote = json.loads((EVAL / "exec_vote_val300.json").read_text(encoding="utf-8"))
    inputs = vote.get("inputs", {})
    vote_code = {name: sha(ROOT / name) for name in ("scripts/eval_exec_vote.py", "tools/sql_worker.py",
                                                       "tools/sql_execute.py", "reward/bird_ex_reward.py")}
    if (vote.get("questions") != 300 or inputs.get(str(greedy)) != evidence[str(greedy)]
            or inputs.get(str(g8)) != evidence[str(g8)] or inputs.get(str(VAL.resolve())) != sha(VAL)
            or vote.get("code_sha256") != vote_code):
        raise ValueError("execution-vote report has inconsistent inputs")


def freeze(output, note):
    if not note.strip():
        raise ValueError("a reason comparing the selected v2 model with v1 is required")
    selection = json.loads((EVAL / "selection_final.json").read_text(encoding="utf-8"))
    step = selection.get("selected_step")
    if selection.get("status") != "selected" or step not in (50, 100, 150, 200, 250):
        raise ValueError("there is no eligible v2 candidate to freeze")
    evidence = collect_evidence(step)
    validate_evidence_content(step, evidence)
    manifest = {"format": FORMAT, "selected_step": step,
                "frozen_at": datetime.now(timezone.utc).isoformat(), "decision_note": note,
                "model": model_fingerprint(RUN / f"global_step_{step}/actor/huggingface"),
                "evidence_sha256": evidence}
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen selection: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest


def verify(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    step = manifest.get("selected_step")
    if manifest.get("format") != FORMAT or step not in (50, 100, 150, 200, 250) or not manifest.get("decision_note", "").strip():
        raise ValueError("invalid frozen selection")
    expected_model = RUN / f"global_step_{step}/actor/huggingface"
    if manifest.get("model") != model_fingerprint(expected_model):
        raise ValueError("frozen checkpoint files changed")
    if manifest.get("evidence_sha256") != collect_evidence(step):
        raise ValueError("frozen selection evidence changed")
    validate_evidence_content(step, manifest["evidence_sha256"])
    return str(expected_model.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    create = sub.add_parser("freeze")
    create.add_argument("--out", required=True)
    create.add_argument("--decision-note", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--manifest", required=True)
    args = p.parse_args()
    if args.command == "freeze":
        result = freeze(args.out, args.decision_note)
        print(json.dumps({"selected_step": result["selected_step"], "manifest": args.out}, ensure_ascii=False))
    else:
        print(verify(args.manifest))


if __name__ == "__main__":
    main()
