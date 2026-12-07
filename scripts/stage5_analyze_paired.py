#!/usr/bin/env python3
"""Paired analysis of merged greedy eval runs (e.g. test1534 final checkpoints).

Input is one merged ``evaluate_agent.py`` JSONL per run (one record per
question, with ``id``, ``db_id``, ``correct``, ``valid``, ``finish_reason``).
The script reports per-run headline metrics and, for every ordered pair of a
``--reference`` run and another run, the paired comparison:

- gained / lost / net question counts and the EX delta;
- two-sided exact McNemar p-value on the discordant pairs;
- question-level and DB-clustered percentile bootstrap CIs (10,000 draws,
  seed 0 by default), because questions from the same DB are correlated.

It only reads eval outputs. It never trains, calls a teacher, edits data, or
re-selects checkpoints.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_analyze_g8 as g8  # noqa: E402


def read_records(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    records = {}
    for row in rows:
        qid = row["id"]
        if qid in records:
            raise SystemExit(f"duplicate question id in {path}: {qid}")
        records[qid] = row
    return records


def records_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summaries(records):
    n = len(records)
    if n == 0:
        raise SystemExit("empty eval records")
    tools = [r.get("tool_calls", len(r.get("tool_events") or [])) for r in records.values()]
    tokens = [r.get("response_tokens", 0) for r in records.values()]
    latency = [r.get("latency_ms", 0) for r in records.values()]
    return {
        "n": n,
        "ex": round(sum(1 for r in records.values() if r.get("correct")) / n, 6),
        "valid": round(sum(1 for r in records.values() if r.get("valid")) / n, 6),
        "no_answer": round(sum(1 for r in records.values()
                              if r.get("finish_reason") != "answer_submitted") / n, 6),
        "infra": sum(1 for r in records.values() if r.get("infrastructure_error")),
        "mean_tool_calls": round(statistics.mean(tools), 4) if tools else 0.0,
        "mean_response_tokens": round(statistics.mean(tokens), 2) if tokens else 0.0,
        "mean_latency_ms": round(statistics.mean(latency), 1) if latency else 0.0,
        "dbs": len({r.get("db_id") for r in records.values()}),
    }


def compare(reference, candidate, seed, samples):
    common = sorted(set(reference) & set(candidate))
    if not common:
        raise SystemExit("no shared question ids between the two runs")
    if len(common) != len(reference) or len(common) != len(candidate):
        raise SystemExit(
            f"question sets differ: reference={len(reference)} "
            f"candidate={len(candidate)} common={len(common)}")

    transitions = collections.Counter()
    diffs, diffs_by_db = [], collections.defaultdict(list)
    per_db = collections.defaultdict(lambda: {"n": 0, "reference_ex": 0, "candidate_ex": 0})
    for qid in common:
        ref_ok = bool(reference[qid].get("correct"))
        cand_ok = bool(candidate[qid].get("correct"))
        transitions[f"base_{'ok' if ref_ok else 'bad'}__arm_{'ok' if cand_ok else 'bad'}"] += 1
        diff = int(cand_ok) - int(ref_ok)
        diffs.append(diff)
        db_id = reference[qid].get("db_id")
        diffs_by_db[db_id].append(diff)
        per_db[db_id]["n"] += 1
        per_db[db_id]["reference_ex"] += int(ref_ok)
        per_db[db_id]["candidate_ex"] += int(cand_ok)

    gained = transitions["base_bad__arm_ok"]
    lost = transitions["base_ok__arm_bad"]
    n = len(common)
    db_rows = {}
    for db_id in sorted(per_db):
        row = per_db[db_id]
        db_rows[db_id] = {
            "n": row["n"],
            "reference_ex": round(row["reference_ex"] / row["n"], 4),
            "candidate_ex": round(row["candidate_ex"] / row["n"], 4),
            "net": row["candidate_ex"] - row["reference_ex"],
        }
    return {
        "n": n,
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "ex_delta": round((gained - lost) / n, 6),
        "mcnemar_p": g8.mcnemar_exact(lost, gained),
        "delta_question_ci": [round(v, 6) for v in g8.bootstrap_mean(diffs, seed, samples)],
        "delta_db_ci": [round(v, 6) for v in g8.bootstrap_db(dict(diffs_by_db), seed, samples)],
        "transitions": dict(sorted(transitions.items())),
        "per_db": db_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True,
                        help="NAME=JSONL merged greedy records; may repeat")
    parser.add_argument("--reference", required=True,
                        help="comma-separated run name(s) used as baselines; every "
                             "other run is paired against each of them")
    parser.add_argument("--out", default="")
    parser.add_argument("--dataset", default="", help="label written into the report")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()

    runs, order = {}, []
    for item in args.run:
        if "=" not in item:
            raise SystemExit(f"--run expects NAME=JSONL, got: {item}")
        name, path = item.split("=", 1)
        if name in runs:
            raise SystemExit(f"duplicate run name: {name}")
        runs[name] = {"path": str(path), "sha256": records_sha256(path),
                      "records": read_records(path)}
        order.append(name)
    refs = [name for name in args.reference.split(",") if name]
    missing = [name for name in refs if name not in runs]
    if missing:
        raise SystemExit(f"--reference {','.join(missing)} is not one of the --run names")

    report = {
        "dataset": args.dataset,
        "references": refs,
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "runs": {name: {k: v for k, v in summaries(runs[name]["records"]).items()}
                 | {"path": runs[name]["path"], "sha256": runs[name]["sha256"]}
                 for name in order},
        "pairs": [],
    }
    for reference in refs:
        for name in order:
            if name == reference:
                continue
            comparison = compare(runs[reference]["records"],
                                 runs[name]["records"], args.seed, args.bootstrap_samples)
            report["pairs"].append({"reference": reference, "candidate": name,
                                    **comparison})

    text = json.dumps(report, ensure_ascii=False, indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    slim = {"runs": report["runs"],
            "pairs": [{k: p[k] for k in
                       ("reference", "candidate", "n", "gained", "lost", "net",
                        "ex_delta", "mcnemar_p", "delta_question_ci", "delta_db_ci")}
                      for p in report["pairs"]]}
    print(json.dumps(slim, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
