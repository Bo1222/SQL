#!/usr/bin/env python3
"""Evaluate execution-result voting on already generated G8 rollouts.

The gold answer is never used to choose a candidate. SQLite execution uses
the project's isolated, read-only SQL worker and the BIRD row-set semantics.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from stage5_analyze_g8 import mcnemar_exact  # noqa: E402
from reward.bird_ex_reward import score_sql  # noqa: E402
from tools.sql_execute import run_sql  # noqa: E402


def read_index(path):
    result = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in result:
                raise ValueError(f"duplicate id in {path}: {row['id']}")
            result[row["id"]] = row
    if not result:
        raise ValueError(f"empty input: {path}")
    return result


def vote(db_path, rollouts, timeout=10):
    """Pick a SQL without observing correctness or reference SQL.

    Nonempty result buckets precede empty buckets; then use vote count,
    whether a SQL was verified by the agent, SQL length, and rollout order.
    If every candidate fails execution, fall back to rollout zero.
    """
    if not rollouts:
        raise ValueError("no rollouts")
    buckets = defaultdict(list)
    cache = {}
    failures = 0
    for i, rollout in enumerate(rollouts):
        sql = rollout.get("final_sql")
        if not isinstance(sql, str) or not sql.strip():
            failures += 1
            continue
        if sql not in cache:
            cache[sql] = run_sql(db_path, sql, operation="vote_key", timeout=timeout,
                                 report_stage=True)
        result = cache[sql]
        if result.get("infrastructure_error"):
            raise RuntimeError(f"SQL worker/database failure: {result.get('error')}")
        if not result.get("ok"):
            failures += 1
            continue
        buckets[(not result["empty"], result["result_key"])].append(i)
    if not buckets:
        return {"selected_index": 0, "fallback": True, "failed_candidates": failures,
                "bucket_size": 0, "result_empty": None}

    def candidate_rank(i):
        item = rollouts[i]
        return (-int(int(item.get("sql_executes") or 0) >= 1),
                len(item["final_sql"].strip()), i)

    def bucket_rank(item):
        (nonempty, key), indices = item
        return (-int(nonempty), -len(indices), candidate_rank(min(indices, key=candidate_rank)), key)

    (nonempty, _), indices = min(buckets.items(), key=bucket_rank)
    selected = min(indices, key=candidate_rank)
    return {"selected_index": selected, "fallback": False, "failed_candidates": failures,
            "bucket_size": len(indices), "result_empty": not nonempty}


def evaluate_question(group, data, greedy, timeout):
    if group.get("db_id") != data.get("db_id") or greedy.get("db_id") != data.get("db_id"):
        raise ValueError(f"database mismatch for {group['id']}")
    if group.get("gold_sql") != data.get("gold_sql"):
        raise ValueError(f"gold SQL mismatch for {group['id']}")
    rollouts = group.get("rollouts") or []
    if len(rollouts) != 8 or group.get("n") != 8:
        raise ValueError(f"expected exactly eight rollouts for {group['id']}")
    if greedy.get("infrastructure_error"):
        raise ValueError(f"greedy input contains infrastructure error for {group['id']}")
    choice = vote(data["db_path"], rollouts, timeout)
    sql = rollouts[choice["selected_index"]].get("final_sql")
    score = score_sql(data["db_path"], sql, data["gold_sql"], timeout=30,
                      score_mode="bird_set", typed=True)
    if score.get("infrastructure_error"):
        raise RuntimeError(f"grading failed for {group['id']}: {score.get('error')}")
    selected_rollout = rollouts[choice["selected_index"]]
    original_correct = None if selected_rollout.get("infrastructure_error") else bool(selected_rollout.get("correct"))
    unknown = sum(bool(r.get("infrastructure_error")) for r in rollouts)
    known_correct = sum(bool(r.get("correct")) and not r.get("infrastructure_error") for r in rollouts)
    return {"id": group["id"], "db_id": data["db_id"], **choice,
            "selected_sql": sql, "correct": bool(score["correct"]),
            "selected_original_correct": original_correct,
            "scoring_disagreement": None if original_correct is None else bool(score["correct"]) != original_correct,
            "greedy_correct": bool(greedy.get("correct")),
            "infrastructure_errors": unknown,
            "pass@1_bounds": [known_correct / 8, (known_correct + unknown) / 8],
            "pass@8_bounds": [bool(known_correct), bool(known_correct or unknown)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g8", required=True)
    parser.add_argument("--greedy", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="summary JSON; records use the same name with .jsonl")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1 or args.timeout < 1:
        parser.error("workers and timeout must be positive")
    if (Path(args.data).resolve() == (ROOT / "data/processed/bird_agent/test.jsonl").resolve()
            and os.environ.get("CONFIRM") != "1"):
        parser.error("Test1534 requires an approved frozen checkpoint and CONFIRM=1")
    groups, data, greedy = (read_index(path) for path in (args.g8, args.data, args.greedy))
    if set(groups) != set(data) or set(groups) != set(greedy):
        raise ValueError("G8, greedy, and dataset question IDs must match exactly")
    ids = sorted(groups)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda q: evaluate_question(groups[q], data[q], greedy[q], args.timeout), ids))
    n = len(records)
    gained = sum(r["correct"] and not r["greedy_correct"] for r in records)
    lost = sum(not r["correct"] and r["greedy_correct"] for r in records)
    pass1_bounds = [sum(r["pass@1_bounds"][i] for r in records) / n for i in (0, 1)]
    pass8_bounds = [sum(r["pass@8_bounds"][i] for r in records) / n for i in (0, 1)]
    summary = {"questions": n, "exec_vote_ex": sum(r["correct"] for r in records) / n,
               "greedy_ex": sum(r["greedy_correct"] for r in records) / n,
               "pass@1": pass1_bounds[0] if pass1_bounds[0] == pass1_bounds[1] else None,
               "pass@1_bounds": pass1_bounds,
               "pass@8": pass8_bounds[0] if pass8_bounds[0] == pass8_bounds[1] else None,
               "pass@8_bounds": pass8_bounds,
               "infrastructure_errors": sum(r["infrastructure_errors"] for r in records),
               "mcnemar_p": mcnemar_exact(gained, lost), "gained": gained, "lost": lost,
               "fallbacks": sum(r["fallback"] for r in records),
               "failed_candidates": sum(r["failed_candidates"] for r in records),
               "scoring_disagreements": sum(r["scoring_disagreement"] is True for r in records),
               "inputs": {str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                          for path in (args.g8, args.greedy, args.data)},
               "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ("scripts/eval_exec_vote.py", "tools/sql_worker.py",
                                            "tools/sql_execute.py", "reward/bird_ex_reward.py")},
               "vote_timeout": args.timeout}
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
