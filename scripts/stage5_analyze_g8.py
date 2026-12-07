#!/usr/bin/env python3
"""Behavior baseline from ref-plan pass@8 probe JSONL files.

Reads the per-question JSONL written by ``scripts/stage5_probe_pass8.py`` and reports
the metrics that the ref plan compares across arms and across GRPO steps:

* pass@1 / pass@4 / pass@8 (unbiased estimator, averaged over questions);
* zero-variance groups: all-wrong, all-correct, mixed;
* search depth: tool calls, schema lookups, SQL executes, rounds;
* trajectory length: response + observation tokens;
* depth conditional on rollout correctness (where does search pay off);
* finish reasons, invalid actions, error types, infrastructure errors;
* per-DB breakdown;
* paired comparisons between runs: exact McNemar on any-success and
  all-correct, question- and DB-cluster bootstrap CIs for pass@1/pass@8
  and mean tool calls.

This script is CPU-only.  It never trains, calls a teacher, or touches
test1534.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path

PASS_KS = (1, 4, 8)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean(values):
    values = list(values)
    return sum(values) / max(len(values), 1)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return float("nan")
    index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[index]


def bootstrap_mean(values, seed, samples):
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return [float("nan"), float("nan")]
    draws = [sum(values[rng.randrange(n)] for _ in range(n)) / n
             for _ in range(samples)]
    return [percentile(draws, 0.025), percentile(draws, 0.975)]


def bootstrap_db(values_by_db, seed, samples):
    """Cluster bootstrap over DBs; each draw takes all questions of a DB."""
    rng = random.Random(seed)
    dbs = sorted(values_by_db)
    if not dbs:
        return [float("nan"), float("nan")]
    draws = []
    for _ in range(samples):
        picked = [values_by_db[dbs[rng.randrange(len(dbs))]] for _ in dbs]
        flat = [value for group in picked for value in group]
        draws.append(mean(flat))
    return [percentile(draws, 0.025), percentile(draws, 0.975)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_run(name, rows):
    if not rows:
        raise SystemExit(f"{name}: empty probe")
    seen = set()
    ns = set()
    for row in rows:
        question_id = row.get("id")
        if not question_id:
            raise SystemExit(f"{name}: record without id")
        if question_id in seen:
            raise SystemExit(f"{name}: duplicate id {question_id}")
        seen.add(question_id)
        n = int(row["n"])
        ns.add(n)
        rollouts = row.get("rollouts") or []
        if len(rollouts) != n:
            raise SystemExit(
                f"{name}: {question_id} has {len(rollouts)} rollouts, n={n}")
        successes = sum(1 for rollout in rollouts if rollout.get("correct"))
        if successes != int(row.get("successes", -1)):
            raise SystemExit(
                f"{name}: {question_id} successes={row.get('successes')} "
                f"but rollouts sum to {successes}")
    if len(ns) != 1:
        raise SystemExit(f"{name}: inconsistent n across questions: {sorted(ns)}")
    return ns.pop()


def rollout_metrics(rollout):
    response = int(rollout.get("response_tokens") or 0)
    observation = int(rollout.get("observation_tokens") or 0)
    return {
        "correct": bool(rollout.get("correct")),
        "valid": bool(rollout.get("valid")),
        "tool_calls": int(rollout.get("tool_calls") or 0),
        "schema_lookups": int(rollout.get("schema_lookups") or 0),
        "sql_executes": int(rollout.get("sql_executes") or 0),
        "rounds": int(rollout.get("rounds") or 0),
        "invalid_actions": int(rollout.get("invalid_actions") or 0),
        "response_tokens": response,
        "observation_tokens": observation,
        "trajectory_tokens": response + observation,
        "latency_ms": float(rollout.get("latency_ms") or 0.0),
        "finish_reason": str(rollout.get("finish_reason")),
        "error_type": str(rollout.get("error_type") or "none"),
        "infrastructure_error": bool(rollout.get("infrastructure_error")),
    }


def summarize_run(name, path, rows, n):
    questions = []
    all_rollouts = []
    per_db = collections.defaultdict(list)
    for row in rows:
        rollouts = [rollout_metrics(item) for item in row["rollouts"]]
        successes = sum(1 for item in rollouts if item["correct"])
        entry = {
            "id": row["id"],
            "db_id": row.get("db_id"),
            "successes": successes,
            "all_wrong": successes == 0,
            "all_correct": successes == n,
            "zero_variance": successes == 0 or successes == n,
            "pass@1": successes / n,
            "pass@4": pass_at_k(n, successes, min(4, n)),
            "pass@8": pass_at_k(n, successes, min(8, n)),
            "mean_tool_calls": mean(item["tool_calls"] for item in rollouts),
            "mean_rounds": mean(item["rounds"] for item in rollouts),
            "mean_trajectory_tokens": mean(
                item["trajectory_tokens"] for item in rollouts),
        }
        questions.append(entry)
        per_db[entry["db_id"]].append(entry)
        all_rollouts.extend(rollouts)

    def conditional(correct):
        return [item for item in all_rollouts if item["correct"] is correct]

    correct_rollouts = conditional(True)
    wrong_rollouts = conditional(False)
    depth_histogram = collections.Counter(item["tool_calls"] for item in all_rollouts)
    finish_reasons = collections.Counter(item["finish_reason"] for item in all_rollouts)
    error_types = collections.Counter(item["error_type"] for item in all_rollouts)
    summary = {
        "name": name,
        "path": str(path),
        "sha256": sha256(path),
        "questions": len(questions),
        "rollouts": len(all_rollouts),
        "n": n,
        "pass@1": mean(entry["pass@1"] for entry in questions),
        "pass@4": mean(entry["pass@4"] for entry in questions),
        "pass@8": mean(entry["pass@8"] for entry in questions),
        "questions_all_wrong": sum(1 for entry in questions if entry["all_wrong"]),
        "questions_all_correct": sum(1 for entry in questions if entry["all_correct"]),
        "all_wrong_ratio": mean(1.0 if entry["all_wrong"] else 0.0
                               for entry in questions),
        "all_correct_ratio": mean(1.0 if entry["all_correct"] else 0.0
                                  for entry in questions),
        "zero_variance_ratio": mean(1.0 if entry["zero_variance"] else 0.0
                                    for entry in questions),
        "mixed_ratio": mean(1.0 if not entry["zero_variance"] else 0.0
                            for entry in questions),
        "success_histogram": dict(sorted(collections.Counter(
            entry["successes"] for entry in questions).items())),
        "rollouts_correct": len(correct_rollouts),
        "rollout_accuracy": len(correct_rollouts) / max(len(all_rollouts), 1),
        "valid_rate": mean(1.0 if item["valid"] else 0.0 for item in all_rollouts),
        "no_answer_rate": mean(1.0 if item["finish_reason"] != "answer_submitted" else 0.0
                              for item in all_rollouts),
        "infra_rate": mean(1.0 if item["infrastructure_error"] else 0.0
                           for item in all_rollouts),
        "mean_tool_calls": mean(item["tool_calls"] for item in all_rollouts),
        "mean_schema_lookups": mean(item["schema_lookups"] for item in all_rollouts),
        "mean_sql_executes": mean(item["sql_executes"] for item in all_rollouts),
        "mean_rounds": mean(item["rounds"] for item in all_rollouts),
        "mean_invalid_actions": mean(item["invalid_actions"] for item in all_rollouts),
        "mean_response_tokens": mean(item["response_tokens"] for item in all_rollouts),
        "mean_observation_tokens": mean(item["observation_tokens"] for item in all_rollouts),
        "mean_trajectory_tokens": mean(item["trajectory_tokens"] for item in all_rollouts),
        "mean_latency_ms": mean(item["latency_ms"] for item in all_rollouts),
        "depth_histogram": dict(sorted(depth_histogram.items())),
        "finish_reasons": dict(sorted(finish_reasons.items())),
        "error_types": dict(sorted(error_types.items())),
        "depth_correct": {
            "rollouts": len(correct_rollouts),
            "mean_tool_calls": mean(item["tool_calls"] for item in correct_rollouts),
            "mean_rounds": mean(item["rounds"] for item in correct_rollouts),
            "mean_trajectory_tokens": mean(
                item["trajectory_tokens"] for item in correct_rollouts),
        },
        "depth_wrong": {
            "rollouts": len(wrong_rollouts),
            "mean_tool_calls": mean(item["tool_calls"] for item in wrong_rollouts),
            "mean_rounds": mean(item["rounds"] for item in wrong_rollouts),
            "mean_trajectory_tokens": mean(
                item["trajectory_tokens"] for item in wrong_rollouts),
        },
        "per_db": {
            db: {
                "questions": len(entries),
                "pass@1": mean(entry["pass@1"] for entry in entries),
                "pass@8": mean(entry["pass@8"] for entry in entries),
                "all_wrong_ratio": mean(1.0 if entry["all_wrong"] else 0.0
                                        for entry in entries),
                "mean_tool_calls": mean(entry["mean_tool_calls"] for entry in entries),
            }
            for db, entries in sorted(per_db.items())
        },
    }
    return summary, questions


def paired_compare(reference_name, reference, candidate_name, candidate, n, seed, samples):
    ref = {entry["id"]: entry for entry in reference}
    cand = {entry["id"]: entry for entry in candidate}
    if set(ref) != set(cand):
        raise SystemExit(
            f"{reference_name} vs {candidate_name}: question sets differ "
            f"({len(set(ref) - set(cand))} only in reference, "
            f"{len(set(cand) - set(ref))} only in candidate)")
    ids = sorted(ref)
    any_ref = [ref[i]["successes"] > 0 for i in ids]
    any_cand = [cand[i]["successes"] > 0 for i in ids]
    all_ref = [ref[i]["successes"] == n for i in ids]
    all_cand = [cand[i]["successes"] == n for i in ids]
    any_b = sum(1 for a, b in zip(any_ref, any_cand) if not a and b)
    any_c = sum(1 for a, b in zip(any_ref, any_cand) if a and not b)
    all_b = sum(1 for a, b in zip(all_ref, all_cand) if not a and b)
    all_c = sum(1 for a, b in zip(all_ref, all_cand) if a and not b)
    pass1_diff = [cand[i]["pass@1"] - ref[i]["pass@1"] for i in ids]
    pass8_diff = [cand[i]["pass@8"] - ref[i]["pass@8"] for i in ids]
    tool_diff = [cand[i]["mean_tool_calls"] - ref[i]["mean_tool_calls"] for i in ids]
    by_db = collections.defaultdict(list)
    for index, question_id in enumerate(ids):
        by_db[ref[question_id]["db_id"]].append(index)
    pass1_db = {db: [pass1_diff[index] for index in indices]
                for db, indices in by_db.items()}
    pass8_db = {db: [pass8_diff[index] for index in indices]
                for db, indices in by_db.items()}
    tool_db = {db: [tool_diff[index] for index in indices]
               for db, indices in by_db.items()}
    return {
        "reference": reference_name,
        "candidate": candidate_name,
        "questions": len(ids),
        "any_success_only_reference": any_c,
        "any_success_only_candidate": any_b,
        "any_success_net": any_b - any_c,
        "any_success_mcnemar_p": mcnemar_exact(any_b, any_c),
        "all_correct_only_reference": all_c,
        "all_correct_only_candidate": all_b,
        "all_correct_net": all_b - all_c,
        "all_correct_mcnemar_p": mcnemar_exact(all_b, all_c),
        "pass@1_diff": mean(pass1_diff),
        "pass@1_diff_question_ci": bootstrap_mean(pass1_diff, seed, samples),
        "pass@1_diff_db_ci": bootstrap_db(pass1_db, seed, samples),
        "pass@8_diff": mean(pass8_diff),
        "pass@8_diff_question_ci": bootstrap_mean(pass8_diff, seed, samples),
        "pass@8_diff_db_ci": bootstrap_db(pass8_db, seed, samples),
        "mean_tool_calls_diff": mean(tool_diff),
        "mean_tool_calls_diff_question_ci": bootstrap_mean(tool_diff, seed, samples),
        "mean_tool_calls_diff_db_ci": bootstrap_db(tool_db, seed, samples),
        "n_db": len(by_db),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True,
                        metavar="NAME=JSONL",
                        help="probe JSONL; repeat for each run")
    parser.add_argument("--reference", default="",
                        help="run name used as the paired reference (default: first)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()

    summaries, questions = [], {}
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"--run must be NAME=JSONL, got {spec!r}")
        name, path = spec.split("=", 1)
        rows = read_jsonl(path)
        n = validate_run(name, rows)
        summary, entries = summarize_run(name, path, rows, n)
        summaries.append(summary)
        questions[name] = entries

    reference = args.reference or summaries[0]["name"]
    if reference not in questions:
        raise SystemExit(f"unknown reference run: {reference}")
    n = summaries[0]["n"]
    if any(summary["n"] != n for summary in summaries):
        raise SystemExit("all runs must use the same n")
    comparisons = [
        paired_compare(reference, questions[reference],
                       summary["name"], questions[summary["name"]],
                       n, args.seed, args.bootstrap_samples)
        for summary in summaries if summary["name"] != reference
    ]

    output = {
        "reference": reference,
        "n": n,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "runs": summaries,
        "paired": comparisons,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")

    print(f"{'run':>18} {'pass@1':>7} {'pass@8':>7} {'zero':>6} "
          f"{'allW':>6} {'tools':>6} {'correctT':>9} {'wrongT':>7}")
    for summary in summaries:
        print(f"{summary['name']:>18} {summary['pass@1']:>7.4f} "
              f"{summary['pass@8']:>7.4f} {summary['zero_variance_ratio']:>6.3f} "
              f"{summary['all_wrong_ratio']:>6.3f} "
              f"{summary['mean_tool_calls']:>6.2f} "
              f"{summary['depth_correct']['mean_tool_calls']:>9.2f} "
              f"{summary['depth_wrong']['mean_tool_calls']:>7.2f}")
    for comparison in comparisons:
        print(json.dumps({
            "reference": comparison["reference"],
            "candidate": comparison["candidate"],
            "any_success": [comparison["any_success_only_reference"],
                            comparison["any_success_only_candidate"]],
            "any_success_net": comparison["any_success_net"],
            "any_success_p": round(comparison["any_success_mcnemar_p"], 6),
            "all_correct_net": comparison["all_correct_net"],
            "all_correct_p": round(comparison["all_correct_mcnemar_p"], 6),
            "pass@1_diff": round(comparison["pass@1_diff"], 4),
            "pass@1_db_ci": [round(value, 4)
                             for value in comparison["pass@1_diff_db_ci"]],
            "pass@8_diff": round(comparison["pass@8_diff"], 4),
            "pass@8_db_ci": [round(value, 4)
                             for value in comparison["pass@8_diff_db_ci"]],
            "tool_calls_diff": round(comparison["mean_tool_calls_diff"], 4),
        }, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
