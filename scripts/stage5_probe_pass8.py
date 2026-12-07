#!/usr/bin/env python3
"""pass@k probe for the SQLRL agent.

Runs N independent stochastic rollouts per question with the same runtime
contract and episode budgets as ``eval/evaluate_agent.py``, then reports
pass@1 / pass@4 / pass@8, search depth, trajectory length, finish reasons and
invalid actions.  With ``--temperature 0`` it is a greedy evaluator used to
cross-check the probe against ``evaluate_agent.py``.

The rollout seed is derived from ``(question id, rollout index, --seed)`` and a
per-generation counter, so a probe is reproducible without sharing vLLM state
across questions.  This script does not train, call a teacher, or touch
test1534.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.runtime_contract import FINGERPRINTS, contract_for, config as runtime_config, load_store  # noqa: E402
from agent.sql_episode import episode_to_record, run_episode  # noqa: E402
from eval.backends import build_backend  # noqa: E402
from eval.evaluate_agent import build_eval_prompt, read_jsonl, shard_rows, stratified_sample  # noqa: E402
from reward.bird_ex_reward import score_sql  # noqa: E402
from tools.sql_execute import SQLExecuteTool  # noqa: E402


class SamplingVLLMEngine:
    """One-request-at-a-time vLLM engine with per-generation seeds."""

    def __init__(self, model_path, max_model_len=8192, gpu_memory_utilization=0.8,
                 temperature=1.0, top_p=1.0):
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.temperature = temperature
        self.top_p = top_p
        self._seed = 0
        self._counter = 0
        self.llm = LLM(model=model_path, dtype="bfloat16",
                       gpu_memory_utilization=gpu_memory_utilization,
                       enforce_eager=True, max_model_len=max_model_len,
                       trust_remote_code=False)

    def reset(self, seed):
        self._seed = int(seed)
        self._counter = 0

    def __call__(self, ids, max_new_tokens):
        kwargs = {"max_tokens": int(max_new_tokens), "temperature": self.temperature,
                  "top_p": self.top_p}
        if self.temperature > 0:
            # A distinct seed for every action keeps the 8 rollouts independent
            # even when their prefixes coincide.
            kwargs["seed"] = (self._seed + self._counter) % (2 ** 31 - 1)
            self._counter += 1
        out = self.llm.generate(
            prompts=[{"prompt_token_ids": list(ids)}],
            sampling_params=self.SamplingParams(**kwargs), use_tqdm=False)
        return list(out[0].outputs[0].token_ids)


def stable_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % (2 ** 31 - 1)


def resume_identity(args):
    model = Path(args.model).resolve()
    weights = sorted(model.glob("*.safetensors"))
    if not model.is_dir() or not weights:
        raise ValueError("resumable G8 requires a local safetensors model")
    settings = ("limit", "seed", "shard_index", "num_shards", "catalog_dir", "runtime_contract",
                "engine", "n", "temperature", "top_p", "max_model_len", "gpu_memory_utilization",
                "trace_segments")
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json")
    code = [ROOT / "scripts/stage5_probe_pass8.py"] + sorted(
        p for d in ("agent", "eval", "reward", "tools", "retrieval")
        for p in (ROOT / d).rglob("*.py") if p.is_file())
    return {"version": 1, "data": str(Path(args.data).resolve()),
            "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
            "model": str(model),
            "model_files": {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
                            for name in names if (model / name).is_file()},
            "weights": [{"name": p.name, "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in weights],
            "settings": {name: getattr(args, name) for name in settings},
            "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code}}


def load_resume_rollouts(path, rows, n, base_seed):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"torn rollout journal; preserve and repair before resuming: {path}")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) > len(rows) * n:
        raise ValueError("rollout journal longer than expected shard")
    required = {"id", "db_id", "rollout", "seed", "final_sql", "correct", "valid", "error_type", "finish_reason",
                "tool_calls", "schema_lookups", "sql_executes", "rounds", "invalid_actions",
                "response_tokens", "observation_tokens", "infrastructure_error", "latency_ms", "prompt_sha256",
                "action_end_tokens"}
    for position, record in enumerate(records):
        row, index = rows[position // n], position % n
        expected_seed = stable_seed(f"{row['id']}|{index}|{base_seed}")
        if (not required <= record.keys() or record["id"] != row["id"] or record["db_id"] != row["db_id"]
                or record["rollout"] != index or record["seed"] != expected_seed):
            raise ValueError(f"rollout journal mismatch at position {position}")
        if record["infrastructure_error"]:
            raise ValueError(f"rollout journal contains infrastructure error at position {position}")
        non_eos = sum(t != 151645 for t in record["action_end_tokens"]) if isinstance(record["action_end_tokens"], list) else -1
        if non_eos < 0 or non_eos > int(record.get("action_truncated_count", 0)):
            raise ValueError(f"rollout journal contains an action without EOS at position {position}")
    return records


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def segment_tokens(record, kind):
    return sum(len(segment["ids"]) for segment in record["segments"]
               if segment["kind"] == kind)


def rollout_summary(state, scored, seed, rollout_index, max_action_tokens=512):
    record = episode_to_record(state, {})
    action_segments = [segment for segment in record["segments"] if segment.get("kind") == "action"]
    action_end_tokens = [segment["ids"][-1] if segment.get("ids") else None for segment in action_segments]
    truncated_count = 0
    for segment in action_segments:
        ids = segment.get("ids") or []
        if not ids:
            raise ValueError(f"action without required EOS in rollout {rollout_index}")
        if ids[-1] != 151645:
            if len(ids) >= max_action_tokens:
                truncated_count += 1
            else:
                raise ValueError(f"action without required EOS in rollout {rollout_index}")
    return {
        "rollout": rollout_index,
        "action_end_tokens": action_end_tokens,
        "action_truncated_count": truncated_count,
        "seed": seed,
        "final_sql": record["final_sql"],
        "correct": bool(scored["correct"]),
        "valid": bool(scored["ok"]),
        "error_type": scored.get("error_type"),
        "finish_reason": record["finish_reason"],
        "tool_calls": record["tool_calls"],
        "schema_lookups": record["schema_lookups"],
        "sql_executes": record["sql_executes"],
        "rounds": record["rounds"],
        "invalid_actions": record["invalid_actions"],
        "response_tokens": segment_tokens(record, "action"),
        "observation_tokens": segment_tokens(record, "observation"),
        "infrastructure_error": bool(record["infrastructure_error"]
                                     or scored.get("infrastructure_error")),
        "latency_ms": record["latency_ms"],
    }


def mean(values):
    return sum(values) / max(len(values), 1)


def summarize_question(row, rollouts, n):
    successes = sum(1 for rollout in rollouts if rollout["correct"])
    return {
        "id": row["id"],
        "question_id": row.get("question_id"),
        "db_id": row["db_id"],
        "question": row["question"],
        "gold_sql": row["gold_sql"],
        "n": n,
        "successes": successes,
        "pass@1": successes / max(n, 1),
        "pass@4": pass_at_k(n, successes, min(4, n)),
        "pass@8": pass_at_k(n, successes, min(8, n)),
        "rollouts": rollouts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/datasets/val300.jsonl")
    parser.add_argument("--limit", type=int, default=0,
                        help="0 = all questions; otherwise stratified sample size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--model", default="artifacts/checkpoints/step_600_merged")
    parser.add_argument("--catalog-dir", default="artifacts/catalog")
    parser.add_argument("--runtime-contract", default="A-e1.2-typed-v1")
    parser.add_argument("--engine", choices=["vllm"], default="vllm")
    parser.add_argument("--n", type=int, default=8, help="rollouts per question")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--trace-dir", default="")
    parser.add_argument("--resume-trace", action="store_true",
                        help="resume individual rollouts from a fingerprinted trace")
    parser.add_argument("--trace-segments", action="store_true",
                        help="include full token segments in trace rows (for OPD state replay)")
    args = parser.parse_args()

    if args.n < 1:
        raise SystemExit("--n must be >= 1")
    if args.temperature == 0 and args.n > 1:
        print("[probe] warning: temperature=0 makes all rollouts identical", flush=True)

    contract = contract_for(args.runtime_contract)
    config = runtime_config(args.runtime_contract)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = stratified_sample(read_jsonl(args.data), args.limit, args.seed)
    rows = shard_rows(rows, args.shard_index, args.num_shards)
    if not rows:
        raise SystemExit(f"shard {args.shard_index}/{args.num_shards} is empty")
    print(f"[probe] questions={len(rows)} n={args.n} temperature={args.temperature} "
          f"contract={args.runtime_contract} model={args.model}", flush=True)

    engine = SamplingVLLMEngine(
        args.model, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        temperature=args.temperature, top_p=args.top_p)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trace = Path(args.trace_dir) if args.trace_dir else None
    if args.resume_trace and not trace:
        raise SystemExit("--resume-trace requires --trace-dir")
    completed = []
    if trace:
        trace.mkdir(parents=True, exist_ok=True)
        journal = trace / "rollouts.jsonl"
        if args.resume_trace:
            identity = resume_identity(args)
            manifest = trace / "resume_manifest.json"
            if manifest.exists():
                if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                    raise SystemExit(f"resume provenance mismatch: {manifest}")
            else:
                if journal.exists() and journal.stat().st_size:
                    raise SystemExit(f"existing trace has no resume manifest: {journal}")
                manifest.write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            completed = load_resume_rollouts(journal, rows, args.n, args.seed)
            print(f"[probe] resuming {len(completed)}/{len(rows) * args.n} rollouts", flush=True)
        else:
            journal.unlink(missing_ok=True)

    prompt_args = SimpleNamespace(prompt_mode=contract["prompt_mode"],
                                  max_tools=contract["max_tools"],
                                  chat_template=False)
    metadata_cache, runtime_stores = {}, {}
    question_records = []
    started = time.monotonic()

    for question_index, row in enumerate(rows, 1):
        db_id = row["db_id"]
        if db_id not in metadata_cache:
            path = Path(row.get("metadata_path") or
                        f"data/processed/bird_agent/metadata/{db_id}.json")
            metadata_cache[db_id] = json.loads(path.read_text(encoding="utf-8"))
        metadata = metadata_cache[db_id]
        row = dict(row)
        row["catalog_tables"] = [table["name"] for table in metadata["tables"]]
        if db_id not in runtime_stores:
            runtime_stores[db_id] = load_store(args.catalog_dir, db_id, row["db_path"])
        store = runtime_stores[db_id]
        prompt, prompt_meta = build_eval_prompt(
            row, metadata, prompt_args, tokenizer, store=store,
            contract_id=args.runtime_contract)

        schema_tool = build_backend(
            "unified", row, tokenizer=tokenizer, catalog_dir=args.catalog_dir,
            token_budget=contract["max_observation_tokens"],
            enable_value_lookup=False,
            retrieval_version=contract["retrieval_version"],
            resolve_implicit_fks=True)
        sql_tool = SQLExecuteTool(row["db_path"], timeout=contract["tool_timeout"],
                                  preview_rows=contract["preview_rows"],
                                  failure_policy="typed-v1")

        rollouts = []
        for rollout_index in range(args.n):
            seed = stable_seed(f"{row['id']}|{rollout_index}|{args.seed}")
            position = (question_index - 1) * args.n + rollout_index
            if position < len(completed):
                prior = completed[position]
                if prior["prompt_sha256"] != prompt_meta["prompt_sha256"]:
                    raise ValueError(f"resumed prompt mismatch: {row['id']}")
                rollouts.append({k: v for k, v in prior.items() if k not in {"id", "db_id", "segments"}})
                continue
            engine.reset(seed)
            state = run_episode(row, tokenizer, engine, schema_tool, sql_tool,
                                config, prompt=prompt)
            scored = score_sql(row["db_path"], state.get("final_sql"), row["gold_sql"],
                               timeout=contract["score_timeout"],
                               score_mode=contract["score_mode"], typed=True)
            rollout = rollout_summary(state, scored, seed, rollout_index)
            rollout.update(prompt_meta)
            rollouts.append(rollout)
            if trace:
                trace_row = {"id": row["id"], "db_id": db_id, **rollout}
                if args.trace_segments:
                    trace_row["segments"] = state.get("segments", [])
                with (trace / "rollouts.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(trace_row, ensure_ascii=False,
                                            default=str) + "\n")
                    if args.resume_trace:
                        handle.flush()
                        os.fsync(handle.fileno())

        question_records.append(summarize_question(row, rollouts, args.n))
        if question_index % 5 == 0 or question_index == len(rows):
            any_correct = sum(1 for record in question_records if record["successes"] > 0)
            print(f"[probe] {question_index}/{len(rows)} "
                  f"pass@8={any_correct / len(question_records):.3f} "
                  f"elapsed={time.monotonic() - started:.0f}s", flush=True)

    rollouts = [rollout for record in question_records for rollout in record["rollouts"]]
    per_db = collections.defaultdict(list)
    for record in question_records:
        per_db[record["db_id"]].append(record)

    summary = {
        "probe": "pass@k",
        "runtime_contract": args.runtime_contract,
        "contract_fingerprint": FINGERPRINTS[args.runtime_contract],
        "score_mode": contract["score_mode"],
        "model": args.model,
        "data": str(args.data),
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "questions": len(question_records),
        "n": args.n,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "pass@1": mean([record["pass@1"] for record in question_records]),
        "pass@4": mean([record["pass@4"] for record in question_records]),
        "pass@8": mean([record["pass@8"] for record in question_records]),
        "questions_with_any_success": sum(1 for record in question_records
                                          if record["successes"] > 0),
        "questions_all_wrong": sum(1 for record in question_records
                                   if record["successes"] == 0),
        "questions_all_correct": sum(1 for record in question_records
                                     if record["successes"] == args.n),
        "valid_rate": mean([1.0 if rollout["valid"] else 0.0 for rollout in rollouts]),
        "no_answer_rate": mean([1.0 if rollout["finish_reason"] != "answer_submitted" else 0.0
                                for rollout in rollouts]),
        "infra_rate": mean([1.0 if rollout["infrastructure_error"] else 0.0
                            for rollout in rollouts]),
        "action_eos_checked": sum(len(rollout["action_end_tokens"]) for rollout in rollouts),
        "action_eos_violations": sum(token != 151645 for rollout in rollouts
                                     for token in rollout["action_end_tokens"]),
        "avg_tool_calls": mean([rollout["tool_calls"] for rollout in rollouts]),
        "avg_schema_lookups": mean([rollout["schema_lookups"] for rollout in rollouts]),
        "avg_sql_executes": mean([rollout["sql_executes"] for rollout in rollouts]),
        "avg_rounds": mean([rollout["rounds"] for rollout in rollouts]),
        "avg_invalid_actions": mean([rollout["invalid_actions"] for rollout in rollouts]),
        "avg_response_tokens": mean([rollout["response_tokens"] for rollout in rollouts]),
        "avg_observation_tokens": mean([rollout["observation_tokens"] for rollout in rollouts]),
        "avg_latency_ms": mean([rollout["latency_ms"] for rollout in rollouts]),
        "finish_reasons": dict(sorted(collections.Counter(
            rollout["finish_reason"] for rollout in rollouts).items())),
        "error_types": dict(sorted(collections.Counter(
            rollout["error_type"] for rollout in rollouts).items(),
            key=lambda item: str(item[0]))),
        "tool_calls_histogram": dict(sorted(collections.Counter(
            rollout["tool_calls"] for rollout in rollouts).items())),
        "success_histogram": dict(sorted(collections.Counter(
            record["successes"] for record in question_records).items())),
        "per_db": {
            db_id: {
                "questions": len(records),
                "pass@1": mean([record["pass@1"] for record in records]),
                "pass@8": mean([record["pass@8"] for record in records]),
                "avg_tool_calls": mean([rollout["tool_calls"] for record in records
                                        for rollout in record["rollouts"]]),
            }
            for db_id, records in sorted(per_db.items())
        },
        "prompt_sha256_unique": len({record["rollouts"][0].get("prompt_sha256")
                                     for record in question_records}),
        "elapsed_s": round(time.monotonic() - started, 1),
        "records": str(out.with_suffix(".jsonl")),
    }
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    out.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(record, ensure_ascii=False, default=str)
                  for record in question_records) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in
                      ("questions", "n", "pass@1", "pass@4", "pass@8",
                       "questions_with_any_success", "questions_all_wrong",
                       "valid_rate", "no_answer_rate", "infra_rate",
                       "avg_tool_calls", "elapsed_s")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
