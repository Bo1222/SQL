"""Offline agent evaluation: run episodes with a chosen retrieval backend.

Used by M4 (end-to-end validation) and M5 (E0 legacy vs E1 unified). No RL.
"""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.sql_episode import EpisodeConfig, episode_to_record, run_episode  # noqa: E402
from agent.protocol import build_prompt, prompt_version_for  # noqa: E402
from eval.backends import build_backend  # noqa: E402
from eval.gold_extraction import extract_requirements, schema_columns  # noqa: E402
from eval.harness_audit import coverage_of  # noqa: E402
from eval.sql_dependencies import sqlite_requirements  # noqa: E402
from reward.bird_ex_reward import score_sql  # noqa: E402
from tools.sql_execute import SQLExecuteTool  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def stratified_sample(rows, limit, seed=0):
    if not limit or limit >= len(rows):
        return rows
    by_db = {}
    for row in rows:
        by_db.setdefault(row["db_id"], []).append(row)
    rng = random.Random(seed)
    # Shuffle within each DB before round-robin.  Without this the "sample"
    # is just the first N rows of each DB in file order and `seed` is inert.
    for db in sorted(by_db):
        rng.shuffle(by_db[db])
    picked, index = [], 0
    while len(picked) < limit:
        progressed = False
        for db in sorted(by_db):
            bucket = by_db[db]
            if index < len(bucket) and len(picked) < limit:
                picked.append(bucket[index])
                progressed = True
        if not progressed:
            break
        index += 1
    return picked


def shard_rows(rows, shard_index, num_shards):
    """Deterministically partition rows for multi-card evaluation."""
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"invalid shard {shard_index}/{num_shards}")
    if num_shards == 1:
        return list(rows)
    return [row for index, row in enumerate(rows)
            if index % num_shards == shard_index]


def resume_identity(args):
    """Bind a journal to the input, model files, settings, and evaluation code."""
    model = Path(args.model).resolve()
    if not model.is_dir():
        raise ValueError("resumable evaluation requires a local model directory")
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError("resumable evaluation requires safetensors weights")
    settings = ("limit", "seed", "shard_index", "num_shards", "backend", "retrieval_version",
                "engine", "adapter", "catalog_dir", "max_rounds", "max_tools", "max_schema_lookups",
                "max_sql_executes", "max_observation_tokens", "observation_budget", "observation_mode",
                "prompt_mode", "max_context", "max_model_len", "gpu_memory_utilization", "chat_template",
                "stop_after_action", "force_first_schema_lookup", "enable_value_lookup", "timeout",
                "score_mode", "runtime_contract")
    code = sorted(p for d in ("agent", "eval", "reward", "tools", "retrieval")
                  for p in (ROOT / d).rglob("*.py") if p.is_file())
    small = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json")
    return {"version": 1, "data": str(Path(args.data).resolve()),
            "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
            "model": str(model),
            "model_files": {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
                            for name in small if (model / name).is_file()},
            "weights": [{"name": p.name, "size": p.stat().st_size,
                         "mtime_ns": p.stat().st_mtime_ns} for p in weights],
            "settings": {name: getattr(args, name) for name in settings},
            "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code}}


def load_resume_records(path, rows):
    """Read a complete ordered prefix; reject torn or incompatible records."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"torn journal tail; preserve and repair before resuming: {path}")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) > len(rows):
        raise ValueError("journal longer than expected shard")
    required = {"correct", "valid", "usage", "finish_reason", "sql_executes", "prompt_sha256",
                "infrastructure_error", "segments", "tool_events"}
    for record, row in zip(records, rows):
        if not required <= record.keys() or any(record.get(key) != row.get(key)
                for key in ("id", "db_id", "db_path", "question", "gold_sql")):
            raise ValueError(f"journal record differs from input: {record.get('id')}")
        if record.get("infrastructure_error"):
            raise ValueError(f"journal contains infrastructure error: {record['id']}")
    return records


class VLLMEngine:
    def __init__(self, model_path, max_model_len=8192, gpu_memory_utilization=0.55,
                 stop_after_action=False):
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.stop_after_action = stop_after_action
        self.llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
                       enforce_eager=True, max_model_len=max_model_len, trust_remote_code=False)

    def __call__(self, ids, max_new_tokens):
        kwargs = {}
        if self.stop_after_action:
            kwargs = {"stop": ["</schema_lookup>", "</sql_execute>", "</answer>"],
                      "include_stop_str_in_output": True}
        params = self.SamplingParams(max_tokens=max_new_tokens, temperature=0.0, top_p=1.0, **kwargs)
        out = self.llm.generate(prompts=[{"prompt_token_ids": list(ids)}], sampling_params=params,
                                use_tqdm=False)
        return list(out[0].outputs[0].token_ids)


class HFEngine:
    def __init__(self, model_path, adapter=None, device="npu:0"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
        if adapter:
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(device).eval()

    def __call__(self, ids, max_new_tokens):
        torch = self.torch
        with torch.no_grad():
            out = self.model.generate(input_ids=torch.tensor([ids]), max_new_tokens=max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        return out[0, len(ids):].tolist()


def recall_from_events(events, requirements):
    """Legacy pre-encoding metadata recall; NOT model-visible coverage.

    Kept for historical comparability. Use usage_visible for actual text.
    """
    first = next((e for e in events if e["action"] == "schema_lookup"), None)
    if not first:
        return {"table_recall": 0.0, "column_recall": 0.0, "join_recall": 0.0, "looked_up": False}
    meta = (first.get("result") or {}).get("retrieval_metadata") or {}
    tables = {t.lower() for t in meta.get("matched_tables", [])}
    columns = {f"{c['table']}.{c['column']}".lower() for c in meta.get("matched_columns", [])}
    if not columns:  # legacy backend returns structured tables instead of matched_columns
        for table in (first.get("result") or {}).get("tables", []):
            for column in table.get("columns", []):
                columns.add(f"{table['name']}.{column['name']}".lower())
            tables.add(table.get("name", "").lower())
    rels = {((r.get("from_table") or "").lower(), (r.get("from_column") or "").lower(),
                          (r.get("to_table") or "").lower(), (r.get("to_column") or "").lower())
            for r in meta.get("relationships", [])}
    if not rels:  # legacy backend exposes foreign_keys per table
        for table in (first.get("result") or {}).get("tables", []):
            for fk in table.get("foreign_keys", []):
                rels.add(((table.get("name") or "").lower(), (fk.get("column") or "").lower(),
                          (fk.get("target_table") or "").lower(), (fk.get("target_column") or "").lower()))
    gold_tables = set(requirements["tables"])
    gold_columns = set(requirements["columns"])
    gold_joins = set()
    for item in requirements["join_keys"]:
        left, right = item.split("=")
        a, ca = left.split(".")
        b, cb = right.split(".")
        gold_joins.add((a, b, ca, cb))

    def join_hit(edges, keys):
        hits = 0
        for a, b, ca, cb in keys:
            if ((a, ca, b, cb) in edges) or ((b, cb, a, ca) in edges):
                hits += 1
        return hits

    return {
        "looked_up": True,
        "table_recall": len(tables & gold_tables) / max(len(gold_tables), 1),
        "column_recall": len(columns & gold_columns) / max(len(gold_columns), 1),
        "join_recall": (join_hit(rels, gold_joins) / len(gold_joins)) if gold_joins else 1.0,
        "tables": sorted(tables), "columns": sorted(columns),
    }


def build_eval_prompt(row, metadata, args, tokenizer, store=None, contract_id=None):
    """Build the exact prompt passed to the engine; return (prompt, metadata).

    ``contract_id`` wins over ``args.prompt_mode`` so a v3 run cannot silently
    emit a v1 prompt.  The metadata is stored on every record and in the run
    summary to prove which instruction the model actually saw.
    """
    prompt_mode = args.prompt_mode
    max_tools = args.max_tools
    if contract_id:
        from agent.runtime_contract import contract_for
        contract = contract_for(contract_id)
        prompt_mode = contract["prompt_mode"]
        max_tools = contract["max_tools"]
    catalog = "\n".join(t["name"] for t in metadata["tables"])
    if store is not None:
        catalog = "\n".join(store.table_names)
    prompt = build_prompt(row["question"], row.get("evidence", ""), catalog,
                          max_tools=max_tools, prompt_mode=prompt_mode)
    if args.chat_template:
        messages = [
            {"role": "system", "content":
             "You are a read-only SQLite database agent. Output exactly one action and nothing else. "
             "The body of <sql_execute> and <answer> must be raw SQL starting with SELECT or WITH, "
             "never JSON."},
            {"role": "user", "content": prompt},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    meta = {
        "prompt_version": prompt_version_for(prompt_mode),
        "prompt_mode": prompt_mode,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_prefix": prompt[:200],
    }
    return prompt, meta


def eval_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/bird_agent/val.jsonl")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-index", type=int, default=0,
                   help="0-based shard over the sampled rows (for multi-card eval)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--backend", choices=["legacy", "unified"], default="unified")
    p.add_argument("--retrieval-version", choices=["E1", "E1.1", "E1.2"], default="E1",
                   help="E1.1 must match the version used to generate the SFT data")
    p.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--model", default="artifacts/checkpoints/step_600_merged")
    p.add_argument("--adapter", default="")
    p.add_argument("--catalog-dir", default="artifacts/catalog")
    p.add_argument("--out", required=True)
    p.add_argument("--trace-dir", default="")
    p.add_argument("--resume-trace", action="store_true",
                   help="resume an ordered trace only when its provenance manifest matches")
    p.add_argument("--max-rounds", type=int, default=6)
    p.add_argument("--max-tools", type=int, default=4)
    p.add_argument("--max-schema-lookups", type=int, default=2)
    p.add_argument("--max-sql-executes", type=int, default=2)
    p.add_argument("--max-observation-tokens", type=int, default=1024)
    p.add_argument("--observation-budget", type=int, default=1024)
    p.add_argument("--observation-mode", choices=["legacy", "compact", "compact_v2"], default="compact")
    p.add_argument("--prompt-mode", choices=["query", "query_v3", "sft"], default="query")
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--chat-template", action="store_true",
                   help="wrap the frozen prompt with the model's native chat template")
    p.add_argument("--stop-after-action", action="store_true",
                   help="stop generation at the first complete action closing tag")
    p.add_argument("--force-first-schema-lookup", action="store_true")
    p.add_argument("--enable-value-lookup", action="store_true")
    p.add_argument("--timeout", type=int, default=10)
    p.add_argument("--score-mode", choices=["project_strict", "bird_set"], default="project_strict",
                   help="Historical project row-count+set rule, or official BIRD set-only; never mix silently")
    p.add_argument("--runtime-contract", choices=["", "A-e1.2-typed-v1", "A-e1.2-typed-v3"], default="",
                   help="Opt-in shared A train/eval configuration; preserves historical defaults otherwise")
    return p


def configure_contract(a):
    if a.runtime_contract:
        from agent.runtime_contract import contract_for
        contract = contract_for(a.runtime_contract)
        a.retrieval_version = contract["retrieval_version"]
        a.observation_mode = contract["observation_mode"]
        a.max_rounds, a.max_tools = contract["max_rounds"], contract["max_tools"]
        a.max_schema_lookups, a.max_sql_executes = (
            contract["max_schema_lookups"], contract["max_sql_executes"])
        a.max_observation_tokens = a.observation_budget = contract["max_observation_tokens"]
        a.max_context = a.max_model_len = contract["max_context"]
        a.score_mode, a.timeout = contract["score_mode"], contract["tool_timeout"]
        a.prompt_mode, a.backend = contract["prompt_mode"], "unified"
        a.chat_template = a.stop_after_action = a.force_first_schema_lookup = a.enable_value_lookup = False
    return a


def main():
    a = configure_contract(eval_parser().parse_args())

    from transformers import AutoTokenizer
    tokenizer_path = a.model if Path(a.model).is_dir() else a.model
    tokenizer = AutoTokenizer.from_pretrained(a.adapter or tokenizer_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    engine = (VLLMEngine(a.model, max_model_len=a.max_model_len,
                         gpu_memory_utilization=a.gpu_memory_utilization,
                         stop_after_action=a.stop_after_action)
              if a.engine == "vllm" else HFEngine(a.model, a.adapter or None))

    rows = stratified_sample(read_jsonl(a.data), a.limit, a.seed)
    try:
        rows = shard_rows(rows, a.shard_index, a.num_shards)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not rows:
        raise SystemExit(f"shard {a.shard_index}/{a.num_shards} is empty")
    config = EpisodeConfig(max_rounds=a.max_rounds, max_tools=a.max_tools,
                           max_schema_lookups=a.max_schema_lookups,
                           max_sql_executes=a.max_sql_executes,
                           max_observation_tokens=a.max_observation_tokens,
                           tool_timeout=a.timeout, max_context=a.max_context,
                           observation_mode=a.observation_mode,
                           force_first_schema_lookup=a.force_first_schema_lookup)
    if a.runtime_contract:
        from agent.runtime_contract import config as runtime_config
        config = runtime_config(a.runtime_contract)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trace = Path(a.trace_dir) if a.trace_dir else None
    if a.resume_trace and not trace:
        raise SystemExit("--resume-trace requires --trace-dir")
    records = []
    if trace:
        trace.mkdir(parents=True, exist_ok=True)
        journal = trace / "episodes.jsonl"
        if a.resume_trace:
            identity = resume_identity(a)
            manifest = trace / "resume_manifest.json"
            if manifest.exists():
                if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                    raise SystemExit(f"resume provenance mismatch: {manifest}")
            else:
                if journal.exists() and journal.stat().st_size:
                    raise SystemExit(f"existing trace has no resume manifest: {journal}")
                manifest.write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            records = load_resume_records(journal, rows)
            print(f"[eval] resuming {len(records)}/{len(rows)} records", flush=True)
        else:
            journal.unlink(missing_ok=True)

    metadata_cache, runtime_stores = {}, {}
    prompt_meta = {}
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        db_id = row["db_id"]
        if db_id not in metadata_cache:
            path = Path(row.get("metadata_path") or f"data/processed/bird_agent/metadata/{db_id}.json")
            metadata_cache[db_id] = json.loads(path.read_text(encoding="utf-8"))
        row = dict(row)
        metadata = metadata_cache[db_id]
        row["catalog_tables"] = [t["name"] for t in metadata["tables"]]
        store = None
        if a.runtime_contract:
            from agent.runtime_contract import load_store
            if db_id not in runtime_stores:
                runtime_stores[db_id] = load_store(a.catalog_dir, db_id, row["db_path"])
            store = runtime_stores[db_id]
        prompt, prompt_meta = build_eval_prompt(
            row, metadata, a, tokenizer, store=store,
            contract_id=a.runtime_contract or None)
        if index <= len(records):
            if records[index - 1].get("prompt_sha256") != prompt_meta["prompt_sha256"]:
                raise ValueError(f"resumed prompt mismatch: {row['id']}")
            continue
        schema_tool = build_backend(a.backend, row, tokenizer=tokenizer, catalog_dir=a.catalog_dir,
                                    token_budget=a.observation_budget,
                                    enable_value_lookup=a.enable_value_lookup,
                                    retrieval_version=a.retrieval_version,
                                    resolve_implicit_fks=bool(a.runtime_contract))
        sql_tool = SQLExecuteTool(row["db_path"], timeout=a.timeout, preview_rows=3,
                                  failure_policy="typed-v1" if a.runtime_contract else "legacy")
        state = run_episode(row, tokenizer, engine, schema_tool, sql_tool, config, prompt=prompt)
        record = episode_to_record(state, row)
        scored = score_sql(row["db_path"], record["final_sql"], row["gold_sql"], timeout=30,
                           score_mode=a.score_mode, typed=bool(a.runtime_contract))
        requirements = extract_requirements(row["gold_sql"], row["db_path"])
        record.update({
            "backend": a.backend,
            "retrieval_version": a.retrieval_version,
            "db_path": row["db_path"],
            "correct": scored["correct"],
            "valid": scored["ok"],
            "infrastructure_error": scored.get("infrastructure_error") or record["infrastructure_error"],
            "error_type": scored.get("error_type"),
            "score_mode": a.score_mode,
            "score_implementation_version": scored.get("score_implementation_version"),
            "usage": {**recall_from_events(record["tool_events"], requirements),
                      "source": "pre_encoding_metadata_not_visible_evidence"},
            "usage_visible": coverage_of(sqlite_requirements(row["db_path"], row["gold_sql"]),
                                         record["segments"]),
            "gold_requirements": requirements,
            "response_tokens": sum(len(s["ids"]) for s in record["segments"] if s["kind"] == "action"),
            "observation_tokens": sum(len(s["ids"]) for s in record["segments"] if s["kind"] == "observation"),
            "visible_lookup_observations": sum(
                1 for s in record["segments"]
                if s["kind"] == "observation" and "Relevant Database Context" in s.get("text", "")),
            "visible_relationship_observations": sum(
                1 for s in record["segments"]
                if s["kind"] == "observation" and "Relationships:" in s.get("text", "")),
            "fallback_observations": sum(
                1 for s in record["segments"]
                if s["kind"] == "observation" and "observation truncated to fit the budget" in s.get("text", "")),
        })
        record.update(prompt_meta)
        records.append(record)
        if trace:
            with (trace / "episodes.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                if a.resume_trace:
                    fh.flush()
                    os.fsync(fh.fileno())
        if index % 10 == 0:
            done = sum(1 for r in records if r["correct"])
            print(f"[eval] {index}/{len(rows)} ex={done} elapsed={time.monotonic() - started:.0f}s", flush=True)

    n = len(records)
    summary = {
        "runtime_contract": a.runtime_contract,
        "score_mode": a.score_mode,
        "backend": a.backend, "engine": a.engine, "model": a.model, "n": n,
        "model_config_sha256": (
            hashlib.sha256((Path(a.model) / "config.json").read_bytes()).hexdigest()
            if (Path(a.model) / "config.json").is_file() else None),
        "data": str(a.data),
        "data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
        "shard_index": a.shard_index,
        "num_shards": a.num_shards,
        "prompt_version": prompt_meta.get("prompt_version"),
        "prompt_mode": prompt_meta.get("prompt_mode", a.prompt_mode),
        "prompt_sha256": prompt_meta.get("prompt_sha256"),
        "prompt_sha256_unique": len({r.get("prompt_sha256") for r in records}),
        "prompt_prefix": prompt_meta.get("prompt_prefix"),
        "prompt_versions": sorted({r.get("prompt_version") for r in records}),
        "prompt_sha256_note": "summary hash/prefix are a sample; per-record values are in records.jsonl",
        "observation_mode": a.observation_mode,
        "retrieval_version": a.retrieval_version,
        "max_context": a.max_context, "max_model_len": a.max_model_len,
        "max_rounds": a.max_rounds, "max_tools": a.max_tools,
        "max_schema_lookups": a.max_schema_lookups,
        "max_sql_executes": a.max_sql_executes,
        "max_observation_tokens": a.max_observation_tokens,
        "observation_budget": a.observation_budget,
        "tool_timeout": a.timeout,
        "chat_template": a.chat_template, "stop_after_action": a.stop_after_action,
        "force_first_schema_lookup": a.force_first_schema_lookup,
        "enable_value_lookup": a.enable_value_lookup,
        "ex": sum(1 for r in records if r["correct"]) / max(n, 1),
        "valid": sum(1 for r in records if r["valid"]) / max(n, 1),
        "infra": sum(1 for r in records if r["infrastructure_error"]),
        "no_answer": sum(1 for r in records if r["finish_reason"] != "answer_submitted"),
        "finish_reasons": {k: sum(1 for r in records if r["finish_reason"] == k) for k in
                           {r["finish_reason"] for r in records}},
        "avg_tool_calls": sum(r["tool_calls"] for r in records) / max(n, 1),
        "avg_schema_lookups": sum(r["schema_lookups"] for r in records) / max(n, 1),
        "avg_sql_executes": sum(r["sql_executes"] for r in records) / max(n, 1),
        "avg_response_tokens": sum(r["response_tokens"] for r in records) / max(n, 1),
        "avg_observation_tokens": sum(r["observation_tokens"] for r in records) / max(n, 1),
        "avg_latency_ms": sum(r["latency_ms"] for r in records) / max(n, 1),
        "error_types": {k: sum(1 for r in records if r["error_type"] == k) for k in
                        {r["error_type"] for r in records}},
        "retrieval": {
            "table_recall": sum(r["usage"]["table_recall"] for r in records) / max(n, 1),
            "column_recall": sum(r["usage"]["column_recall"] for r in records) / max(n, 1),
            "join_recall": sum(r["usage"]["join_recall"] for r in records) / max(n, 1),
            "lookup_rate": sum(1 for r in records if r["usage"]["looked_up"]) / max(n, 1),
            "empty_rate": sum(1 for r in records if r["usage"]["looked_up"] and not r["usage"]["tables"]) / max(n, 1),
        },
        "visible_observation": {
            "lookup_observations": sum(r["visible_lookup_observations"] for r in records),
            "relationship_observations": sum(r["visible_relationship_observations"] for r in records),
            "fallback_observations": sum(r["fallback_observations"] for r in records),
            "relationship_rate": (sum(r["visible_relationship_observations"] for r in records)
                                  / max(sum(r["visible_lookup_observations"] for r in records), 1)),
        },
        "elapsed_s": round(time.monotonic() - started, 1),
        "records": str(out.with_suffix(".jsonl")),
    }
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    out.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in records) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False)[:800])
    gc.collect()


if __name__ == "__main__":
    main()

