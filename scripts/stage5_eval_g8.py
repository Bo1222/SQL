#!/usr/bin/env python3
"""Run four-card G8 evaluation with shard-level resume and strict provenance.

Invoke after sourcing scripts/common_env.sh with CARDS=0,1,2,3. This entry point
intentionally refuses the held-out Test1534 input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage5_analyze_g8 as g8  # noqa: E402

CONTRACT = "A-e1.2-typed-v1"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(model, data):
    model, data = Path(model).resolve(), Path(data).resolve()
    allowed = {ROOT / "artifacts/datasets/val300.jsonl",
               ROOT / "artifacts/m6/refplan_20261127/opd/candidates_eval.jsonl",
               ROOT / "artifacts/m6/sprint_v2/m5_smoke/val4.jsonl",
               ROOT / "artifacts/m6/sprint_v2/m5_smoke/g8_smoke_quick.jsonl"}
    if data not in {path.resolve() for path in allowed}:
        raise ValueError("only the planned Val300, 177-question set, or four-question smoke data are allowed")
    files = sorted(model.glob("*.safetensors"))
    if not (model / "config.json").is_file() or not files:
        raise ValueError(f"incomplete model: {model}")
    return {"model": str(model), "data": str(data), "data_sha256": digest(data),
            "model_config_sha256": digest(model / "config.json"),
            "tokenizer_sha256": {name: digest(model / name) for name in
                ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json")
                if (model / name).is_file()},
            "weights": [{"file": f.name, "size": f.stat().st_size,
                         "mtime_ns": f.stat().st_mtime_ns} for f in files],
            "code_sha256": {name: digest(ROOT / name) for name in (
                "scripts/stage5_probe_pass8.py", "eval/evaluate_agent.py", "agent/sql_episode.py",
                "agent/runtime_contract.py", "tools/sql_worker.py", "tools/sql_execute.py",
                "reward/bird_ex_reward.py")},
            "contract": CONTRACT, "seed": 0, "n": 8, "shards": 4,
            "temperature": 1.0, "top_p": 1.0}


def expected_ids(data):
    ids = [r["id"] for r in read_jsonl(data)]
    if len(ids) < 4 or len(set(ids)) != len(ids):
        raise ValueError("dataset must contain at least four unique IDs")
    return [set(ids[i::4]) for i in range(4)]


def complete_shard(summary_path, info, shard, ids):
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        records = read_jsonl(summary_path.with_suffix(".jsonl"))
        actual = [row["id"] for row in records]
        return (summary["runtime_contract"] == CONTRACT
                and str(Path(summary["model"]).resolve()) == info["model"]
                and summary["data_sha256"] == info["data_sha256"]
                and summary["shard_index"] == shard and summary["num_shards"] == 4
                and summary["n"] == 8 and summary["seed"] == 0
                and summary["temperature"] == 1.0 and summary["top_p"] == 1.0
                and summary["questions"] == len(ids) == len(records)
                and len(set(actual)) == len(actual) and set(actual) == ids
                and all(r["n"] == 8 and len(r["rollouts"]) == 8 for r in records)
                and all(isinstance(sample.get("action_end_tokens"), list)
                        and sum(token != 151645 for token in sample["action_end_tokens"]) <= int(sample.get("action_truncated_count", 0))
                        for row in records for sample in row["rollouts"]))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0,1,2,3":
        raise SystemExit("source scripts/common_env.sh with CARDS=0,1,2,3 first")
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoTokenizer
    if torch.npu.device_count() != 4:
        raise SystemExit("four visible NPUs are required")
    if AutoTokenizer.from_pretrained(args.model).eos_token_id != 151645:
        raise SystemExit("model EOS mismatch")
    info, ids = provenance(args.model, args.data), expected_ids(args.data)
    info["gpu_memory_utilization"] = args.gpu_memory_utilization
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = out.with_name(out.stem + "_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest = shard_dir / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != info:
            raise SystemExit(f"provenance differs from existing manifest: {manifest}")
    else:
        if any(shard_dir.iterdir()):
            raise SystemExit(f"refusing existing shards without provenance: {shard_dir}")
        manifest.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    processes = []
    try:
        for i in range(4):
            summary = shard_dir / f"shard_{i}.json"
            if complete_shard(summary, info, i, ids[i]):
                print(f"shard {i}: already complete", flush=True)
                continue
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(i))
            command = [sys.executable, "-I", "-u", str(ROOT / "scripts/stage5_probe_pass8.py"),
                       "--data", info["data"], "--limit", "0", "--seed", "0", "--n", "8",
                       "--shard-index", str(i), "--num-shards", "4", "--model", info["model"],
                       "--runtime-contract", CONTRACT, "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                       "--out", str(summary), "--trace-dir", str(shard_dir / f"trace_{i}"), "--resume-trace"]
            log = (shard_dir / f"shard_{i}.log").open("w", encoding="utf-8")
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            processes.append((i, process))
            print(f"shard {i}: pid {process.pid}", flush=True)
        failed = [i for i, process in processes if process.wait() != 0]
        if failed:
            raise SystemExit(f"failed shards {failed}; inspect {shard_dir}")
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    records = []
    for i in range(4):
        summary = shard_dir / f"shard_{i}.json"
        if not complete_shard(summary, info, i, ids[i]):
            raise SystemExit(f"incomplete or mismatched shard: {summary}")
        records.extend(read_jsonl(summary.with_suffix(".jsonl")))
    records.sort(key=lambda r: r["id"])
    merged = out.with_suffix(".jsonl")
    merged.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    n = g8.validate_run("g8", records)
    result, _ = g8.summarize_run("g8", merged, records, n)
    result["action_eos_checked"] = sum(len(sample["action_end_tokens"])
                                       for row in records for sample in row["rollouts"])
    result["action_eos_violations"] = sum(token != 151645 for row in records
                                          for sample in row["rollouts"] for token in sample["action_end_tokens"])
    result["action_truncated_count"] = sum(int(sample.get("action_truncated_count", 0))
                                           for row in records for sample in row["rollouts"])
    result["provenance"] = info
    result["shards"] = [str(shard_dir / f"shard_{i}.json") for i in range(4)]
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("questions", "pass@1", "pass@8", "infra_rate")}), flush=True)


if __name__ == "__main__":
    main()
