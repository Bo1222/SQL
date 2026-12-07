#!/usr/bin/env python3
"""Audit sprint training updates and underfilled retries separately."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"\bstep:(\d+)\s+-\s+(.*)")
# run_m6_08m_rl.sh appends this header once per invocation, before any
# trainer metrics.  Each invocation starts a fresh in-memory retry counter.
LAUNCH = re.compile(r"^ALGO=dapo\s+TRAINER=dapo_ds\b")


def parse_value(value):
    if value in ("True", "False"):
        return value == "True"
    try:
        return float(value) if any(c in value for c in ".eE") else int(value)
    except ValueError:
        return value


def parse_events(text):
    updates, retries = {}, []
    session = 0
    seen_events = False
    for raw in ANSI.sub("", text).replace("\r", "\n").splitlines():
        if LAUNCH.search(raw):
            if seen_events:
                session += 1
                seen_events = False
            continue
        match = STEP.search(raw)
        if not match:
            continue
        step = int(match.group(1))
        row = {"step": step, "session": session}
        for field in match.group(2).split(" - "):
            key, sep, value = field.partition(":")
            if sep:
                row[key] = parse_value(value.strip())
        if row.get("ds/underfilled") is True:
            retries.append(row)
            seen_events = True
        elif "actor/entropy" in row and row.get("ds/underfilled") is False:
            if step in updates:
                raise ValueError(f"duplicate optimizer update {step}")
            updates[step] = row
            seen_events = True
    return [updates[s] for s in sorted(updates)], retries


def summarize(updates, retries, expected_steps):
    if [row["step"] for row in updates] != list(range(1, expected_steps + 1)):
        raise ValueError(f"optimizer steps are not exactly 1..{expected_steps}")
    if any(row["step"] not in range(1, expected_steps + 1) for row in retries):
        raise ValueError("retry has an invalid step")
    # Reconstruct chronological event order within each process. A retry for
    # a step precedes its successful update; a launch header resets the count.
    events = [(r.get("session", 0), r["step"], 0, i, r) for i, r in enumerate(retries)]
    events += [(r.get("session", 0), r["step"], 1, i, r) for i, r in enumerate(updates)]
    events.sort(key=lambda event: event[:4])
    counts = Counter()
    for session, step, is_update, _, row in events:
        counts.setdefault(session, 0)
        if not is_update:
            counts[session] += 1
        recorded = row.get("ds/underfilled_batches")
        if isinstance(recorded, bool) or not isinstance(recorded, int) or recorded != counts[session]:
            raise ValueError(f"retry count mismatch: session={session}, step={step}, "
                             f"log={recorded}, parsed={counts[session]}")
    metrics = ("actor/entropy", "actor/kl_loss", "actor/grad_norm", "ds/filter_rate")
    if any(not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k])
           for row in updates for k in metrics):
        raise ValueError("missing or nonfinite optimizer metrics")
    if any(abs(row.get("actor/kl_coef", -1) - 0.001) > 1e-9 for row in updates):
        raise ValueError("unexpected KL coefficient")
    return {"optimizer_updates": len(updates), "underfilled_attempts": len(retries),
            "underfilled_attempts_by_session": dict(sorted(counts.items())),
            "steps_with_underfilled_attempts": len({row["step"] for row in retries}),
            "retries_by_step": dict(sorted(Counter(row["step"] for row in retries).items())),
            "sampling_tokens_all_attempts": sum(int(r.get("ds/generated_tokens") or 0) for r in updates + retries),
            "injected_groups_in_successful_sampling_attempts": sum(int(r.get("op_inject/groups_injected") or 0) for r in updates),
            "injected_groups_underfilled_attempts": sum(int(r.get("op_inject/groups_injected") or 0) for r in retries),
            "optimizer_updates_with_shaped_tokens": sum(int(r.get("op_inject/shaped_tokens") or 0) > 0 for r in updates),
            "shaped_tokens_in_optimizer_updates": sum(int(r.get("op_inject/shaped_tokens") or 0) for r in updates),
            "entropy_min": min(r["actor/entropy"] for r in updates),
            "entropy_max": max(r["actor/entropy"] for r in updates),
            "entropy_below_0_02_steps": [r["step"] for r in updates if r["actor/entropy"] < 0.02],
            "max_reserved_gb": max(r.get("perf/max_memory_reserved_gb", 0) for r in updates),
            "last_step": updates[-1]["step"]}


def plot(updates, retries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [r["step"] for r in updates]
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    for ax, key, label in zip(axes, ("actor/entropy", "actor/kl_loss", "ds/filter_rate", "op_inject/groups_injected"),
                              ("Actor entropy", "KL loss", "Dynamic filter rate", "Injected groups\n(sampled batches)")):
        ax.plot(x, [r.get(key, float("nan")) for r in updates], linewidth=1)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    retry_counts = Counter(r["step"] for r in retries)
    for step, count in retry_counts.items():
        axes[-1].axvline(step, color="tab:red", alpha=min(0.7, 0.18 * count), linewidth=0.8)
    axes[-1].set_xlabel("Successful optimizer step (red lines: preceding underfilled attempts)")
    fig.suptitle("GRPO v2 training: successful updates and underfilled retries")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--expected-steps", type=int, default=150)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    raw = Path(args.log).read_bytes()
    updates, retries = parse_events(raw.decode("utf-8", errors="replace"))
    summary = summarize(updates, retries, args.expected_steps)
    summary["source_log"] = str(Path(args.log).resolve())
    summary["source_log_sha256"] = hashlib.sha256(raw).hexdigest()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "training_events.json").write_text(json.dumps({"updates": updates, "underfilled_attempts": retries}, indent=2) + "\n", encoding="utf-8")
    fields = ("step", "actor/entropy", "actor/kl_loss", "actor/grad_norm", "ds/filter_rate",
              "op_inject/groups_injected", "ds/generated_tokens", "timing_s/step", "perf/max_memory_reserved_gb")
    with (out / "training_updates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(updates)
    if args.plot:
        plot(updates, retries, out / "training_curves.png")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
