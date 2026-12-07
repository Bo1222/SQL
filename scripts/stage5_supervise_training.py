#!/usr/bin/env python3
"""Recover this GRPO run if DAPO exhausts its generation-batch limit.

The running trainer is never interrupted. A retry first passes a fresh smoke
with the increased limit, then resumes from the latest optimizer checkpoint.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REFILL_ERROR = 'DAPO stopped after 3 consecutive underfilled batches'
FINISHED = 'DAPO training completed'
MIN_FREE_BYTES = 135_000_000_000
# User authorized removal of previous checkpoint artifacts absent from PLAN.md.
OLD_CHECKPOINTS = ('m0_smoke', 'm6_pilot2', 'merged_lr_diag_lr5e6_20_step10',
                   'merged_lr_diag_lr5e6_20_step20', 'merged_rl25')


def process_start(pid: int) -> str | None:
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, IndexError):
        return None


def matches_training(pid: int, out: Path) -> bool:
    try:
        args = [os.fsdecode(x) for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
        return 'train.entry_dapo' in args and f'trainer.default_local_dir={out}' in args
    except OSError:
        return False


def exit_reason(text: str) -> str:
    if REFILL_ERROR in text:
        return 'refill_limit'
    if FINISHED in text:
        return 'completed'
    return 'other_failure'


def open_process_files(root: Path) -> list[int]:
    users = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except PermissionError as exc:
                    raise RuntimeError('cannot safely check checkpoint usage') from exc
                except OSError:
                    continue
                if target == str(root) or target.startswith(str(root) + '/'):
                    users.append(int(proc.name))
                    break
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            raise RuntimeError('cannot safely check checkpoint usage') from exc
    return users


def reclaim_authorized_space(out: Path, minimum: int = MIN_FREE_BYTES) -> list[dict]:
    removed = []
    plan = (ROOT / 'PLAN.md').read_text(encoding='utf-8')
    base = (ROOT / 'artifacts/checkpoints').resolve()
    for name in OLD_CHECKPOINTS:
        if shutil.disk_usage(out).free >= minimum:
            break
        path = base / name
        if not path.exists():
            continue
        if name in plan or path.is_symlink() or path.resolve().parent != base:
            raise RuntimeError('cleanup candidate is referenced by PLAN or not an ordinary directory')
        if any(p.is_symlink() for p in path.rglob('*')) or open_process_files(path):
            raise RuntimeError('cleanup candidate contains symlinks or is in use')
        size = sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
        audit = ROOT / 'artifacts/m6/sprint_v2/training_recovery_cleanup.json'
        pending = {'path': str(path), 'bytes': size}
        record = {'reason': 'authorized old non-PLAN checkpoints to enable underfill recovery',
                  'removed': removed, 'pending': pending}
        temp = audit.with_suffix('.json.tmp')
        temp.write_text(json.dumps(record, indent=2) + '\n')
        os.replace(temp, audit)
        shutil.rmtree(path)
        removed.append(pending)
        record.update(removed=removed, pending=None)
        temp.write_text(json.dumps(record, indent=2) + '\n')
        os.replace(temp, audit)
    if shutil.disk_usage(out).free < minimum:
        raise RuntimeError('insufficient disk for safe training recovery after authorized cleanup')
    return removed


def wait_for_npus() -> None:
    while True:
        result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=30, check=True)
        if result.stdout.count('910B4') >= 4 and not re.search(r'^\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|', result.stdout, re.M):
            return
        time.sleep(30)


def write_state(out: Path, stage: str, **details) -> None:
    target = out / 'training_supervisor_state.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps({'stage': stage, 'updated_at': datetime.now(timezone.utc).isoformat(), **details}, indent=2) + '\n')
    os.replace(temp, target)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if (not out.is_dir() or out.parent != (ROOT / 'outputs/m6_08m').resolve()
            or out.name != args.run_name or not re.fullmatch(r'sprint_v2_train_[A-Za-z0-9_]+', args.run_name)):
        parser.error('requires a sprint v2 training output and run name')
    start = process_start(args.pid)
    if start is None or not matches_training(args.pid, out):
        raise SystemExit('matching detached trainer is not running')
    if args.dry_run:
        print(json.dumps({'ok': True, 'pid': args.pid, 'out': str(out), 'recovery_limit': 8}))
        return 0
    lock = (out / 'training_supervisor.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('training supervisor already active')
    log = ROOT / 'logs/m6_08m_rl' / f'{args.run_name}.log'
    offset = log.stat().st_size
    pid, retried = args.pid, False
    try:
        while True:
            write_state(out, 'monitoring', pid=pid, refill_limit=8 if retried else 4)
            while process_start(pid) == start:
                time.sleep(30)
            with log.open('rb') as f:
                f.seek(offset)
                reason = exit_reason(f.read().decode('utf-8', errors='replace'))
            if reason == 'completed':
                write_state(out, 'completed', pid=pid)
                return 0
            if reason != 'refill_limit' or retried:
                write_state(out, 'stopped', pid=pid, reason=reason, retried=retried)
                return 1
            write_state(out, 'waiting_for_npus', reason=reason)
            wait_for_npus()
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            smoke_name = f'sprint_v2_refill8_smoke_{stamp}'
            report = ROOT / 'artifacts/m6/sprint_v2' / f'{smoke_name}.json'
            env = {**os.environ, 'MAX_GEN_BATCHES': '8', 'MODE': 'smoke', 'RUN': '1',
                   'RUN_NAME': smoke_name, 'OUT': str(ROOT / 'outputs/m6_08m' / smoke_name), 'SMOKE_REPORT': str(report)}
            write_state(out, 'refill8_smoke', report=str(report))
            subprocess.run(['bash', 'scripts/stage4_train_grpo_v2.sh'], cwd=ROOT, env=env, check=True)
            wait_for_npus()
            removed = reclaim_authorized_space(out)
            offset = log.stat().st_size
            env.update(MODE='train', RUN_NAME=args.run_name, OUT=str(out))
            write_state(out, 'resuming', max_gen_batches=8, removed=removed)
            subprocess.run(['bash', 'scripts/stage4_train_grpo_v2.sh'], cwd=ROOT, env=env, check=True)
            pid = int((out / 'launcher.pid').read_text())
            start = process_start(pid)
            if start is None or not matches_training(pid, out):
                raise RuntimeError('resumed trainer did not start')
            retried = True
    except Exception as exc:
        write_state(out, 'failed', error_type=type(exc).__name__, error=str(exc))
        return 1
    finally:
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
