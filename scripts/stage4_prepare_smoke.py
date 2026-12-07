#!/usr/bin/env python3
"""Build a deterministic training-only subset for testing cache injection."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train.injection_offpolicy import load_injection_cache

def select_indices(rows, cache, *, limit=128, group_size=8):
    if group_size < 1 or limit < group_size:
        raise ValueError('invalid subset size')
    candidates=[]
    for index,row in enumerate(rows):
        extra=row.get('extra_info') or {}
        if extra.get('question_id') in cache:
            if extra.get('split')!='rl' or extra.get('runtime_contract')!='A-e1.2-typed-v1':
                raise ValueError('invalid smoke training row')
            candidates.append(index)
    count=min(len(candidates),limit)
    count-=count % group_size
    if count<group_size: raise ValueError('not enough cached training questions')
    return candidates[:count]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    import pandas as pd
    frame=pd.read_parquet(a.train)
    indices=select_indices(frame.to_dict('records'),load_injection_cache(a.cache))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    frame.iloc[indices].to_parquet(out,index=False)
    summary={'rows':len(indices),'train_sha256':hashlib.sha256(Path(a.train).read_bytes()).hexdigest(),
             'cache_sha256':hashlib.sha256(Path(a.cache).read_bytes()).hexdigest(),
             'output_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_suffix('.manifest.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
