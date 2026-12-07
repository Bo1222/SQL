import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('prep_sprint',Path(__file__).resolve().parents[1]/'scripts/stage4_prepare_smoke.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_selects_only_cached_training_rows_and_full_groups():
    rows=[{'extra_info':{'question_id':str(i),'split':'rl','runtime_contract':'A-e1.2-typed-v1'}} for i in range(11)]
    assert m.select_indices(rows,{str(i):[] for i in range(10)},limit=16,group_size=4)==list(range(8))
    with pytest.raises(ValueError):m.select_indices(rows,{'1':[]},limit=16,group_size=4)
    rows[0]['extra_info']['split']='val'
    with pytest.raises(ValueError):m.select_indices(rows,{'0':[],'1':[],'2':[],'3':[]},limit=16,group_size=4)
