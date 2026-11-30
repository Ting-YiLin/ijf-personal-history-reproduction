#!/usr/bin/env python3
"""Workpack second-pass selftest using synthetic inputs, never provider raw data."""
from __future__ import annotations
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def mod(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m

refit=mod('original_refit',ROOT/'02_PROGRAM/run_locked_refit.py')
exporter=mod('export_safe',ROOT/'02_PROGRAM/export_safe_return.py')
engine=refit.load_engine()
cfg,n=refit.verify_static()
assert n>=10
assert cfg['hgb']['learning_rate']==.05 and cfg['hgb']['max_iter']==200
assert cfg['hgb']['l2_regularization']==1. and cfg['hgb']['random_state']==20260930
assert not (ROOT/'01_FROZEN_SOURCE/PROGRAM/final_controller.py').exists()
assert not (ROOT/'01_FROZEN_SOURCE/PROGRAM/bootstrap_runtime.py').exists()
assert refit.run_frozen_selftest()
with tempfile.TemporaryDirectory() as td:
    work=Path(td)
    raw=work/'sample_raw.zip'
    mapping=work/'mapping.json'
    dataset={'J':6,'mapping':[{'task_group':f'task{k}',
                'alternatives':[f'{k}_item_{j}' for j in range(6)]} for k in range(200)]}
    mapping.write_text(json.dumps(dataset),encoding='utf-8')
    with zipfile.ZipFile(raw,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('purchases.csv','client_id,transaction_datetime,product_id\n'
                'h1,2018-11-26 10:00:00,0_item_0\n'
                'h2,2018-11-27 11:00:00,0_item_1\n')
    # Confirm synthetic event builder is viable without private source.
    cache=work/'synthetic.npz'
    info=engine.build_x5_cache(raw,dataset,date(2018,11,26).toordinal(),cache,progress=lambda x:None)
    assert info['mapped_events']==2 and info['tasks']==200
    # Wrong source/mapping SHA must never be silently accepted.
    try:refit.ensure_sha(raw,'0'*64,'NEGATIVE_TEST')
    except RuntimeError as e:assert 'HASH_MISMATCH' in str(e)
    else:raise AssertionError('SHA mismatch incorrectly accepted')
    try:refit.verify_inputs(raw,mapping)
    except RuntimeError as e:assert 'HASH_MISMATCH' in str(e)
    else:raise AssertionError('fake RAW incorrectly accepted')
    out=work/'one_shot_result';safe=out/'RETURN_SAFE_REVIEW';private=out/'PRIVATE_DO_NOT_UPLOAD'
    private.mkdir(parents=True);safe.mkdir()
    (private/'hgb_current.joblib').write_bytes(b'DO_NOT_INCLUDE_PRIVATE_MODEL')
    (private/'X5_REBUILT_MAPPED_EVENTS.npz').write_bytes(b'DO_NOT_INCLUDE_RAW_CACHE')
    (safe/'FINAL_REFIT_ACCEPTANCE.json').write_text(json.dumps({'status':'SYNTHETIC_TEST'}),encoding='utf-8')
    assert exporter.export(out)==0
    with zipfile.ZipFile(out/'IJF_X5_ORIGINAL_ONE_SHOT_RETURN_SAFE.zip') as z:
        assert z.testzip() is None
        assert z.namelist()==['RESULT/FINAL_REFIT_ACCEPTANCE.json']
        assert b'DO_NOT_INCLUDE_' not in z.read(z.namelist()[0])
    (safe/'FINAL_REFIT_ACCEPTANCE.json').write_bytes(b'INVALID_JSON')
    try:exporter.export(out)
    except json.JSONDecodeError:pass
    else:raise AssertionError('Malformed safe receipt accepted')
print('PASS_OFFLINE_SOURCE_AND_EXPORT_QA: immutable original HGB params, frozen engine tests, synthetic cache, negative SHA, private export exclusion')
