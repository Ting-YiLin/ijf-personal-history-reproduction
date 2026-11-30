#!/usr/bin/env python3
"""One-shot X5-only refit with ORIGINAL frozen October 2026 HGB config.

No model search, tuning of HGB, legacy NLL input, or REES46 execution.
The model object produced is a NEW fit, even if aggregate results match history.
"""
from __future__ import annotations
import argparse
import csv
from datetime import date
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ORIGINAL_SHA={
 'engine':'691cce382d17e6485cde635658cf899d7a428c5c11d5e5ec565429f1d0addf37',
 'config':'44020adb85c892e5861ca644781acaf3969c6459487e4be1f5a3809704725252',
 'wheel_lock':'00a7180025a9a8e3713ffe0e57a43e46cbc6bf86adbc02942b700b847be593b2',
 'selftest':'58c2e80a94282298fd43c9af14d4019b92a63e418bd1521b30d870648e13758f',
 'raw':'866ace4ff511aa3ad548efba204b61c48048f020ba327616fafc2939c1e00362',
 'mapping':'08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb',
}
EXPECTED={'events':1189643,'households':299525,'tasks':200,'train_rows':953943,
          'mapped_events':2813104,'eval_weeks':[11,12,13,14,15,16]}
TOL_NLL=1e-6
ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'01_FROZEN_SOURCE'
ENGINE=FROZEN/'PROGRAM/science_engine.py'
CONFIG=FROZEN/'CONTROL/FINAL_CONFIG.json'
WHEELS=FROZEN/'CONTROL/RUNTIME_WHEELS.json'
SELFTEST=FROZEN/'PROGRAM/self_tests.py'
HIST=FROZEN/'EVIDENCE/HGB_X5_EVENT_RECEIPT.json'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def ensure_sha(p, wanted, code):
    if not p.is_file():raise RuntimeError(code+'_FILE_MISSING')
    if digest(p).lower()!=wanted.lower():raise RuntimeError(code+'_HASH_MISMATCH')


def verify_bundle_manifest():
    manifest=ROOT/'MANIFEST_SHA256.csv'
    with manifest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise RuntimeError('EMPTY_WORKPACK_MANIFEST')
    for r in rows:
        p=ROOT/r['relative_path']
        if not p.is_file() or int(r['size_bytes'])!=p.stat().st_size or digest(p)!=r['sha256']:
            raise RuntimeError('WORKPACK_INTEGRITY_FAILED:'+r['relative_path'])
    return len(rows)


def verify_static():
    n=verify_bundle_manifest()
    for p,k in [(ENGINE,'engine'),(CONFIG,'config'),(WHEELS,'wheel_lock'),(SELFTEST,'selftest')]:
        ensure_sha(p,ORIGINAL_SHA[k],'FROZEN_'+k.upper())
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    if cfg.get('J')!=6 or cfg.get('hgb')!={
       'learning_rate':0.05,'max_iter':200,'max_leaf_nodes':31,'min_samples_leaf':20,
       'l2_regularization':1.0,'early_stopping':False,'random_state':20260930}:
       raise RuntimeError('ORIGINAL_FROZEN_HGB_SPEC_MISMATCH')
    if cfg['raw']['C']['sha256']!=ORIGINAL_SHA['raw'] or cfg['mappings']['C']['sha256']!=ORIGINAL_SHA['mapping']:
       raise RuntimeError('FROZEN_SOURCE_BINDINGS_MISMATCH')
    if cfg['calendar']['C']['week1_monday']!='2018-11-26' or cfg['phases']['primary_eval']!=[11,16]:
       raise RuntimeError('FROZEN_CLOCK_MISMATCH')
    return cfg,n


def versions():
    import numpy, scipy, sklearn, joblib, threadpoolctl, psutil
    return {'python':platform.python_version(),'numpy':numpy.__version__,
            'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,
            'joblib':joblib.__version__,'threadpoolctl':threadpoolctl.__version__,
            'psutil':psutil.__version__}


def verify_runtime():
    if sys.version_info[:2]!=(3,13):raise RuntimeError('PYTHON_313_REQUIRED')
    declared=json.loads(WHEELS.read_text(encoding='utf-8'))
    actual=versions()
    for name in ('numpy','scipy','scikit-learn','joblib','threadpoolctl','psutil'):
        declared_version=next(x['version'] for x in declared['packages'] if x['name']==name)
        if actual[name]!=declared_version:
            raise RuntimeError(f'DECLARED_RUNTIME_MISMATCH_{name}:locked={declared_version},actual={actual[name]}')
    return actual


def verify_inputs(raw,mapping):
    ensure_sha(raw,ORIGINAL_SHA['raw'],'X5_RAW')
    ensure_sha(mapping,ORIGINAL_SHA['mapping'],'X5_PREOUTCOME_MAPPING')
    info=json.loads(mapping.read_text(encoding='utf-8'))
    if int(info.get('J',0))!=6 or len(info.get('mapping',[]))!=200:
        raise RuntimeError('X5_PREOUTCOME_MAPPING_SCHEMA_INVALID')
    return info


def load_engine():
    spec=importlib.util.spec_from_file_location('locked_original_engine',str(ENGINE))
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m


def run_frozen_selftest():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='ijf_x5_precheck_') as tmp:
        env=os.environ.copy()
        env['PYTHONUTF8']='1'
        env['PYTHONPATH']=str(ENGINE.parent)+os.pathsep+env.get('PYTHONPATH','')
        q=subprocess.run([sys.executable,str(SELFTEST)],cwd=tmp,env=env,capture_output=True,text=True,timeout=120)
        if q.returncode!=0 or 'SELF_TEST_PASS' not in q.stdout:
            raise RuntimeError('ORIGINAL_SELF_TEST_FAILED:'+q.stdout[-500:]+q.stderr[-500:])
    return True


def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def aggregate_pass(engine,cache,cfg,logger):
    import numpy as np
    maps,tune_rows,hgb_cum,hgb_cur,meta=engine.tune_and_train(cache,cfg,'C',progress=logger)
    if meta['train_rows']!=EXPECTED['train_rows'] or len(maps)!=EXPECTED['tasks']:
        raise RuntimeError('FROZEN_TRAIN_POPULATION_MISMATCH')
    for model,label in ((hgb_cur,'current'),(hgb_cum,'cumulative')):
        if list(map(int,model.classes_)) != list(range(6)):
            raise RuntimeError('FROZEN_MODEL_CLASSES_NOT_SIX_'+label)
        args=model.get_params()
        if any(args[k]!=v for k,v in cfg['hgb'].items()):
            raise RuntimeError('FITTED_MODEL_HYPERPARAMETER_MISMATCH_'+label)
    metrics,blocks,ext,arr,task_nll=engine.score_dataset(cache,cfg,'C',maps,hgb_cum,hgb_cur,progress=logger)
    if int(len(arr['hh']))!=EXPECTED['events']:
        raise RuntimeError('FROZEN_EVAL_EVENT_MISMATCH')
    if int(np.unique(arr['hh']).size)!=EXPECTED['households']:
        raise RuntimeError('FROZEN_EVAL_HOUSEHOLD_MISMATCH')
    if int(np.unique(arr['task']).size)!=EXPECTED['tasks']:
        raise RuntimeError('FROZEN_EVAL_TASK_MISMATCH')
    current=np.asarray(arr['nll_hgb_cur'],dtype=np.float64)
    cum=np.asarray(arr['nll_hgb_cum'],dtype=np.float64)
    if not np.isfinite(current).all() or not np.isfinite(cum).all():
        raise RuntimeError('NONFINITE_FROZEN_HGB_LOSSES')
    cur_score=float(current.mean());cum_score=float(cum.mean())
    if abs(cur_score-float(metrics['HGB_CURRENT_D28']['mean_nll']))>1e-10 or abs(cum_score-float(metrics['HGB_CUM']['mean_nll']))>1e-10:
        raise RuntimeError('INDEPENDENT_AGGREGATION_MISMATCH')
    return meta,cur_score,cum_score,float((current-cum).mean()),(hgb_cum,hgb_cur),arr


def run(args):
    cfg,tracked=verify_static()
    actual=verify_runtime()
    raw=Path(args.raw_zip) if args.raw_zip else Path(os.path.expandvars(cfg['raw']['C']['path']))
    mapping=Path(args.mapping) if args.mapping else Path(os.path.expandvars(cfg['mappings']['C']['path']))
    mapping_json=verify_inputs(raw,mapping)
    run_frozen_selftest()
    if args.preflight:
        print(json.dumps({'status':'PASS_PRECHECK_ONLY','package_files':tracked,
              'frozen_sha256':{'engine':ORIGINAL_SHA['engine'],'config':ORIGINAL_SHA['config']},
              'source_sha256':{'raw':ORIGINAL_SHA['raw'],'mapping':ORIGINAL_SHA['mapping']},
              'runtime':actual},ensure_ascii=False,indent=2))
        return 0
    if not args.out:
        raise RuntimeError('OUTPUT_DIR_REQUIRED')
    out=Path(args.out)
    if out.exists():
        raise RuntimeError('ONE_SHOT_OUTPUT_ALREADY_EXISTS_USE_NEW_OUTPUT_LOCATION_AFTER_USER_REVIEW')
    out.mkdir(parents=True,exist_ok=False)
    private=out/'PRIVATE_DO_NOT_UPLOAD'
    share=out/'RETURN_SAFE_REVIEW'
    private.mkdir();share.mkdir()
    atomic_json(out/'RUN_STARTED.json',{'status':'STARTED_ONE_SHOT','model_identity':'FRESH_REFIT_ORIGINAL_OCT_CONFIGURATION',
         'engine_sha256':ORIGINAL_SHA['engine'],'config_sha256':ORIGINAL_SHA['config'],
         'raw_sha256':ORIGINAL_SHA['raw'],'mapping_sha256':ORIGINAL_SHA['mapping'],
         'runtime':actual,'no_automatic_retry':True})
    logs=[]
    def log(s):
        line=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+str(s)
        print(line,flush=True)
        logs.append(line)
        (private/'EXECUTION_LOG.txt').write_text('\n'.join(logs)+'\n',encoding='utf-8')
    try:
        log('X5_ONE_SHOT_RAW_CACHE_REBUILD_START')
        engine=load_engine()
        cache_path=private/'X5_REBUILT_MAPPED_EVENTS.npz'
        cache_meta=engine.build_x5_cache(raw,mapping_json,date(2018,11,26).toordinal(),cache_path,progress=log)
        if cache_meta['mapped_events'] != EXPECTED['mapped_events'] or cache_meta['tasks']!=EXPECTED['tasks']:
            raise RuntimeError('RAW_DERIVED_CACHE_IDENTITY_MISMATCH')
        cache=engine.load_cache(cache_path)
        if int(len(cache['task_hash']))!=200:raise RuntimeError('TASK_COUNT_NOT_200')
        model_meta,cur,cum,delta,models,arr=aggregate_pass(engine,cache,cfg,log)
        # First record fresh aggregate evidence without reading historic scores.
        fresh={'status':'FRESH_RESULT_LOCKED_BEFORE_HISTORICAL_COMPARISON',
            'model_identity':'NEW_FIT_USING_OCT_2026_ORIGINAL_FROZEN_PARAMETERS_NOT_ORIGINAL_OCT3_OBJECT',
            'model_refit':True,'original_oct3_serialized_model_found':False,
            'training_rows':model_meta['train_rows'],'evaluation_events':len(arr['hh']),
            'unique_households':int(__import__('numpy').unique(arr['hh']).size),'tasks':200,
            'hgb_current_nll':cur,'hgb_cumulative_nll':cum,'current_minus_cumulative':delta,
            'fitted_classes':model_meta,'engine_sha256':ORIGINAL_SHA['engine'],
            'config_sha256':ORIGINAL_SHA['config'],'source_raw_sha256':ORIGINAL_SHA['raw'],
            'mapping_sha256':ORIGINAL_SHA['mapping'],'rebuilt_cache_sha256':digest(cache_path),
            'runtime':actual,
            'privacy': 'Only aggregate JSON for sharing; provider RAW, cache, rows, and fitted model objects remain private'}
        atomic_json(share/'FRESH_RESULT_LOCK_BEFORE_COMPARE.json',fresh)
        log('FRESH_RESULT_IMMUTABLY_RECORDED_BEFORE_HISTORICAL_COMPARISON')
        model_artifacts_saved=False
        try:
            import joblib
            for name,model in zip(('hgb_cumulative.joblib','hgb_current.joblib'),models):
                joblib.dump(model,private/name,compress=3)
            atomic_json(private/'NEW_MODEL_OBJECT_HASHES_LOCAL_ONLY.json',
                        {n:digest(private/n) for n in ('hgb_current.joblib','hgb_cumulative.joblib')})
            model_artifacts_saved=True
        except Exception as model_error:
            log('MODEL_ARTIFACT_SAVE_FAILED_FRESH_AGGREGATES_PRESERVED:'+type(model_error).__name__)
        historical=json.loads(HIST.read_text(encoding='utf-8'))
        if historical['status']!='PASS_HGB_EVENT_LOSS_REPLAY' or historical['events']!=EXPECTED['events']:
            raise RuntimeError('HISTORICAL_REFERENCE_RECEIPT_INVALID')
        diffs={'hgb_current_nll':cur-float(historical['hgb_current_nll']),
               'hgb_cumulative_nll':cum-float(historical['hgb_cumulative_nll'])}
        match=all(abs(v)<=TOL_NLL for v in diffs.values())
        verdict={'status':'PASS_FRESH_REFIT_AGGREGATES_MATCH_HISTORICAL' if match else 'BLOCKED_FRESH_REFIT_NUMERICAL_MISMATCH',
             'evidence_status':'NEW_MODEL_REFIT_NOT_ORIGINAL_SERIALIZED_OBJECT',
             'not_proof_of_original_oct3_model_identity':True,'source_input_locked':True,
             'fresh_result_sha256':digest(share/'FRESH_RESULT_LOCK_BEFORE_COMPARE.json'),
             'tolerance_nll_absolute':TOL_NLL,
             'historical_reference':{'current':historical['hgb_current_nll'],
                                     'cumulative':historical['hgb_cumulative_nll'],
                                     'paired_delta':historical['paired_delta']},
             'fresh':{'current':cur,'cumulative':cum,'paired_delta':delta},
             'new_fitted_model_artifacts_saved_privately':model_artifacts_saved,
             'signed_differences':diffs,'runtime':actual,'no_auto_retraining':True,
             'next_action':'Report for manuscript evidence judgement; no auto tuning or retry'}
        atomic_json(share/'FINAL_REFIT_ACCEPTANCE.json',verdict)
        log(verdict['status'])
        print(json.dumps(verdict,indent=2,ensure_ascii=False))
        return 0 if match else 3
    except BaseException as exc:
        error={'status':'BLOCKED_ORIGINAL_REFIT','error':type(exc).__name__,
               'error_code':'SEE_PRIVATE_EXECUTION_LOG_FOR_DETAILS','no_auto_retraining':True,
               'next_action':'Stop, preserve private run locally, report error and request explicit scientific review'}
        atomic_json(share/'STOP_REASON.json',error)
        log('BLOCKED_ORIGINAL_REFIT')
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw-zip',type=str)
    p.add_argument('--mapping',type=str)
    p.add_argument('--out',type=str)
    p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    try:return run(a)
    except Exception as exc:
        print('BLOCKED_ORIGINAL_REFIT:',type(exc).__name__,str(exc),file=sys.stderr)
        return 4

if __name__=='__main__':raise SystemExit(main())
