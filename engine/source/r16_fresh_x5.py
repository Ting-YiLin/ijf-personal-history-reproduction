#!/usr/bin/env python3
"""X5 raw->frozen-engine HGB candidate + TUNE origin provenance.

This adapter does NOT replace the historic engine. It invokes the frozen
R11/V8 engine's actual build_x5_cache, tune_and_train and score_dataset.
It never accepts R11 event-loss arrays or historical answers as calculation inputs.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
from datetime import date
from pathlib import Path


def file_sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**22), b''):
            h.update(block)
    return h.hexdigest()


def load_engine(path:Path):
    spec=importlib.util.spec_from_file_location('frozen_x5_science_engine',str(path))
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        raise ValueError('EMPTY_CSV_REFUSED')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lambda_provenance(engine,cache,chosen_maps):
    """Count TUNE events per task/band from frozen pre-outcome score state.
    A count>0 is fitted; zero is fallback. Not derived from lambda magnitude.
    """
    if len(chosen_maps)!=200: raise ValueError('EXPECTED_200_TASKS')
    res=[]
    slices=engine.task_slices(cache['task'],len(cache['task_hash']))
    for ti,(lo,hi) in enumerate(slices):
        state=engine.TaskState(6)
        counts={'0_2':0,'3_9':0,'10_plus':0}
        i=lo
        while i<hi:
            t=int(cache['t'][i]);j=i+1
            while j<hi and int(cache['t'][j])==t:j+=1
            batch=[]
            for ix in range(i,j):
                w=int(cache['week'][ix]);h=int(cache['hh'][ix]);day=int(cache['day'][ix]);y=int(cache['y'][ix])
                feat=state.score_features(h,t,day)
                if 9<=w<=10:
                    counts[engine.coarse_bin(int(feat['k']))]+=1
                batch.append((h,t,day,y))
            state.update_batch(batch)
            i=j
        for b in ('0_2','3_9','10_plus'):
            res.append({'task_index':ti,'task_hash':str(cache['task_hash'][ti]),
                        'depth_bin':b,'tune_events':counts[b],
                        'lambda_source':'FITTED_TUNE' if counts[b] else 'FALLBACK_NO_TUNE_EVENTS',
                        'selected_lambda_new_candidate':float(chosen_maps[ti][b])})
    if len(res)!=600:raise ValueError('EXPECTED_600_LAMBDA_CELLS')
    return res


def main():
    p=argparse.ArgumentParser(description='RAW to new HGB and fitted/fallback counts')
    p.add_argument('--raw-zip',required=True,type=Path)
    p.add_argument('--mapping',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--engine',type=Path,default=Path(__file__).resolve().parents[1]/'REFERENCE_READONLY/x5_science_engine_frozen.py')
    p.add_argument('--locks',type=Path,default=Path(__file__).resolve().parents[1]/'REFERENCE_READONLY/SOURCE_SHA256_LOCKS.json')
    a=p.parse_args()
    locks=json.loads(a.locks.read_text(encoding='utf-8'))
    required={'X5_ORIGINAL_H2_ENGINE':a.engine,'X5_RAW_SOURCE':a.raw_zip,'X5_PREOUTCOME_MAPPING':a.mapping}
    src_digests={k:file_sha(v) for k,v in required.items()}
    for k,v in src_digests.items():
        if v!=locks[k]: raise RuntimeError('LOCKED_SOURCE_SHA_MISMATCH:'+k)
    cfg=json.loads(a.config.read_text(encoding='utf-8'))
    if cfg.get('J')!=6 or len(cfg.get('lambda_grid',[]))!=9:raise ValueError('CFG_J_GRID_NOT_LOCKED')
    if set(cfg.get('hgb',{})) != {'learning_rate','max_iter','max_leaf_nodes','min_samples_leaf','l2_regularization','early_stopping','random_state'}:
        raise ValueError('CFG_HGB_PARAMS_INCOMPLETE')
    if 'POSTHOC_NEW_HGB_CANDIDATE' not in cfg['protocol_label']:
        raise ValueError('MUST_LABEL_NEW_CANDIDATE')
    engine=load_engine(a.engine)
    import numpy as np
    a.out.mkdir(parents=True,exist_ok=True)
    private=a.out/'PRIVATE_DO_NOT_PUBLISH'; private.mkdir(exist_ok=True)
    public=a.out/'SHAREABLE_AGGREGATES_REVIEW_RIGHTS';public.mkdir(exist_ok=True)
    cache_path=private/'X5_RAW_REBUILT_CACHE.npz'
    mapping=json.loads(a.mapping.read_text(encoding='utf-8'))
    build_result=engine.build_x5_cache(a.raw_zip,mapping,date(2018,11,26).toordinal(),cache_path,progress=print)
    cache_hash=file_sha(cache_path)
    cache=engine.load_cache(cache_path)
    maps,tune_rows,mod_cum,mod_cur,fit_meta=engine.tune_and_train(cache,cfg,'X5',progress=print)
    lambdas=lambda_provenance(engine,cache,maps)
    metrics,blocks,_,arr,_=engine.score_dataset(cache,cfg,'X5',maps,mod_cum,mod_cur,progress=print)
    events=int(len(arr['hh']))
    clusters=int(np.unique(arr['hh']).size)
    if events!=1_189_643 or clusters!=299_525 or len(maps)!=200:
        raise RuntimeError(f'FORMAL_POPULATION_MISMATCH events={events} households={clusters} tasks={len(maps)}')
    current=np.asarray(arr['nll_hgb_cur'],dtype=np.float64)
    cumulative=np.asarray(arr['nll_hgb_cum'],dtype=np.float64)
    if not np.isfinite(current).all() or not np.isfinite(cumulative).all():raise RuntimeError('NONFINITE_HGB_LOSSES')
    if current.size!=events:raise RuntimeError('HGB_EVENT_COUNT_MISMATCH')
    delta=current-cumulative
    reps=int(cfg['bootstrap_reps']);seed=int(cfg['bootstrap_seed'])
    if reps!=2000:raise ValueError('BOOTSTRAP_REPS_MUST_BE_2000')
    boot=engine.cluster_bootstrap_mean(delta,arr['hh'],reps,seed)
    ci=[float(np.quantile(boot,0.025)),float(np.quantile(boot,0.975))]
    new_rows=[]
    for model_name, result in metrics.items():
        for metric_name, value in result.items():
            if isinstance(value, (int, float)):
                new_rows.append({'scope':'overall','block':'ALL','model':model_name,'metric':metric_name,
                                 'value':value,'events':result.get('events'),
                                 'status':'FRESH_RAW_RESULT_FROZEN_DESIGN'})
    for block_name, block_metrics in blocks.items():
        for model_name, result in block_metrics.items():
            for metric_name, value in result.items():
                if isinstance(value, (int, float)):
                    new_rows.append({'scope':'block','block':block_name,'model':model_name,'metric':metric_name,
                                     'value':value,'events':result.get('events'),
                                     'status':'FRESH_RAW_RESULT_FROZEN_DESIGN'})
    write_csv(public/'X5_FRESH_RAW_MODEL_METRICS.csv',new_rows)
    write_csv(public/'X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv',lambdas)
    np.savez_compressed(private/'X5_EVENT_LOSSES_PRIVATE.npz',**arr)
    fit_cells=sum(x['lambda_source']=='FITTED_TUNE' for x in lambdas)
    summary={'status':'PASS_NEW_CANDIDATE_RAW_TO_RESULTS',
        'historical_hgb_model_replay':False,'model_refit':True,
        'source_policy':'PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN',
        'mapping_regenerated':False,'mapping_use':'APPROVED_FROZEN_PREOUTCOME_DESIGN_INPUT',
        'fresh_raw_tuning':True,'fresh_cache_sha256':cache_hash,
        'protocol_label':cfg['protocol_label'],'x5_eval_events':events,'households':clusters,'tasks':200,
        'hgb_current_nll':float(current.mean()),'hgb_cumulative_nll':float(cumulative.mean()),
        'current_minus_cumulative':float(delta.mean()),'cluster_bootstrap_ci95':ci,
        'fitted_lambda_cells_NEW':fit_cells,'fallback_lambda_cells_NEW':600-fit_cells,
        'historical_415_claim_reproduced':False,
        'engine_sha256':src_digests['X5_ORIGINAL_H2_ENGINE'],
        'raw_sha256':src_digests['X5_RAW_SOURCE'],
        'mapping_sha256':src_digests['X5_PREOUTCOME_MAPPING'],
        'fresh_cache_sha256':cache_hash,'config_sha256':file_sha(a.config),
        'fit_meta':fit_meta,'runtime':{'python':sys.version.split()[0],'numpy':np.__version__},
        'do_not_release_private_folder':True,
        'new_result_csv_sha256':file_sha(public/'X5_FRESH_RAW_MODEL_METRICS.csv'),
        'lambda_flags_csv_sha256':file_sha(public/'X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv')}
    try:
        import sklearn
        summary['runtime']['scikit_learn']=sklearn.__version__
    except ImportError:pass
    # Lock fresh results BEFORE comparing to R11 historical reference.
    (public/'FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
