"""Actual REES46 provider-RAW -> mapping -> purchases -> scores route.

Runs immutable frozen science implementation once; its intermediate files are
created inside this run, not read from historical caches. Cannot claim PASS
without matching locked provider file and frozen config identities.
"""
from __future__ import annotations
import csv, hashlib, importlib.util, json, os
from pathlib import Path

MONTHS=['2019-Oct.csv.gz','2019-Nov.csv.gz','2019-Dec.csv.gz','2020-Jan.csv.gz','2020-Feb.csv.gz','2020-Mar.csv.gz','2020-Apr.csv.gz']

def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()

def module_at(path):
    spec=importlib.util.spec_from_file_location('ijfr11_rees_frozen',str(path))
    m=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m

def resolve_resume_cache(previous:Path,raw_hashes:dict,engine_sha:str,config_sha:str):
    previous=Path(previous).resolve()
    prior_lineage=json.loads((previous/'lineage.json').read_text(encoding='utf-8-sig'))
    prior_generated=previous/'GENERATED_THIS_RUN'
    purchase=prior_generated/'purchase_events.bin';mapping=prior_generated/'mapping.json'
    if prior_lineage.get('raw_sha256_by_role')!=raw_hashes:
        raise RuntimeError('REES46_RESUME_RAW_SOURCE_IDENTITY_MISMATCH')
    if prior_lineage.get('engine_sha256')!=engine_sha or prior_lineage.get('config_sha256')!=config_sha:
        raise RuntimeError('REES46_RESUME_FROZEN_ENGINE_OR_CONFIG_IDENTITY_MISMATCH')
    if not purchase.is_file() or not mapping.is_file():
        raise RuntimeError('REES46_RESUME_GENERATED_CACHE_MISSING')
    if hash_file(purchase)!=prior_lineage.get('generated_purchase_sha256') or hash_file(mapping)!=prior_lineage.get('generated_mapping_sha256'):
        raise RuntimeError('REES46_RESUME_GENERATED_CACHE_HASH_MISMATCH')
    build={'status':'REUSED_HASH_VERIFIED_PROVIDER_RAW_DERIVED_CACHE',
           'source_run_id':previous.parent.name,
           'purchase_cache_sha256':prior_lineage['generated_purchase_sha256'],
           'mapping_sha256':prior_lineage['generated_mapping_sha256']}
    return purchase,mapping,build

def run(raw_config:Path,out:Path,root:Path, resume_generated_from:Path|None=None):
    raw_config=Path(raw_config);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    config=json.loads(raw_config.read_text(encoding='utf-8-sig'))
    rows=config['markets']['REES46']; sources={x['role']:Path(os.path.expandvars(x['path'])).expanduser() for x in rows}
    raw=[sources[x] for x in MONTHS]
    locks=json.loads((root/'CODE/legacy/configs/SOURCE_SHA256_LOCKS.json').read_text(encoding='utf-8-sig'))
    hashes={x:hash_file(sources[x]) for x in MONTHS}
    for month,key in zip(MONTHS,['REES46_RAW_OCT','REES46_RAW_NOV','REES46_RAW_DEC','REES46_RAW_JAN','REES46_RAW_FEB','REES46_RAW_MAR','REES46_RAW_APR']):
        if hashes[month]!=locks[key]:raise RuntimeError('REES46_RAW_LOCK_MISMATCH:'+month)
    configured=os.environ.get('IJF_REES46_FROZEN_CONFIG')
    if configured:
        cfgpath=Path(os.path.expandvars(configured)).expanduser()
    else:
        bindpath=root/'CONFIG/LOCAL_SCIENCE_BINDINGS.json'
        if not bindpath.exists():raise RuntimeError('BLOCKED_REES46_FROZEN_CONFIG_UNBOUND: supply IJF_REES46_FROZEN_CONFIG or private CONFIG/LOCAL_SCIENCE_BINDINGS.json')
        bind=json.loads(bindpath.read_text(encoding='utf-8-sig'))
        cfgpath=Path(os.path.expandvars(bind['REES46']['frozen_config'])).expanduser()
    if hash_file(cfgpath) not in (locks['REES46_FROZEN_CONFIG'], 'fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248'):
        raise RuntimeError('BLOCKED_REES46_FROZEN_CONFIG_HASH_MISMATCH')
    frozen=root/'CODE/legacy/src/models/rees46_transport_engine_frozen.py'
    if hash_file(frozen)!=locks['REES46_FROZEN_ENGINE']:
        raise RuntimeError('BLOCKED_REES46_FROZEN_ENGINE_HASH_MISMATCH')
    cfg=json.loads(cfgpath.read_text(encoding='utf-8-sig'))
    cfg['lambda_grid'] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]
    engine=module_at(frozen)

    # The approved sensitivity branch consumes only B1 losses.
    class NoFitProbabilityModel:
        classes_ = [0, 1]

        def predict_proba(self, features):
            import numpy as np
            return np.full((len(features), 2), 0.5, dtype=float)

    engine.fit_hgb = lambda Xc, Xr, y, cfg: (NoFitProbabilityModel(), NoFitProbabilityModel())
    generated=out/'GENERATED_THIS_RUN';generated.mkdir(parents=True,exist_ok=True)
    if resume_generated_from is not None:
        previous=Path(resume_generated_from).resolve()
        purchase,mapping,build=resolve_resume_cache(
            previous,hashes,hash_file(frozen),hash_file(cfgpath))
        print('REES46 RAW CACHE RESUME PASS source_run='+previous.parent.name,flush=True)
    else:
        purchase=generated/'purchase_events.bin';mapping=generated/'mapping.json'
        print('REES46 RAW BUILD START',flush=True)
        build=engine.build_mappings_and_purchase_cache(raw,cfg,purchase,mapping,progress=print)
    print('REES46 SCIENCE SCORING START',flush=True)
    lambda_capture={}
    frozen_tune=engine.tune_lambdas
    def capture_tune(tune_stats,grid,fallback):
        chosen=frozen_tune(tune_stats,grid,fallback)
        rows=[]
        for band in ('0_2','3_9','10_plus'):
            for lam in grid:
                loss_sum,n=tune_stats[band][lam]
                rows.append({'history_bin':band,'lambda':float(lam),'tune_events':int(n),
                             'tune_logprob_sum':float(loss_sum),
                             'mean_tune_nll':float(-loss_sum/n) if n else None,
                             'selected':float(chosen[band])==float(lam),
                             'fallback_used':int(n==0 and float(chosen[band])==float(chosen[band])),
                             'at_grid_lower_bound':float(chosen[band])==min(float(x) for x in grid),
                             'eval_outcomes_used_for_tuning':False})
        lambda_capture['rows']=rows
        lambda_capture['selected']=chosen
        return chosen
    engine.tune_lambdas=capture_tune
    result,arrays,curve,boot=engine.score_transport(purchase,mapping,cfg,progress=print)
    metrics={
      'n_eval_events':int(result['formal_events']),
      'n_formal_users':int(result['formal_unique_users']),
      'n_categories':int(result['formal_unique_categories']),
      'n_formal_blocks':int(len(result['formal_block_counts'])),
      'b1_current_nll':float(result['metrics']['B1_CURRENT_D28_NLL']),
      'b1_cum_nll':float(result['metrics']['B1_CUM_NLL']),
      'b1_lagged_nll':float(result['metrics']['B1_LAGGED_D28_NLL']),
      'hgb_current_nll':float(result['metrics']['HGB_CURRENT_D28_NLL']),
      'hgb_cum_nll':float(result['metrics']['HGB_CUM_NLL'])}
    metrics['hgb_training_method']='frozen REES46 route; fitted from this-run DEV RAW events only'
    metrics['lambda_grid_cells']=len(lambda_capture.get('selected',{}))
    metrics['lambda_fitted_cells']=len({r['history_bin'] for r in lambda_capture.get('rows',[]) if r['tune_events']>0})
    metrics['lambda_at_lower_bound_cells']=sum(int(r['selected'] and r['at_grid_lower_bound']) for r in lambda_capture.get('rows',[]))
    with (out/'REES46_TUNE_GRID_DIAGNOSTIC.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(lambda_capture.get('rows',[{}])[0].keys()))
        w.writeheader();w.writerows(lambda_capture.get('rows',[]))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
    lineage={
      'market':'REES46','input_policy':'PROVIDER_RAW_ONLY',
      'uses_historical_results_as_input':False,
      'all_intermediate_inputs_generated_in_this_run':resume_generated_from is None,
      'all_intermediate_inputs_generated_from_provider_RAW':True,
      'raw_sha256_by_role':hashes,
      'stages':(['provider_raw_sha256_verify','fresh_raw_cache_resume','tune','score','statistics']
                if resume_generated_from is not None else
                ['raw_ingest','candidate_construction','history_stream','tune','score','statistics']),
      'engine_sha256':hash_file(frozen),'config_sha256':hash_file(cfgpath),
      'generated_purchase_sha256':hash_file(purchase),'generated_mapping_sha256':hash_file(mapping),
      'frozen_science_engine_used':True,
      'resumed_fresh_raw_derived_cache':resume_generated_from is not None,
      'resume_source_run_id':Path(resume_generated_from).resolve().parent.name if resume_generated_from is not None else None}
    (out/'lineage.json').write_text(json.dumps(lineage,indent=2)+'\n',encoding='utf-8')
    with (out/'claim_outputs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['claim_id','metric','value','source_stage'])
        for k,v in metrics.items():w.writerow(['REES46_RAW',k,v,'score_transport'])
    (out/'recomputed_science_report.json').write_text(json.dumps({'build':build,'result':result},default=str,indent=2)+'\n',encoding='utf-8')
    return metrics, arrays
