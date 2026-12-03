#!/usr/bin/env python3
"""Fresh original HGB-26 fit using the deployed path-free science lock; no historical lambda input."""
import argparse, importlib.util, importlib.metadata as md, json, os, sys, platform
from pathlib import Path
from datetime import date
from cloud_control import cloud_only,sha
ENGINE_SHA='691cce382d17e6485cde635658cf899d7a428c5c11d5e5ec565429f1d0addf37'
CONFIG_SHA='b36dca8ba2e9cef03e8b9b2fae9d01e59f1463d17f48189228320170391e81ad'
RAW_SHA='866ace4ff511aa3ad548efba204b61c48048f020ba327616fafc2939c1e00362'
MAP_SHA='08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb'
WHEELS_SHA='00a7180025a9a8e3713ffe0e57a43e46cbc6bf86adbc02942b700b847be593b2'
def verify(p,h):
 if sha(p)!=h:raise ValueError('LOCK_MISMATCH:'+p.name)
def main():
 cloud_only();p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--mapping',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
 import numpy as np
 e=a.repo/'engine/HGB_ORIGINAL/01_FROZEN_SOURCE/PROGRAM/science_engine.py';c=a.repo/'engine/source/design/x5_hgb26_science_lock.json';w=a.repo/'engine/HGB_ORIGINAL/01_FROZEN_SOURCE/CONTROL/RUNTIME_WHEELS.json'
 for f,h in ((e,ENGINE_SHA),(c,CONFIG_SHA),(w,WHEELS_SHA),(a.raw,RAW_SHA),(a.mapping,MAP_SHA)):verify(f,h)
 cfg=json.loads(c.read_text(encoding='utf-8'));versions={r['name']:r['version'] for r in json.loads(w.read_text(encoding='utf-8'))['packages']};versions['narwhals']='2.26.0'
 if platform.python_version()!='3.13.6':raise ValueError('PYTHON_VERSION_MISMATCH')
 for k,v in versions.items():
  if md.version(k)!=v:raise ValueError('RUNTIME_VERSION_MISMATCH:'+k)
 mapping=json.loads(a.mapping.read_text(encoding='utf-8'))
 if len(mapping['mapping'])!=200 or int(mapping['J'])!=6:raise ValueError('MAPPING_SCHEMA')
 if a.preflight_only:print('PASS_HGB26_CLOUD_PREFLIGHT');return 0
 a.out.mkdir(parents=True,exist_ok=False);private=a.out/'PRIVATE_DO_NOT_UPLOAD';private.mkdir()
 s=importlib.util.spec_from_file_location('original_frozen_science',e);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
 def log(x):print(x,flush=True)
 cachepath=private/'mapped.npz';meta=m.build_x5_cache(a.raw,mapping,date(2018,11,26).toordinal(),cachepath,progress=log)
 if meta['mapped_events']!=2813104 or meta['tasks']!=200:raise ValueError('RAW_POPULATION_MISMATCH')
 cache=m.load_cache(cachepath);maps,rows,mc,mr,train=m.tune_and_train(cache,cfg,'C',progress=log)
 if train['train_rows']!=953943 or len(maps)!=200:raise ValueError('TUNE_TRAIN_POPULATION_MISMATCH')
 metrics,blocks,ext,arr,_=m.score_dataset(cache,cfg,'C',maps,mc,mr,progress=log)
 cur=arr['nll_hgb_cur'];cum=arr['nll_hgb_cum'];diff=cur-cum
 if len(diff)!=1189643 or len(np.unique(arr['hh']))!=299525 or not np.isfinite(diff).all():raise ValueError('EVAL_POPULATION_OR_LOSS_MISMATCH')
 draws=m.cluster_bootstrap_mean(diff,arr['hh'],cfg['bootstrap_reps'],cfg['bootstrap_seed']);ci=np.quantile(draws,[.025,.975]).tolist()
 np.savez_compressed(private/'EVENT_LOSSES.npz',**arr)
 result={'status':'COMPUTED_FRESH_ORIGINAL_HGB26_COMPARE_TO_PAPER','engine_sha256':ENGINE_SHA,'path_free_config_sha256':CONFIG_SHA,'original_config_sha256_reference':cfg['origin_config_sha256'],'raw_sha256':RAW_SHA,'mapping_sha256':MAP_SHA,'runtime':versions,'new_fits':2,'old_fits_reused':0,'events':int(len(diff)),'households':int(len(np.unique(arr['hh']))),'tasks':200,'train_rows':train['train_rows'],'hgb_current_nll':float(cur.mean()),'hgb_cumulative_nll':float(cum.mean()),'current_minus_cumulative':float(diff.mean()),'ci95':ci,'metrics':metrics,'blocks':blocks,'old_lambda_map_used':False,'private_rows_emitted_in_receipt':False}
 (a.out/'HGB26_FRESH_RECEIPT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','blocks')}),flush=True);return 0
if __name__=='__main__':raise SystemExit(main())
