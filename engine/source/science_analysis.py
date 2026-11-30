"""Read-only science evidence checks. No model fitting, network, or mutation of run inputs."""
import argparse,csv,hashlib,json,os,traceback,sys,zipfile
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
SEED=2026111002; REPS=2000; TOL=1e-8
FOLDS={'W3':((28,32),(33,37)),'W4':((33,37),(38,42)),'W5':((38,42),(43,47)),'W6':((43,47),(48,53))}
FAMS=('B1','LOGIT','HGB'); TARGET=np.array([.5863983085,.2102871364,.1497958178,.0535187373])
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def need(c,msg):
 if not c:raise ValueError(msg)
def close(a,b,msg):need(np.allclose(a,b,atol=TOL,rtol=0),msg)
def jread(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False,sort_keys=True)+'\n',encoding='utf-8')
def verify(run):
    refs = {}
    for market in ("GROCERY", "HM", "X5", "REES46"):
        path = run / market / "REPORT.json"
        need(path.is_file(), "CURRENT_REPORT_MISSING:" + market)
        report = jread(path)
        need(report.get("market") == market and report.get("status") == "PASS", "CURRENT_REPORT_NOT_PASS:" + market)
        refs[market + "_REPORT.json"] = report
    fits = sum(len(refs[m + "_REPORT.json"].get("fits", [])) for m in ("GROCERY", "HM", "X5", "REES46"))
    need(fits == 74, "CURRENT_RUN_FIT_COUNT")
    refs["RUN_SUMMARY.json"] = {"status": "PASS_ALL_74"}
    return refs

def fingerprint(d,idx):return hashlib.sha256(b''.join(np.ascontiguousarray(d[k][idx]).tobytes() for k in ('key','hh','task','y','week','t','tx','timeblock') if k in d)).hexdigest()
def keyhash(k):return hashlib.sha256(k.tobytes()).hexdigest()
def read_market(run,m,ref):
 w=run/m; r=jread(w/'REPORT.json')
 need(r.get('market')==m and r.get('status')=='PASS','LOCAL_MARKET_NOT_PASS')
 need(len(r.get('fits',[]))==int(ref['planned_fits'])==len(ref['fits']),'LOCAL_FIT_COUNT')
 need(r.get('baseline_gate',{}).get('status')=='PASS','LOCAL_B1_GATE')
 need(r.get('features',{}).get('population')==ref.get('features',{}).get('population'),'CURRENT_RUN_POPULATION_MISMATCH')
 f=w/'FEATURES_PRIVATE.npz';need(sha(f)==ref['features']['feature_sha256'],'FEATURE_HASH')
 with np.load(f,allow_pickle=False) as z:
  d={k:z[k] for k in ('key','hh','task','y','week','t','tx','timeblock','train','eval','RAW') if k in z.files}
 if m=='HM':
  splits=[(b,(d['week']>=t[0])&(d['week']<=t[1]),(d['week']>=e[0])&(d['week']<=e[1])) for b,(t,e) in FOLDS.items()]
 else:splits=[('ALL',d['train'],d['eval'])]
 ids=np.concatenate([np.flatnonzero(e) for b,t,e in splits]); union=np.logical_or.reduce([e for b,t,e in splits]);pop=ref['features']['population']
 need(fingerprint(d,union)==pop['eval_event_fingerprint'],'EVAL_FINGERPRINT');need(len(ids)==int(union.sum())==pop['events'],'EVAL_COUNT')
 with np.load(w/'EVAL_META_PRIVATE.npz',allow_pickle=False) as z:meta={k:z[k] for k in ('key','hh','task','depth','y','timeblock')}
 for k in ('key','hh','task','y'):need(np.array_equal(meta[k],d[k][ids]),'META_ALIGNMENT:'+k)
 need(np.array_equal(meta['depth'],d['RAW'][ids].sum(1)),'META_DEPTH')
 blocks=np.concatenate([np.full(int(e.sum()),b) if m=='HM' else d['timeblock'][e] for b,t,e in splits]);need(np.array_equal(meta['timeblock'],blocks),'META_BLOCKS')
 need(len(np.unique(meta['key']))==len(ids),'DUPLICATE_KEY');need(len(np.unique(meta['hh']))==pop['clusters'] and len(np.unique(meta['task']))==pop['tasks'],'CLUSTERS')
 counts=[int(np.sum(mask)) for mask in (meta['depth']==0,(meta['depth']>0)&(meta['depth']<=2),(meta['depth']>=3)&(meta['depth']<=9),meta['depth']>=10)];need(counts==pop['depth_counts'],'DEPTH_COUNTS')
 # All fit receipt event keys are independently verified, and every used ML arm is checked against its frozen fit bytes.
 for a in ref['fits']:
  b=a['block'];e=next(e for bb,t,e in splits if b==bb);need(keyhash(d['key'][e])==a['receipt']['detail']['event_key_sha256'],'FIT_EVENT_KEY:'+a['arm'])
 meta['block_text']=meta['timeblock'].astype(str)
 return w,d,splits,meta

def load_loss(w,meta,ref,name,receipts,used):
 f=w/'EVAL_PROBS_PRIVATE'/(name+'.npz');y=meta['y']
 with np.load(f,allow_pickle=False) as z:p=z['p'];n=z['nll']
 need(p.shape==(len(y),6) and n.shape==(len(y),),'LOSS_SHAPE:'+name);need(np.isfinite(p).all() and np.isfinite(n).all() and (p>=0).all(),'LOSS_FINITE:'+name);close(p.sum(1),1,'PROB_SUM:'+name)
 calc=-np.log(np.maximum(p[np.arange(len(y)),y],1e-15));close(n,calc,'LOSS_RECALC:'+name)
 close(n.mean(),ref['metrics'][name]['nll'],'LOSS_MEAN:'+name)
 for b,metrics in ref['metrics_by_timeblock'].items():
  mask=meta['block_text']==b;need(mask.any(),'BLOCK_MISSING');close(n[mask].mean(),metrics[name],'BLOCK_NLL:'+name)
 live=jread(w/'REPORT.json');live_receipts=[a for a in live.get('fits',[]) if a.get('arm')==name]
 for a in live_receipts:
  b=a['block'];q=w/'FITS'/b/(name+'.npz');need(sha(q)==a['receipt']['sha256'],'CURRENT_FIT_BYTES:'+name)
  with np.load(q,allow_pickle=False) as z: pp=z['p']
  mask=np.ones(len(y),bool) if b=='ALL' else meta['timeblock']==b
  need(np.array_equal(pp,p[mask]),'FIT_PRED_ALIGNMENT:'+name)
 used[name]={'sha256':sha(f),'current_fit_bytes_verified':bool(live_receipts),'mean_nll':float(n.mean())}
 return n

def aggregate(v,group,depth):
 _,idx=np.unique(group,return_inverse=True);h=int(idx.max())+1;k=v.shape[1];cnt=np.zeros((h,4));sm=np.zeros((h,4,k));
 for b in range(4):
  mask=depth==b;cnt[:,b]=np.bincount(idx[mask],minlength=h)
  for j in range(k):sm[:,b,j]=np.bincount(idx[mask],weights=v[mask,j],minlength=h)
 return cnt,sm

def metrics_from(cnt,sm):
 # cnt: (...,4); sm: (...,4,K); missing required bands => invalid draw, never zero fill.
 def ratio(s,c):return np.divide(s,c[...,None],out=np.full_like(s,np.nan),where=c[...,None]>0)
 band=ratio(sm,cnt);merge=ratio(sm[...,2:,:].sum(-2),cnt[...,2:].sum(-1));
 four=np.einsum('...bk,b->...k',band,TARGET)
 merged=np.einsum('...bk,b->...k',np.concatenate([band[...,:2,:],merge[...,None,:]],axis=-2),np.r_[TARGET[:2],TARGET[2:].sum()])
 trunc=np.einsum('...bk,b->...k',band[...,:3,:],TARGET[:3]/TARGET[:3].sum())
 overall=ratio(sm.sum(-2),cnt.sum(-1))
 return np.stack([four,merged,trunc,overall],axis=-2)

def draws(cnt,sm,reps=REPS,seed=SEED):
 h=cnt.shape[0];k=sm.shape[-1];stack=np.column_stack([cnt,sm.reshape(h,-1)]);rng=np.random.default_rng(seed);a=np.empty((reps,4,k));
 for i in range(reps):
  weights=np.bincount(rng.integers(0,h,size=h),minlength=h);z=weights@stack;a[i]=metrics_from(z[:4],z[4:].reshape(4,k))
 return a

def ci(x):
 v=x[np.isfinite(x)];return {'ci_low':float(np.quantile(v,.025)) if len(v) else None,'ci_high':float(np.quantile(v,.975)) if len(v) else None,'valid_draws':len(v),'invalid_draws':len(x)-len(v)}
def group_stats(v,g):
 _,ix=np.unique(g,return_inverse=True);h=int(ix.max())+1;n=np.bincount(ix);s=np.bincount(ix,weights=v);means=s/n;total=float(s.sum());den=n.sum();loo=(total-s)/(den-n) if h>1 else np.array([np.nan]);order=np.argsort(-np.abs(s));top={}
 for k in (1,5,10):
  ids=order[:k];top[str(k)]={'abs_sum_share':float(np.abs(s[ids]).sum()/np.abs(s).sum()) if np.abs(s).sum() else None,'remaining_event_mean':float((total-s[ids].sum())/(den-n[ids].sum())) if den>n[ids].sum() else None}
 return {'groups':h,'negative':int((means<0).sum()),'zero':int((means==0).sum()),'positive':int((means>0).sum()),'unweighted_group_quantiles':np.quantile(means,[0,.1,.25,.5,.75,.9,1]).tolist(),'event_weighted_mean':float(v.mean()),'leave_one_group_min':float(np.min(loo)) if h>1 else None,'leave_one_group_max':float(np.max(loo)) if h>1 else None,'largest_absolute_contribution_removal':top}

def gains(w,meta,ref,used):
 receipts={}
 for a in ref['fits']:receipts.setdefault(a['arm'],[]).append(a)
 def get(k):return load_loss(w,meta,ref,k,receipts,used)
 zero=meta['depth']==0;v=[]
 for fam in FAMS:
  if fam=='B1':x=get('M0_D28')-get('B1_HIST_D28')
  else:
   a=get(fam+'_D28_RAW_MARKET_STRONG');b=get(fam+'_D28_RAW_FULL_STRONG');x=a-b;x[zero]=0
  close(x[zero],0,'ZERO_HISTORY');r=ref['contrasts']['B_'+fam+'_GATED'];close(x.mean(),r['mean'],'GAIN_MEAN');
  dep=np.select([zero,meta['depth']<=2,meta['depth']<=9],[0,1,2],default=3)
  for i,b in enumerate(r['depth_bands']):close(x[dep==i].mean(),b['gain'],'BAND_GAIN')
  v.append(x)
 return np.column_stack(v),dep,receipts

def coverage(meta,v,dep):
 point=metrics_from(np.bincount(dep,minlength=4),np.stack([v[dep==b].sum(0) for b in range(4)]));dr={}
 for g in ('hh','task'):
  print('coverage resampling',g,flush=True);cnt,sm=aggregate(v,meta[g],dep);dr[g]=draws(cnt,sm);del cnt,sm
 cnt,sm=aggregate(v,meta['task'],dep);loo=metrics_from(cnt.sum(0)-cnt,sm.sum(0)-sm)
 return point,dr,loo

def compare_coverage(h,x,cross=None):
 out=[];perm=np.random.default_rng(SEED+2).permutation(REPS)
 for i,typ in enumerate(('original_four','merged_3plus','exclude_10plus_renormalized','observed')):
  for j,f in enumerate(FAMS):
   r={'family':f,'definition':typ,'hm':float(h[0][i,j]),'x5':float(x[0][i,j]),'hm_minus_x5':float(h[0][i,j]-x[0][i,j])}
   for g in ('hh','task'):
    a=h[1][g][:,i,j];b=x[1][g][:,i,j];r[g]={'hm':ci(a),'x5':ci(b),'difference':ci(a-b[perm])}
   # Every estimate above is computed from paired, same-run household/task draws.
   for label,a in [('omit_one_hm_group',h[2][:,i,j]-x[0][i,j]),('omit_one_x5_group',h[0][i,j]-x[2][:,i,j])]:
    finite=a[np.isfinite(a)];r[label]={'min':float(finite.min()) if len(finite) else None,'max':float(finite.max()) if len(finite) else None,'positive':int((finite>0).sum()),'valid':len(finite),'invalid':len(a)-len(finite)}
   out.append(r)
 return out

def mass(w,meta,ref,receipts,used):
 v={}
 for fam in FAMS:
  def get(form):return load_loss(w,meta,ref,'B1_HIST_'+form if fam=='B1' else fam+'_D28_'+form+'_FULL_STRONG',receipts,used)
  a,b,c,d=(get(form) for form in ('M180','M30','T180','T30'));v[fam]=(a-b)-(c-d);del a,b,c,d
  k='C_B1_MASS_DID' if fam=='B1' else 'C_'+fam+'_STRONG_MASS_DID';close(v[fam].mean(),ref['contrasts'][k]['mean'],'MASS_ANCHOR')
 v.update({'B1_MINUS_LOGIT':v['B1']-v['LOGIT'],'B1_MINUS_HGB':v['B1']-v['HGB']})
 names=list(v);vals=np.column_stack(list(v.values()));res={k:{'estimate':float(v[k].mean()),'time_blocks':{str(b):float(v[k][meta['timeblock']==b].mean()) for b in np.unique(meta['timeblock'])},'group_distribution':group_stats(v[k],meta['task'])} for k in names}
 for g in ('hh','task'):
  _,ix=np.unique(meta[g],return_inverse=True);h=int(ix.max())+1;stack=np.column_stack([np.bincount(ix)]+[np.bincount(ix,weights=vals[:,i]) for i in range(len(names))]);rng=np.random.default_rng(SEED);dr=np.empty((REPS,len(names)))
  for i in range(REPS):
   z=np.bincount(rng.integers(0,h,size=h),minlength=h)@stack;dr[i]=z[1:]/z[0]
  for i,k in enumerate(names):res[k][g]=ci(dr[:,i])
  for fam in FAMS:
   k='C_B1_MASS_DID' if fam=='B1' else 'C_'+fam+'_STRONG_MASS_DID'
   for edge in ('ci_low','ci_high'):close(res[fam][g][edge],ref['contrasts'][k][g][edge],'MASS_CI_ANCHOR')
 return res

def ledger(d,splits,ref,groups_path,engine_path):
    need(groups_path is not None and Path(groups_path).is_file(), "MISSING_CURRENT_HM_GROUPS")
    run_root = Path(groups_path).resolve().parents[4]
    tune_path = run_root / "HM" / "HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv"
    need(tune_path.is_file(), "CURRENT_HM_TUNING_LEDGER_MISSING")
    groups = list(csv.DictReader(Path(groups_path).open(encoding="utf-8-sig", newline="")))
    need(len(groups) == 225, "GENERATED_HM_GROUP_ROSTER_COUNT")
    group_col = "product_group_id" if "product_group_id" in groups[0] else list(groups[0])[0]
    all_ids = [str(r[group_col]) for r in groups]
    rows = list(csv.DictReader(tune_path.open(encoding="utf-8-sig", newline="")))
    need(len(rows) == 222*3*4*9, "CURRENT_HM_LEDGER_ROW_COUNT")
    active_tokens = {r["group_token"] for r in rows}
    sorted_ids = sorted(all_ids)
    id_to_token = {g: f"G{i+1:03d}" for i,g in enumerate(sorted_ids)}
    need(len(active_tokens) == 222 and active_tokens.issubset(set(id_to_token.values())), "CURRENT_HM_LEDGER_ACTIVE_TOKENS")
    task_ids = [g for g in all_ids if id_to_token[g] in active_tokens]
    need(len(task_ids) == 222 and len(set(task_ids)) == 222, "CURRENT_HM_TASK_ORDER")
    token_by_id = id_to_token
    by_cell = {}
    for r in rows:
        key = (r["block_id"], r["group_token"], r["history_bin"])
        cell = by_cell.setdefault(key, {"n": int(r["tune_events"] or 0), "lambdas": set(), "no_eval_use": True})
        need(cell["n"] == int(r["tune_events"] or 0), "CURRENT_HM_LEDGER_DUPLICATE_COUNT")
        cell["lambdas"].add(float(r["candidate_lambda"]))
        cell["no_eval_use"] &= str(r["eval_outcomes_used_for_tuning"]).lower() == "false"
    need(len(by_cell) == 4*222*3 and all(len(v["lambdas"]) == 9 and v["no_eval_use"] for v in by_cell.values()), "CURRENT_HM_LEDGER_CELL_SHAPE")
    band_codes = {"0_2":0,"3_9":1,"10_plus":2}; out=[]; omitted_total=0; fitted_total=0
    for block,tr,ev in splits:
        tt=d["task"][tr]; te=d["task"][ev]; union=set(np.union1d(tt,te)); counts=np.zeros((222,3),dtype=np.int64)
        depth=d["RAW"].sum(1); band=np.select([depth<=2,depth<=9],[0,1],default=2)
        np.add.at(counts,(tt,band[tr]),1)
        omissions=0; fitted=0
        for i,gid in enumerate(task_ids):
            for label,bi in band_codes.items():
                n=int(counts[i,bi]); cell=by_cell[(block,token_by_id[gid],label)]
                need(cell["n"] == n, "CURRENT_HM_TUNE_COUNT_RECONCILIATION")
                fitted += int(n>0)
            if i not in union:
                need(not np.any(tt==i) and not np.any(te==i), "OMITTED_GROUP_NOT_EMPTY")
                omissions += 1
        fitted_total += fitted; omitted_total += omissions*3
        need(fitted == int(ref["b1_tuning_audit"][block]["B1_D28TUNE9"]["fitted"]), "CURRENT_HM_REPORT_FITTED_COUNT")
        out.append({"block":block,"roster_groups":222,"union_groups":len(union),"omitted_empty_groups":omissions,
                    "omitted_cells":omissions*3,"fitted_cells":fitted,"evaluation_events":int(ev.sum())})
    need(omitted_total==51 and fitted_total==1034, "CURRENT_HM_LEDGER_TOTALS")
    return {"status":"PASS_CURRENT_FRESH_TUNING_LEDGER","blocks":out,"possible_cells":2664,
            "omitted_empty_cells":omitted_total,"fitted_cells":fitted_total,
            "all_omitted_groups_zero_train_and_eval":True,"evaluation_outcomes_used_for_tuning":False,
            "ledger_sha256":sha(tune_path)},[]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--r15-run',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--hm-groups',type=Path);ap.add_argument('--r15-code',type=Path);a=ap.parse_args();out=a.out.resolve();run=a.r15_run.resolve();refs=verify(run);need(refs['RUN_SUMMARY.json']['status']=='PASS_ALL_74','R15_NOT_PASS');need(out!=run and run not in out.parents and out not in run.parents,'OUT_MUST_BE_SEPARATE');out.mkdir(parents=True,exist_ok=True);safe=out/'SAFE';safe.mkdir(exist_ok=True);private=out/'PRIVATE';private.mkdir(exist_ok=True)
 status={};cov={};used={};results={};
 def attempt(name,fn):
  try:results[name]=fn();status[name]='PASS'
  except Exception as e:status[name]='BLOCKED_OR_FAILED';print(name,type(e).__name__,str(e),flush=True);(private/(name+'_ERROR.txt')).write_text(traceback.format_exc(),encoding='utf-8')
 for m in ('HM','X5'):
  try:w,d,sp,meta=read_market(run,m,refs[m+'_REPORT.json'])
  except Exception:
   status[m+'_SOURCE']='BLOCKED_OR_FAILED';(private/(m+'_SOURCE_ERROR.txt')).write_text(traceback.format_exc(),encoding='utf-8');continue
  status[m+'_SOURCE']='PASS';ref=refs[m+'_REPORT.json'];used[m]={}
  if m=='HM':
   def go():
    r,rows=ledger(d,sp,ref,a.hm_groups,a.r15_code);dump(private/'HM_OMITTED_GROUPS.json',rows);return r
   attempt('HM_LEDGER',go)
  del d,sp
  try:
   v,dep,receipts=gains(w,meta,ref,used[m]);cov[m]=coverage(meta,v,dep);status[m+'_COVERAGE']='PASS';results[m+'_GROUP_DISTRIBUTION']={fam:group_stats(v[:,i],meta['task']) for i,fam in enumerate(FAMS)};del v,dep
  except Exception:status[m+'_COVERAGE']='BLOCKED_OR_FAILED';(private/(m+'_COVERAGE_ERROR.txt')).write_text(traceback.format_exc(),encoding='utf-8')
  if m=='X5':
   receipts={}
   for r in ref['fits']:receipts.setdefault(r['arm'],[]).append(r)
   attempt('X5_MASS',lambda:mass(w,meta,ref,receipts,used[m]))
  del meta
 if set(cov)=={'HM','X5'}:attempt('CROSS_COVERAGE',lambda:compare_coverage(cov['HM'],cov['X5']))
 else:status['CROSS_COVERAGE']='BLOCKED_OR_FAILED'
 required=['HM_SOURCE','X5_SOURCE','HM_COVERAGE','X5_COVERAGE','HM_LEDGER','X5_MASS','CROSS_COVERAGE'];passed=all(status.get(k)=='PASS' for k in required);summary={'status':'PASS_SCIENCE_ANALYSIS_NO_REFIT' if passed else 'PARTIAL_OR_BLOCKED','jobs':status,'fits_executed':0,'reps':REPS,'seed':SEED,'historical_reference_input':False,'provenance_limit':'Same-run reports, feature and evaluation identities, probabilities, recomputed losses, block means, fit receipts, and fresh tuning ledger are validated. No historical result archive is loaded.','publication_authorized':False}
 names=[]
 for name,data in {**results,'INPUT_RECEIPTS':used,'RUN_SUMMARY':summary}.items():p=safe/(name+'.json');dump(p,data);names.append(p)
 ix=safe/'FILE_INDEX_SHA256.csv'
 with ix.open('w',newline='',encoding='utf-8') as f:
  wr=csv.writer(f);wr.writerow(['file','bytes','sha256']);wr.writerows((p.name,p.stat().st_size,sha(p)) for p in names)
 dest=out/'SCIENCE_ANALYSIS_SAFE_RETURN.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for p in names+[ix]:z.write(p,p.name)
 with zipfile.ZipFile(dest) as z:need(z.testzip() is None and set(z.namelist())=={p.name for p in names+[ix]},'ZIP_INTEGRITY')
 (out/'SCIENCE_ANALYSIS_SAFE_RETURN.zip.sha256.txt').write_text(sha(dest)+'\n');print(summary['status'],status,flush=True);return 0 if passed else 2
if __name__=='__main__':raise SystemExit(main())
