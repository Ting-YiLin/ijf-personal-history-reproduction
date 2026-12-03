from infra import *
import numpy as np
import time,traceback,platform,importlib.metadata as md,argparse
from features import x5_features,rees_features,simple_features,split,validate
from models import *
from stats import summarize

def runtime():
 out={'python':platform.python_version()}
 for p in ('numpy','pandas','scipy','scikit-learn','threadpoolctl','rdata','narwhals'):
  try:out[p]=md.version(p)
  except md.PackageNotFoundError:out[p]='NOT_INSTALLED'
 return out

def input_signature(m,bindings):
 # Include input identities but never paths in safe receipt; exact source paths
 # are verified separately each run. Optional verified caches have own gates.
 locks=dict(SOURCE_LOCKS[m]);locks['package']=sha(ROOT/'SHA256_MANIFEST.csv')
 if m=='GROCERY':
  design=bindings.get('grocery_retained_design')
  if not isinstance(design,dict) or not design.get('path') or design.get('sha256')!=GROCERY_RETAINED_DESIGN_SHA256:raise RuntimeError('GROCERY_RETAINED_DESIGN_BINDING_REQUIRED')
  locks['retained_design']=sha(check(path(design['path']),GROCERY_RETAINED_DESIGN_SHA256))
 if m=='X5':locks.update(mapping=LOCKS['X5_PREOUTCOME_MAPPING'],fresh_lambda_map=sha(path(bindings['x5_fresh_lambda_map']['path'])))
 if m=='REES46':locks['config']=sha(check_rees_design(path(bindings['rees_frozen_config'])))
 return locks

def get_features(m,src,b,work):
 fn=work/'FEATURES_PRIVATE.npz';receipt=work/'FEATURES_RECEIPT.json';sig=input_signature(m,b)
 # Validate bound design sources even when reusing a previously verified cache.
 if m=='X5':
  check(path(b['x5_preoutcome_mapping']['path']),LOCKS['X5_PREOUTCOME_MAPPING']);check(path(b['x5_fresh_lambda_map']['path']),b['x5_fresh_lambda_map']['sha256'])
 if m=='REES46':check_rees_design(path(b['rees_frozen_config']))
 if fn.exists() and receipt.exists():
  r=read(receipt)
  if r.get('input_signature')==sig and r.get('runtime')==runtime() and sha(fn)==r.get('feature_sha256'):
   d=loadnp(fn);validate(d,m);return d,r
 if m=='X5':d,lineage=x5_features(src,b,work)
 elif m=='REES46':d,lineage=rees_features(src,b,work)
 else:d,lineage=simple_features(m,src,b,work)
 gate=validate(d,m);npz(fn,**d);r={'input_signature':sig,'runtime':runtime(),'feature_sha256':sha(fn),'population':gate,'lineage':lineage,'status':'PASS_FEATURES'};dump(receipt,r);return d,r

def save_pred(path,p,signature,detail):
 npz(path,p=p);r={'signature':signature,'sha256':sha(path),'detail':detail};dump(path.with_suffix('.json'),r);return p,r

def fit_one(d,tr,ev,arm,family,work,signature,threads):
 w,form,full,reg=arm;aid=arm_id(family,*arm);target=work/(aid+'.npz');rec=target.with_suffix('.json');sg={**signature,'arm':aid,'runtime':runtime()}
 if target.exists() and rec.exists():
  r=read(rec)
  if r.get('signature')==sg and sha(target)==r.get('sha256'):
   p=loadnp(target)['p'];return p,r,True
 tridx=np.flatnonzero(tr);evidx=np.flatnonzero(ev);x=feature(d,tridx,w,form,full,family);z=feature(d,evidx,w,form,full,family)
 scale=None
 if family=='LOGIT':
  # One RAW training scale per window and feature family, reused for C.
  rawx=x if form=='RAW' else feature(d,tridx,w,'RAW',full,family)
  scale=np.std(rawx,axis=(0,1));scale[scale<=1e-12]=1.;del rawx;x=x/scale;z=z/scale
 p,detail=fit_predict(family,x,d['y'][tridx],z,penalty(family,reg),threads)
 if scale is not None:detail['raw_train_scale']=scale.tolist()
 detail['penalty']=penalty(family,reg);detail['threads']=threads;detail['event_key_sha256']=hashlib.sha256(d['key'][evidx].tobytes()).hexdigest()
 p,r=save_pred(target,p,sg,detail);return p,r,False

def reference_lambda_map(d,m,block,ids,ref,setting=None):
 refpath=check(path(ref['path']),ref['sha256']);depth=d['RAW'][ids].sum(1);band=maturity(depth);task=d['task'][ids];rows={}
 if m=='X5':
  with refpath.open(encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f):
    if r.get('setting')==setting:
     ti=int(r['task_index']);rows[ti]=[float(r['0_2']),float(r['3_9']),float(r['10_plus'])]
  if len(rows)!=200:raise RuntimeError('BASELINE_LAMBDA_REFERENCE_TASK_COUNT')
  return np.asarray([rows[int(t)][int(b)] for t,b in zip(task,band)],dtype=np.float64)
 raise RuntimeError('BASELINE_LAMBDA_REFERENCE_MARKET')

def hm_fresh_legacy_lambdas(bindings, work):
 ref=bindings.get('hm_fresh_legacy_tune_ledger')
 if not ref:raise RuntimeError('HM_FRESH_TUNE_LEDGER_REQUIRED')
 with (work/'HMPACK/LOCAL/groups.csv').open(encoding='utf-8-sig',newline='') as f:
  group_ids=[row['product_group_id'] for row in csv.DictReader(f)]
 tokens={gid:f'G{i+1:03d}' for i,gid in enumerate(sorted(group_ids))}
 with check(path(ref['path']),ref['sha256']).open(encoding='utf-8-sig',newline='') as f:
  rows=list(csv.DictReader(f))
 ledger={}
 for row in rows:
  key=(row['block_id'],row['group_token'],row['history_bin'])
  value=float(row['fresh_selected_lambda'])
  if key in ledger and ledger[key]!=value:raise RuntimeError('HM_FRESH_TUNE_LEDGER_INCONSISTENT')
  ledger[key]=value
 roster={key[1] for key in ledger}
 ordered=[tokens[gid] for gid in group_ids if tokens[gid] in roster]
 bands=('0_2','3_9','10_plus')
 if len(rows)!=23976 or len(ledger)!=2664 or len(ordered)!=222:raise RuntimeError('HM_FRESH_TUNE_LEDGER_ROSTER')
 return {block:np.array([[ledger[block,token,band] for band in bands] for token in ordered]) for block in FOLDS}

def add_b1(d,m,tr,ev,block,bindings):
 ids=np.flatnonzero(ev);raw=personal(d,'RAW',ids);p={};audit={};lams={}
 def add(name,window,form,grid,tunew=None):
  if m=='HM' and name=='B1_HIST_D28':
   bandwidth=maturity(d['RAW'][ids].sum(1))
   lam=bindings['hm_fresh_legacy_lambdas'][block][d['task'][ids],bandwidth]
   p[name]=b1(personal(d,form,ids),d[window][ids],lam)
   audit[name]={'source':'FRESH_RAW_TUNING','reference':'FRESH_HM_LEGACY_GRID9_LEDGER'}
   lams[name]=lam
   return
  if m=='HM' and name=='B1_CUMTUNE12':
   refname='FRESH_RAW_CUM_TUNE_GRID12'
   lam,tune_rows=choose_grid(d,tr,ev,'CUM','RAW',GRID12,'',m)
   unique=np.unique(lam);gaps=[float(r['best_to_second_gap']) for r in tune_rows if r.get('best_to_second_gap') is not None]
   fitted=[r for r in tune_rows if not r['fallback']]
   p[name]=b1(personal(d,form,ids),d[window][ids],lam)
   audit[name]={'source':'FRESH_RAW_TUNING','reference':refname,'cells':len(tune_rows),
    'selection_counts':{str(v):int(np.count_nonzero(lam==v)) for v in unique},
    'selection_cell_counts':{str(v):sum(float(r['lambda'])==float(v) for r in tune_rows) for v in sorted({float(r['lambda']) for r in tune_rows})},
    'fitted_cells':len(fitted),'fallback_cells':len(tune_rows)-len(fitted),
    'exact_best_tie_cells':sum(int(r.get('exact_best_tie_count',0))>1 for r in fitted),
    'best_to_second_gap_min':min(gaps) if gaps else None,
    'best_to_second_gap_median':float(np.median(gaps)) if gaps else None,
    'best_to_second_gap_max':max(gaps) if gaps else None,
    'best_to_second_gap_within_1e-12_cells':sum(x<=1e-12 for x in gaps),
    'best_to_second_gap_within_1e-8_cells':sum(x<=1e-8 for x in gaps),
    'tie_break_rule':'min(mean event NLL, lambda); exact ties choose the lower lambda',
    'selection_population':'task union of TUNE and EVAL events x three maturity bands; absent TUNE bands use within-task median fallback',
    'tuning_metrics':'RECOMPUTED_FROM_THIS_RUN_RAW'}
   lams[name]=lam;return
  if m=='X5' and name in ('B1_MATCH_D28','B1_R9_T30','B1_R9_T180','B1_R12_RAW','B1_R12_T30','B1_R12_T180'):
   setting={'RAW':'R_RAW','T30':'R_T30','T180':'R_T180'}[form];gridname='grid12' if name.startswith('B1_R12_') else 'grid9';grid=GRID12 if gridname=='grid12' else GRID9
   tune=(d['week']>=9)&(d['week']<=10)
   evmask=np.zeros(len(d['y']),dtype=bool);evmask[ids]=True
   lam,tune_audit=choose_grid(d,tune,evmask,'D28',form,grid,'',m)
   lamcells,first=np.unique(np.column_stack((d['task'][ids],maturity(d['RAW'][ids].sum(1)))),axis=0,return_index=True);mapped=lam[first];lamcounts={str(v):int(np.count_nonzero(mapped==v)) for v in np.unique(mapped)}
   p[name]=b1(personal(d,form,ids),d[window][ids],lam);audit[name]={'source':'FRESH_RAW_TUNING','setting':setting,'grid':gridname,'cells':len(lamcells),'selection_counts':lamcounts,'fitted_cells':sum(not r['fallback'] for r in tune_audit),'fallback_cells':sum(r['fallback'] for r in tune_audit),'tuning_metrics':'RECOMPUTED_FROM_THIS_RUN_RAW'};lams[name]=lam;return
  lam,a=choose_grid(d,tr,ev,tunew or window,form,grid,'',m);p[name]=b1(personal(d,form,ids),d[window][ids],lam);audit[name]=a;lams[name]=lam
 p['M0_D28']=d['D28'][ids]
 if m in ('X5','REES46'):
  for w in ('CUM','D28','OLD'):
   p['M0_'+w]=d[w][ids];add('B1_MATCH_'+w,w,'RAW',GRID9)
 if m=='X5':
  fixed=d['fixed_lam'][ids]
  for w in ('CUM','D28','OLD'):p['B1_HIST_'+w]=b1(raw,d[w][ids],fixed)
  for form in ('T30','T180','M30','M180'):p['B1_HIST_'+form]=b1(personal(d,form,ids),d['D28'][ids],fixed)
  # R_RAW 9 already calculated as matched D28. Preserve both labels in output.
  p['B1_R9_RAW']=p['B1_MATCH_D28'];audit['B1_R9_RAW']=audit['B1_MATCH_D28']
  for form in ('RAW','T30','T180'):
   if form!='RAW':add('B1_R9_'+form,'D28',form,GRID9)
   add('B1_R12_'+form,'D28',form,GRID12)
 elif m=='REES46':
  lam,a=choose_grid(d,tr,ev,'CUM','RAW',GRID9,'',m)
  for w in ('CUM','D28','OLD'):p['B1_HIST_'+w]=b1(raw,d[w][ids],lam)
  audit['B1_HIST_D28']=a
 elif m=='HM':
  for name,grid,w in [('B1_HIST_D28',GRID9,'CUM'),('B1_CUMTUNE12',GRID12,'CUM'),('B1_D28TUNE9',GRID9,'D28'),('B1_D28TUNE12',GRID12,'D28')]:add(name,'D28','RAW',grid,w)
 else:add('B1_HIST_D28','D28','RAW',GRID9)
 return p,audit

def assemble_meta(d,indices,blocks):
 out={'key':d['key'][indices],'hh':d['hh'][indices],'task':d['task'][indices],'depth':d['RAW'][indices].sum(1),'y':d['y'][indices],'timeblock':np.concatenate(blocks)}
 for k in ('common_support','t','tx'):
  if k in d:out[k]=d[k][indices]
 return out

def contrasts_for(p,meta,m):
 y=meta['y'];depth=meta['depth'];L={k:loss(v,y) for k,v in p.items()};c={}
 def diff(name,left,right):
  if left in L and right in L:c[name]=L[left]-L[right]
 diff('B_B1_GATED','M0_D28','B1_HIST_D28')
 for fam in ('LOGIT','HGB'):
  for w in ('CUM','D28','OLD'):
   ma=arm_id(fam,w,'RAW',False,'STRONG');fu=arm_id(fam,w,'RAW',True,'STRONG')
   if ma in p and fu in p:
    gate=fu.replace('_FULL_','_GATED_');p[gate]=np.where((depth==0)[:,None],p[ma],p[fu]);L[gate]=loss(p[gate],y)
    if not np.array_equal(p[gate][depth==0],p[ma][depth==0]):raise RuntimeError('ZERO_HISTORY_GATE')
    if w=='D28':
     diff('B_'+fam+'_NATIVE',ma,fu);diff('B_'+fam+'_GATED',ma,gate);diff('B_'+fam+'_MARKET_CALIBRATION','M0_D28',ma)
  if m in ('X5','REES46'):
   for w in ('CUM','OLD'):
    for role in ('MARKET','FULL','GATED'):
     cur=f'{fam}_D28_RAW_{role}_STRONG';old=f'{fam}_{w}_RAW_{role}_STRONG';diff(f'A_{fam}_{role}_D28_MINUS_{w}',cur,old)
    for role in ('FULL','GATED'):
     curm=f'{fam}_D28_RAW_MARKET_STRONG';curf=f'{fam}_D28_RAW_{role}_STRONG';oldm=f'{fam}_{w}_RAW_MARKET_STRONG';oldf=f'{fam}_{w}_RAW_{role}_STRONG'
     if all(k in L for k in (curm,curf,oldm,oldf)):c[f'A_{fam}_{role}_GAIN_DID_D28_MINUS_{w}']=(L[curm]-L[curf])-(L[oldm]-L[oldf])
  if m=='X5':
   for reg in ('STRONG','WEAK'):
    ids={f:f'{fam}_D28_{f}_FULL_{reg}' for f in ('RAW','T30','T180','M30','M180')}
    for typ,a,b in [('T180_MINUS_T30','T180','T30'),('M180_MINUS_M30','M180','M30'),('T30_MINUS_RAW','T30','RAW'),('T180_MINUS_RAW','T180','RAW')]:diff(f'C_{fam}_{reg}_{typ}',ids[a],ids[b])
    ta=f'C_{fam}_{reg}_T180_MINUS_T30';ma=f'C_{fam}_{reg}_M180_MINUS_M30'
    if ta in c and ma in c:c[f'C_{fam}_{reg}_MASS_DID']=c[ma]-c[ta]
   for suffix in ('T180_MINUS_T30','M180_MINUS_M30','MASS_DID'):
    a=f'C_{fam}_WEAK_{suffix}';b=f'C_{fam}_STRONG_{suffix}'
    if a in c and b in c:c[f'C_{fam}_REG_DID_{suffix}']=c[a]-c[b]
 if m in ('X5','REES46'):
  for kind in ('HIST','MATCH'):
   for w in ('CUM','OLD'):
    diff(f'A_B1_{kind}_D28_MINUS_{w}',f'B1_{kind}_D28',f'B1_{kind}_{w}')
    a,b,cc,dd='M0_D28',f'B1_{kind}_D28','M0_'+w,f'B1_{kind}_{w}'
    if all(k in L for k in (a,b,cc,dd)):c[f'A_B1_{kind}_GAIN_DID_{w}']=(L[a]-L[b])-(L[cc]-L[dd])
 if m=='X5':
  for k in ('HIST','R9','R12'):diff(f'C_B1_{k}_T180_MINUS_T30',f'B1_{k}_T180',f'B1_{k}_T30')
  diff('C_B1_HIST_M180_MINUS_M30','B1_HIST_M180','B1_HIST_M30')
  # Direct paired 12-point minus 9-point RAW contrast used by Table S9.4.
  # Both arms are already fitted on the same frozen training/evaluation events.
  diff('A_B1_GRID12_MINUS_GRID9_RAW','B1_R12_RAW','B1_R9_RAW')
  if all(k in c for k in ('C_B1_R9_T180_MINUS_T30','C_B1_R12_T180_MINUS_T30')):c['C_B1_GRID_DID']=c['C_B1_R12_T180_MINUS_T30']-c['C_B1_R9_T180_MINUS_T30']
  if all(k in c for k in ('C_B1_HIST_M180_MINUS_M30','C_B1_HIST_T180_MINUS_T30')):c['C_B1_MASS_DID']=c['C_B1_HIST_M180_MINUS_M30']-c['C_B1_HIST_T180_MINUS_T30']
 if m=='HM':
  diff('HM_CUMTUNE_GRID_DID','B1_CUMTUNE12','B1_HIST_D28');diff('HM_D28TUNE_GRID_DID','B1_D28TUNE12','B1_D28TUNE9');diff('HM_D28TUNE9_MINUS_HIST','B1_D28TUNE9','B1_HIST_D28')
  if all(k in c for k in ('HM_CUMTUNE_GRID_DID','HM_D28TUNE_GRID_DID')):c['HM_PRIOR_BY_GRID_DID']=c['HM_D28TUNE_GRID_DID']-c['HM_CUMTUNE_GRID_DID']
 return c,L

def b1_gate(p,meta,m):
 nll=float(loss(p['B1_HIST_D28'],meta['y']).mean());exp=EXPECTED[m]['historical_b1_nll']
 if abs(nll-exp)>1e-8:raise RuntimeError(f'B1_ANCHOR_MISMATCH:{nll:.12f}:{exp:.12f}')
 # Historical extension values are verifier-only. Preserve exact differences and
 # REVIEW status without letting a reference mismatch suppress fresh model fits.
 comparisons=[]
 if m=='X5':
  mapping={'F_RAW':'B1_HIST_D28','F_T30':'B1_HIST_T30','F_T180':'B1_HIST_T180','M_T30':'B1_HIST_M30','M_T180':'B1_HIST_M180','R_RAW':'B1_R9_RAW','R_T30':'B1_R9_T30','R_T180':'B1_R9_T180'}
  # The CSV uses a common prior schema; load by header to avoid guessed positions.
  with (ROOT/'X5_H3_REFERENCE.csv').open(encoding='utf-8-sig') as f:
   for r in csv.DictReader(f):
    vals=list(r.values())
    if vals[0]!='grid9_to_grid12' or vals[1] not in mapping:continue
    k=mapping[vals[1]];exp9=float(vals[3]);actual=float(loss(p[k],meta['y']).mean())
    comparisons.append({'arm':k,'reference':exp9,'fresh':actual,'difference':actual-exp9,'tolerance':1e-8,'status':'PASS' if abs(actual-exp9)<=1e-8 else 'REVIEW_REQUIRED','reference_role':'VERIFIER_ONLY'})
    if vals[1].startswith('R_'):
     k='B1_R12_'+vals[1][2:];exp12=float(vals[4]);actual=float(loss(p[k],meta['y']).mean())
     comparisons.append({'arm':k,'reference':exp12,'fresh':actual,'difference':actual-exp12,'tolerance':1e-8,'status':'PASS' if abs(actual-exp12)<=1e-8 else 'REVIEW_REQUIRED','reference_role':'VERIFIER_ONLY'})
 if m=='HM':
  actual=float(loss(p['B1_CUMTUNE12'],meta['y']).mean());expected=1.2283585283
  comparisons.append({'arm':'B1_CUMTUNE12','reference':expected,'fresh':actual,'difference':actual-expected,'tolerance':1e-8,'status':'PASS' if abs(actual-expected)<=1e-8 else 'REVIEW_REQUIRED','reference_role':'VERIFIER_ONLY'})
 return {'historical_nll':EXPECTED[m]['historical_b1_nll'],'recomputed_nll':nll,'tolerance':1e-8,'status':'PASS','historical_extension_comparisons':comparisons}

def summarize_b1_tune(rows):
 if isinstance(rows,dict):return rows
 return {'cells':len(rows),'fitted':sum(not r['fallback'] for r in rows),'fallback':sum(r['fallback'] for r in rows),'selection_counts':{str(l):sum(r['lambda']==l for r in rows) for l in sorted(set(r['lambda'] for r in rows))},'tune_event_weighted_nll':(sum(r['tune_nll']*r['tune_events'] for r in rows if r['tune_events'])/sum(r['tune_events'] for r in rows if r['tune_events']) if any(r['tune_events'] for r in rows) else None)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--market',required=True,choices=MARKETS);ap.add_argument('--bindings',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();m=a.market;work=a.out;work.mkdir(parents=True,exist_ok=True)
 report={'market':m,'status':'INIT','scientific_identity':'POST_HOC_DIAGNOSTIC_CANDIDATE' if m in ('GROCERY','HM') else 'POST_HOC_CROSS_MODEL','runtime':runtime(),'planned_fits':len(fit_arms(m))*2*(4 if m in ('GROCERY','HM') else 1),'fits':[],'failures':[]}
 try:
  bindings=read(a.bindings);cfg=read(path(bindings['source_config']));src=sources(cfg,m);d,fr=get_features(m,src,bindings,work);report['features']=fr;signature={'feature_sha256':fr['feature_sha256'],'package_sha256':sha(ROOT/'SHA256_MANIFEST.csv')}
  splits=list(split(d,m));indices=np.concatenate([np.flatnonzero(v) for _,_,v in splits]);blocks=[(d['timeblock'][v] if m in ('X5','REES46') else np.full(int(v.sum()),block)) for block,_,v in splits];meta=assemble_meta(d,indices,blocks)
  if m=='HM':bindings['hm_fresh_legacy_lambdas']=hm_fresh_legacy_lambdas(bindings,work)
  # Baseline gate before expensive fits; save the fresh B1 outputs, including absolute arm losses.
  bp=[];aud={}
  for block,tr,ev in splits:
   print(m,block,'B1 gate',flush=True);p,au=add_b1(d,m,tr,ev,block,bindings);bp.append(p);aud[block]=au
  p={k:np.concatenate([pp[k] for pp in bp]) for k in bp[0]};del bp
  report['baseline_gate']=b1_gate(p,meta,m);report['b1_tuning_audit']={b:{k:summarize_b1_tune(rows) for k,rows in au.items()} for b,au in aud.items()}
  # Raw-level smoke fits check actual feature shape and runtime on a bounded subset, never scientific output.
  first,tt,ee=splits[0];sm=[]
  for fam in ('LOGIT','HGB'):
   try:
    ti=np.flatnonzero(tt)[:2048];vi=np.flatnonzero(ee)[:512];x=feature(d,ti,'D28','RAW',True,fam);z=feature(d,vi,'D28','RAW',True,fam)
    if fam=='LOGIT':sc=np.std(x,axis=(0,1));sc[sc<=1e-12]=1;x/=sc;z/=sc
    _,detail=fit_predict(fam,x,d['y'][ti],z,penalty(fam,'STRONG'),a.threads,smoke=True);sm.append({'family':fam,'status':'PASS',**detail})
   except Exception as exc:sm.append({'family':fam,'status':'FAILED','error_type':type(exc).__name__});traceback.print_exc()
  report['smoke']=sm;dump(work/'PROGRESS.json',report)
  # Resume per independent block/arm. Never stop on a single failed model fit.
  completed={};total=report['planned_fits'];num=0
  for block,tr,ev in splits:
   bd=work/'FITS'/block;bd.mkdir(parents=True,exist_ok=True)
   for fam in ('LOGIT','HGB'):
    for arm in fit_arms(m):
     aid=arm_id(fam,*arm);num+=1;print(m,block,aid,num,'/',total,flush=True)
     if next(x['status'] for x in sm if x['family']==fam)!='PASS':report['failures'].append({'block':block,'arm':aid,'status':'BLOCKED_SMOKE'});continue
     try:
      pr,rec,resumed=fit_one(d,tr,ev,arm,fam,bd,{**signature,'block':block},a.threads);completed.setdefault(aid,{})[block]=bd/(aid+'.npz');report['fits'].append({'block':block,'arm':aid,'resumed':resumed,'receipt':rec});del pr
     except Exception as exc:
      traceback.print_exc();report['failures'].append({'block':block,'arm':aid,'status':'FAILED_FIT','error_type':type(exc).__name__,'reason_code':str(exc) if str(exc) in ('LOGIT_CONVERGENCE_FAIL','LOGIT_PERMUTATION','HGB_ITERATION_COUNT','HGB_PERMUTATION','INVALID_PROBABILITY') else 'SEE_PRIVATE_LOG'})
     dump(work/'PROGRESS.json',report)
  for aid,bb in completed.items():
   if len(bb)==len(splits):p[aid]=np.concatenate([loadnp(bb[block])['p'] for block,_,_ in splits])
  del d
  c,L=contrasts_for(p,meta,m);report['metrics']={k:metrics(v,meta['y']) for k,v in p.items()};report['metrics_by_timeblock']={str(b):{k:float(v[meta['timeblock']==b].mean()) for k,v in L.items()} for b in np.unique(meta['timeblock'])}
  # Aggregate only complete-market arms. Private event/probability outputs are never included in return ZIP.
  npz(work/'EVAL_META_PRIVATE.npz',**meta)
  pred_dir=work/'EVAL_PROBS_PRIVATE';pred_dir.mkdir(exist_ok=True)
  for k in p:npz(pred_dir/(k+'.npz'),p=p[k],nll=L[k])
  del p,L
  dump(work/'PROGRESS.json',report)
  print(m,'paired bootstrap start',flush=True)
  with threadpool_limits(limits=max(1,min(a.threads,4))):rows,draws=summarize(c,meta,work)
  report['contrasts']=rows
  if 'common_support' in meta:
   mask=meta['common_support'];report['stable_assortment_events']=int(mask.sum());report['stable_assortment_reference_count']={'X5':534574,'REES46':50893}[m];report['stable_assortment_count_matches']=int(mask.sum())==report['stable_assortment_reference_count'];report['stable_assortment_contrasts']={}
   for k,v in c.items():
    if k.startswith('A_') and 'OLD' in k and mask.any():
     z={'mean':float(v[mask].mean()),'events':int(mask.sum())}
     from stats import cluster_draws,interval
     for g in ('hh','task'):
      draws1,_,ng=cluster_draws(v[mask],meta[g][mask]);z[g]={**interval(draws1[:,0]),'clusters':ng}
     report['stable_assortment_contrasts'][k]=z
  draw_arrays={}
  for g,z in draws.items():
   for k,arr in z['bands'].items():draw_arrays[g+'__'+k+'__bands']=arr;draw_arrays[g+'__'+k+'__overall']=z['overall'][k];draw_arrays[g+'__'+k+'__positive']=z['positive'][k]
  npz(work/'BOOTSTRAP_AGG_PRIVATE.npz',**draw_arrays)
  report['status']='PASS' if len(report['fits'])==total and not report['failures'] else 'PARTIAL_FITS'
 except Exception as exc:
  traceback.print_exc();report['status']='BLOCKED_OR_FAILED';report['failure_type']=type(exc).__name__;report['reason_code']=str(exc) if str(exc).startswith(('B1_ANCHOR','X5_HIST_ARM','X5_EXTENSION_ARM','HM_EXTENSION_ANCHOR','FORMAL_POPULATION','FORMAL_TASK_COUNT','DEPTH_ROSTER','M0_BASELINE','SOURCE_ROLE','SOURCE_TYPE','SPLIT_EMPTY','DUPLICATE_EVENT')) else (str(exc).split(':')[0] if str(exc).split(':')[0] in ('SOURCE_SHA_MISMATCH_OR_MISSING','X5_RESUME_LINEAGE','X5_PRIOR_EVENT_IDENTITY_MISMATCH','HM_SHARD_MANIFEST_COUNT','HM_ROSTER','REES_FROZEN_GRID_MISMATCH','X5_PRIOR_TASK_FILE_COUNT','GROCERY_EMPTY_TUNE_BAND','REES46_RESUME_RAW_SOURCE_IDENTITY_MISMATCH','REES46_RESUME_FROZEN_ENGINE_OR_CONFIG_IDENTITY_MISMATCH','REES46_RESUME_GENERATED_CACHE_HASH_MISMATCH','REES46_RESUME_GENERATED_CACHE_MISSING') else 'SEE_PRIVATE_LOG')
  if isinstance(exc,ModuleNotFoundError):report['missing_module']=exc.name
 dump(work/'REPORT.json',report);print(m,report['status'],len(report['fits']),'/',report['planned_fits'],flush=True)
 return 0 if report['status']=='PASS' else 2
if __name__=='__main__':raise SystemExit(main())
