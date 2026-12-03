"""Fresh-run H&M B07 diagnostic; validates run receipts and performs no model fits."""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def runtime_from_lock(candidate):
 import importlib.metadata as md, platform, re
 lines=(candidate/'requirements-lock.txt').read_text(encoding='utf-8').splitlines()
 expected={}
 for line in lines:
  line=line.strip()
  if not line or line.startswith('#'):continue
  m=re.fullmatch(r'([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)',line)
  require(m is not None,'INVALID_REQUIREMENTS_LOCK')
  expected[m.group(1)]=m.group(2)
 actual={'python':platform.python_version()}
 for name in expected:
  try:actual[name]=md.version(name)
  except md.PackageNotFoundError:raise RuntimeError('DEPENDENCY_MISSING:'+name)
 require(actual['python']=='3.13.6','PYTHON_VERSION_MISMATCH')
 require({k:v for k,v in actual.items() if k!='python'}==expected,'DEPENDENCY_VERSION_MISMATCH')
 return actual,expected

def contrast_summary(L,hh,tasks,stats,reps=2000,seed=2026111002):
 contrasts={'legacy_grid':L['cum12']-L['legacy9'],'same_selector_grid':L['cum12']-L['cum9'],'selector_difference':L['cum9']-L['legacy9'],'recent_grid':L['d2812']-L['d289'],'same_selector_prior_grid_interaction':(L['d2812']-L['d289'])-(L['cum12']-L['cum9']),'same_selector_prior9_difference':L['d289']-L['cum9']}
 vals=np.column_stack(list(contrasts.values()))
 results={k:{'mean':float(v.mean()),'events':len(v)} for k,v in contrasts.items()}
 for group_name,group in [('hh',hh),('task',tasks)]:
  draws,_,clusters=stats.cluster_draws(vals,group,reps=reps,seed=seed)
  for j,k in enumerate(contrasts):
   results[k][group_name]={**stats.interval(draws[:,j]),'clusters':clusters}
 return contrasts,results

def validate_new_run_inputs(run,candidate,paths,hashes,locks):
 require(run.name.startswith('R205-'),'CURRENT_RUN_ID_REQUIRED')
 summary=read(run/'SUMMARY.json');pre=read(run/'SOURCE_PREFLIGHT.json')
 require(summary.get('run_id')==run.name,'RUN_ID_MISMATCH')
 require(pre.get('status')=='PASS' and len(pre.get('roles',[]))==15 and all(r.get('status')=='PASS' for r in pre['roles']),'FRESH_SOURCE_PREFLIGHT')
 receipt=read(paths['hm_features_receipt']);report=read(paths['hm_report'])
 require(receipt.get('status')=='PASS_FEATURES' and report.get('status')=='PASS','HM_FEATURE_REPORT_STATUS')
 require(receipt.get('feature_sha256')==hashes['hm_features_private_npz'] and report.get('features',{}).get('feature_sha256')==receipt['feature_sha256'],'FRESH_HM_FEATURE_HASH')
 require(receipt.get('population',{}).get('events')==292846 and receipt.get('population',{}).get('tasks')==222,'HM_POPULATION')
 lineage=receipt.get('lineage',{})
 require(lineage.get('groups_sha256')==hashes['hm_prepared_groups'] and lineage.get('shard_manifest_sha256')==sha(run/'R15/HM/HMPACK/LOCAL/EVENT_SHARDS_MANIFEST.json'),'HM_FRESH_GROUP_SHARD_LINEAGE')
 roles={r['role']:r['sha256'] for r in pre['roles'] if r['market']=='HM'}
 inputs=receipt.get('input_signature',{})
 require(inputs.get('transactions_provider_raw')==roles.get('transactions_csv',roles.get('transactions_zip')) and inputs.get('articles_provider_raw')==roles.get('articles_csv'),'HM_INPUT_SIGNATURE')
 require(receipt.get('input_signature')==report.get('features',{}).get('input_signature'),'HM_REPORT_INPUT_SIGNATURE')
 actual,expected=runtime_from_lock(candidate)
 return {'status':'PASS_CURRENT_RUN_HM_SCIENCE_INPUTS','run_id':run.name,'source_preflight_sha256':sha(run/'SOURCE_PREFLIGHT.json'),'feature_receipt_sha256':hashes['hm_features_receipt'],'ledger_sha256':hashes['hm_nine_point_tune_ledger'],'runtime':actual,'roster_source':'same_run_event_shards'}

def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--candidate',type=Path,required=True);a.add_argument('--out',type=Path);a.add_argument('--validate-only',action='store_true',help='verify fresh-run receipts only; does not load features or compute')
 args=a.parse_args();start=time.perf_counter();run=args.run.resolve();c=args.candidate.resolve();out=args.out.resolve() if args.out else None
 require((run/'SUMMARY.json').is_file(),'NEW_RUN_RECEIPT_MISSING')
 require(not (out and out.exists()),'USE_NEW_OUTPUT_DIRECTORY')
 require(not out or (not out.is_relative_to(run) and not out.is_relative_to(c)),'OUTPUT_INSIDE_RUN_OR_CANDIDATE')
 h=run/'R15/HM';engine=c/'r15_engine';locks=read(Path(__file__).with_name('B07_SOURCE_LOCKS.json'))
 paths={'hm_features_private_npz':h/'FEATURES_PRIVATE.npz','hm_features_receipt':h/'FEATURES_RECEIPT.json','hm_nine_point_tune_ledger':run/'HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv','hm_report':h/'REPORT.json','hm_prepared_groups':h/'HMPACK/LOCAL/groups.csv','hm_eval_meta':h/'EVAL_META_PRIVATE.npz','models_py':engine/'models.py','features_py':engine/'features.py','infra':engine/'infra.py','stats':engine/'stats.py'}
 hashes={k:sha(p) for k,p in paths.items()}
 require(all(hashes[k]==locks[k] for k in ('models_py','features_py','infra','stats')),'B07_SOURCE_LOCK_MISMATCH')
 source_receipt=validate_new_run_inputs(run,c,paths,hashes,locks)
 if args.validate_only:
  print(json.dumps(source_receipt,indent=2,sort_keys=True));return 0
 require(out is not None,'OUT_REQUIRED_FOR_COMPUTE')

 sys.path.insert(0,str(engine));import infra,models,stats,features
 import platform,importlib.metadata as md
 from threadpoolctl import threadpool_limits
 receipt=read(paths['hm_features_receipt']);actual={'python':platform.python_version(),**{k:md.version(k) for k in receipt['runtime'] if k!='python'}};require(actual==receipt['runtime'],'RUNTIME_MISMATCH')
 with np.load(paths['hm_features_private_npz'],allow_pickle=False) as f:d={k:f[k] for k in f.files}
 pop=features.validate(d,'HM');require(pop==receipt['population'],'POPULATION_MISMATCH')
 report=read(paths['hm_report']);rows=csvread(paths['hm_nine_point_tune_ledger']);groups=csvread(paths['hm_prepared_groups']);group_ids=[str(r[next(iter(r))]) for r in groups];formal={g for g in group_ids if any(33<=int(r['week_index'])<=53 for r in csvread(h/'HMPACK/LOCAL/EVENT_SHARDS'/(g+'.csv')))};tokens={g:f'G{i+1:03d}' for i,g in enumerate(sorted(group_ids))};ordered=[tokens[g] for g in group_ids if g in formal];require(len(ordered)==222 and len(rows)==23976,'LEDGER_ROSTER')
 ledger={}
 for r in rows:
  key=(r['block_id'],r['group_token'],r['history_bin']);v=(float(r['fresh_selected_lambda']),int(r['tune_events'] or 0));require(key not in ledger or ledger[key]==v,'LEDGER_INCONSISTENCY');ledger[key]=v
 require(len(ledger)==2664,'LEDGER_CELL_COUNT')
 labels=['0_2','3_9','10_plus'];depth=models.maturity(d['RAW'].sum(1));names=['legacy9','cum9','cum12','d289','d2812'];losses={k:[] for k in names};indices=[];block_rows=[];diff_count={'fitted':0,'fallback':0};affected=0;fit_count=0;weight=0;weighted_tune=0.;max_worsening=0.;cell_deltas=[];impact={k:{"events":0,"sum_loss_difference":0.,"max_best_to_second_gap":None,"exact_tie_cells":0} for k in ("fitted","fallback")}
 for block,tr,ev in features.split(d,'HM'):
  ids=np.flatnonzero(ev);indices.append(ids);tasks=np.union1d(d['task'][tr],d['task'][ev]);sel={};aud={}
  for k,w,g in [('cum9','CUM',models.GRID9),('cum12','CUM',models.GRID12),('d289','D28',models.GRID9),('d2812','D28',models.GRID12)]:
   sel[k],aud[k]=models.choose_grid(d,tr,ev,w,'RAW',g,'','HM');require(len(aud[k])==3*len(tasks),'AUDIT_ROSTER')
  old=np.array([ledger[block,ordered[int(t)],labels[int(b)]][0] for t,b in zip(d['task'][ids],depth[ids])]);sel['legacy9']=old;affected+=int(np.count_nonzero(old!=sel['cum9']))
  for ti,t in enumerate(tasks):
   for b in range(3):
    q=3*ti+b;r9,r12=aud['cum9'][q],aud['cum12'][q];old_l,n=ledger[block,ordered[int(t)],labels[b]];require(n==r9['tune_events']==r12['tune_events'],'TUNE_EVENT_MISMATCH')
    if old_l!=r9['lambda']:
     kind='fitted' if n else 'fallback';diff_count[kind]+=1;mask=(d['task'][ids]==t)&(depth[ids]==b);cell_deltas.append({'block':block,'kind':kind,'eval_events':int(mask.sum()),'old_lambda':old_l,'same_selector9_lambda':r9['lambda'],'same_selector12_lambda':r12['lambda'],'tune_events':n,'best_to_second_gap':r9.get('best_to_second_gap'),'exact_best_tie_count':r9.get('exact_best_tie_count')})
    if n:
     fit_count+=1;delta=float(r12['tune_nll']-r9['tune_nll']);max_worsening=max(max_worsening,delta);weight+=n;weighted_tune+=n*delta
  block_loss={k:models.loss(models.b1(d['RAW'][ids],d['D28'][ids],sel[k]),d['y'][ids]) for k in names}
  for k in names:losses[k].append(block_loss[k])
  for kind in ('fitted','fallback'):
   changed=old!=sel['cum9']; fitted=np.array([ledger[block,ordered[int(t)],labels[int(b)]][1]>0 for t,b in zip(d['task'][ids],depth[ids])]); mask=changed&(fitted if kind=='fitted' else ~fitted);impact[kind]['events']+=int(mask.sum());impact[kind]['sum_loss_difference']+=float((block_loss['cum9'][mask]-block_loss['legacy9'][mask]).sum())
  block_rows.append({'block':block,'events':len(ids),'means':{k:float(v.mean()) for k,v in block_loss.items()},'same_selector_grid_delta':float((block_loss['cum12']-block_loss['cum9']).mean()),'implementation_delta':float((block_loss['cum9']-block_loss['legacy9']).mean())})
 ix=np.concatenate(indices);require(len(ix)==292846 and len(np.unique(d['key'][ix]))==len(ix),'EVAL_KEY_MISMATCH');L={k:np.concatenate(v) for k,v in losses.items()};means={k:float(v.mean()) for k,v in L.items()};target={'legacy9':'B1_HIST_D28','cum12':'B1_CUMTUNE12','d289':'B1_D28TUNE9','d2812':'B1_D28TUNE12'};errors={k:means[k]-report['metrics'][v]['nll'] for k,v in target.items()};require(max(map(abs,errors.values()))<=1e-12,'FORMAL_ARM_REPLAY_MISMATCH');require(fit_count==1034 and weight==294239,'FITTED_ROSTER')
 with threadpool_limits(limits=1):
  contrasts,results=contrast_summary(L,d['hh'][ix],d['task'][ix],stats,reps=2000,seed=2026111002)
 for kind,rec in impact.items():
  gaps=[r['best_to_second_gap'] for r in cell_deltas if r['kind']==kind and r['best_to_second_gap'] is not None];rec['max_best_to_second_gap']=max(gaps) if gaps else None;rec['exact_tie_cells']=sum((r['exact_best_tie_count'] or 0)>1 for r in cell_deltas if r['kind']==kind);rec['full_population_mean_loss_contribution']=rec['sum_loss_difference']/len(ix)
 result={'status':'PASS_DIAGNOSTIC_COMPUTED_PENDING_SCIENTIFIC_DECISION' if max_worsening<=1e-12 else 'REVIEW_NESTED_GRID_TUNE_LOSS','run_id':run.name,'source_sha256':hashes,'run_source_receipt':source_receipt,'runtime':actual,'population':{k:v for k,v in pop.items() if k!='eval_event_fingerprint'},'means':means,'historical_arm_replay_errors':errors,'contrasts':results,'blocks':block_rows,'selection_difference_counts':diff_count,'affected_eval_events':affected,'selection_impact_by_kind':impact,'fitted_cells':fit_count,'fitted_tune_event_sum':weight,'same_selector_tune_delta':weighted_tune/weight,'max_same_selector_tune_worsening':max_worsening,'model_fits':0,'elapsed_seconds':time.perf_counter()-start}
 # No event/group identifiers, raw features, per-event loss, or cell-level private data exported.
 out.mkdir(parents=True,exist_ok=False);(out/'B07_RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');print(result['status'])
if __name__=='__main__':main()
