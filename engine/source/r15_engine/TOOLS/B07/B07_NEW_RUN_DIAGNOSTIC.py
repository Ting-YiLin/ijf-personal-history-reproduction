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
 require(run.name!='R16-20261126T020843Z-d5d6890f','HISTORICAL_RUN_REJECTED')
 required={'SUMMARY.json','FINAL_REPRO_RECEIPT.json','SOURCE_PREFLIGHT.json','ENVIRONMENT_RECEIPT.json','R15_FIT_EXECUTION_AUDIT.json','CANDIDATE_FINAL_AUTHORITY.json','FRESH_RESULTS_LOCK.json'}
 require(all((run/name).is_file() for name in required),'NEW_RUN_RECEIPT_MISSING')
 summary=read(run/'SUMMARY.json');final=read(run/'FINAL_REPRO_RECEIPT.json');pre=read(run/'SOURCE_PREFLIGHT.json');env=read(run/'ENVIRONMENT_RECEIPT.json');fit=read(run/'R15_FIT_EXECUTION_AUDIT.json');authority=read(run/'CANDIDATE_FINAL_AUTHORITY.json')
 run_id=summary.get('run_id')
 require(run_id and run_id==run.name,'SUMMARY_RUN_ID_MISMATCH')
 require(all(x.get('run_id')==run_id for x in (final,fit,authority)),'CROSS_RECEIPT_RUN_ID_MISMATCH')
 cls=final.get('execution_classification',{})
 require(cls.get('process_status')=='PASS_FRESH_FORMAL_RUN' and cls.get('fresh_output_root_empty_at_start') is True and cls.get('resume_arguments_used') is False,'NOT_A_FRESH_COMPLETE_RUN')
 require(cls.get('formal_model_refits')==74 and cls.get('reused_formal_model_fits')==0,'FORMAL_FIT_RECEIPT_MISMATCH')
 require(fit.get('status')=='PASS_FRESH_74_ACTUAL_FITS' and fit.get('expected_fit_count')==74 and fit.get('actual_new_fit_count')==74 and fit.get('reused_fit_count')==0 and fit.get('all_market_eval_events')==1610529 and fit.get('fresh_run_no_resume_args') is True,'FRESH_FIT_AUDIT_MISMATCH')
 require(pre.get('status')=='PASS' and pre.get('private_paths_written_to_receipt') is False,'SOURCE_PREFLIGHT_RECEIPT_INVALID')
 roles=pre.get('roles',[]);require(len(roles)==14 and all(r.get('status')=='PASS' and len(str(r.get('sha256','')))==64 for r in roles),'SOURCE_PREFLIGHT_ROLE_SET')
 role_key={(r.get('market'),r.get('role')) for r in roles};require(len(role_key)==14,'SOURCE_PREFLIGHT_DUPLICATE_ROLE')
 required_raw={'GROCERY':{'transactions_provider_raw','products_provider_raw','promotions_provider_raw'},'HM':{'transactions_zip','articles_csv'},'X5':{'retailhero_original_zip'},'REES46':{'2019-Oct.csv.gz','2019-Nov.csv.gz','2019-Dec.csv.gz','2020-Jan.csv.gz','2020-Feb.csv.gz','2020-Mar.csv.gz','2020-Apr.csv.gz'}}
 expected=set()
 for market,names in required_raw.items():expected.update((market,n) for n in names)
 expected.add(('REES46','rees_frozen_config'))
 require(role_key==expected,'SOURCE_PREFLIGHT_ROLE_SET')
 source_register=csvread(candidate/'source_contract'/'SOURCE_ROLE_REGISTER.csv')
 source_sha={(r['market'],r['source_role']):r['sha256'].lower() for r in source_register}
 alias={('HM','transactions_zip'):'transactions_provider_raw',('HM','articles_csv'):'articles_provider_raw'}
 for row in roles:
  market,role=row['market'],row['role']; key=(market,alias.get((market,role),role))
  expected_sha=source_sha.get(key)
  if role=='rees_frozen_config':
   require(row['sha256'].lower() in {'dbf8164d8d1d21ebf754ed6f6127b86e568c8ef51eb13d5a4659996be5181c2d','fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248'},'FROZEN_REES46_CONFIG_HASH')
  else:require(expected_sha==row['sha256'].lower(),'RAW_SOURCE_HASH_MISMATCH:'+market+':'+role)
 require(authority.get('status')=='CANDIDATE_FINAL_AUTHORITY_READY_FOR_CONTROLLER_APPROVAL','CANDIDATE_AUTHORITY_INVALID')
 require(authority.get('fresh_results_locked_before_historical_comparison') is True and authority.get('historical_values_used_as_calculation_inputs') is False,'FRESH_RESULT_LOCK_ORDER_INVALID')
 require(authority.get('source_preflight',{}).get('status')=='PASS' and authority.get('source_preflight',{}).get('role_count')==14,'AUTHORITY_PREFLIGHT_MISMATCH')
 require(authority.get('evaluation_events_total')==1610529 and authority.get('expected_evaluation_events_total')==1610529,'AUTHORITY_EVENT_TOTAL_MISMATCH')
 require(final.get('fresh_fit_execution_audit',{}).get('sha256')==sha(run/'R15_FIT_EXECUTION_AUDIT.json'),'FINAL_FIT_AUDIT_HASH_MISMATCH')
 require(final.get('candidate_final_authority',{}).get('sha256')==sha(run/'CANDIDATE_FINAL_AUTHORITY.json'),'FINAL_AUTHORITY_HASH_MISMATCH')
 require(final.get('result_lock_sha256')==sha(run/'FRESH_RESULTS_LOCK.json'),'FINAL_RESULT_LOCK_HASH_MISMATCH')
 actual_runtime,expected_runtime=runtime_from_lock(candidate)
 env_packages=env.get('packages',{})
 require(env.get('python')==actual_runtime['python'] and {k:env_packages.get(k) for k in expected_runtime}==expected_runtime,'ENVIRONMENT_RECEIPT_MISMATCH')
 require(env.get('requirements_lock_sha256')==sha(candidate/'requirements-lock.txt'),'ENVIRONMENT_LOCK_HASH_MISMATCH')
 feature_receipt=read(paths['hm_features_receipt']);report=read(paths['hm_report'])
 require(feature_receipt.get('status')=='PASS_FEATURES' and report.get('status')=='PASS','HM_FEATURE_OR_REPORT_STATUS')
 pop=feature_receipt.get('population',{})
 require(pop.get('events')==292846 and pop.get('tasks')==222,'HM_RECEIPT_POPULATION_MISMATCH')
 require(report.get('features',{}).get('feature_sha256')==feature_receipt.get('feature_sha256') and report.get('features',{}).get('population')==pop and report.get('features',{}).get('input_signature')==feature_receipt.get('input_signature') and report.get('features',{}).get('lineage')==feature_receipt.get('lineage'),'HM_REPORT_FEATURE_RECEIPT_MISMATCH')
 require(feature_receipt.get('feature_sha256')==hashes['hm_features_private_npz'],'HM_FEATURE_FILE_HASH_MISMATCH')
 lineage=feature_receipt.get('lineage',{})
 require(lineage.get('groups_sha256')==hashes['hm_prepared_groups'] and lineage.get('roster_sha256')==hashes['formal_group_crosswalk'] and lineage.get('shard_manifest_sha256')==sha(run/'R15/HM/HMPACK/LOCAL/EVENT_SHARDS_MANIFEST.json'),'HM_UPSTREAM_HASH_MISMATCH')
 hm_roles={r['role']:r['sha256'].lower() for r in roles if r['market']=='HM'}
 input_sig=feature_receipt.get('input_signature',{})
 require(input_sig.get('transactions_provider_raw')==hm_roles.get('transactions_zip') and input_sig.get('articles_provider_raw')==hm_roles.get('articles_csv'),'HM_RAW_INPUT_RECEIPT_MISMATCH')
 required_arms={'B1_HIST_D28','B1_CUMTUNE12','B1_D28TUNE9','B1_D28TUNE12'}
 require(required_arms.issubset(report.get('metrics',{})),'SAME_RUN_FOUR_ARMS_MISSING')
 require(authority.get('markets',{}).get('HM',{}).get('feature_sha256')==hashes['hm_features_private_npz'] and authority.get('markets',{}).get('HM',{}).get('r15_report_sha256')==hashes['hm_report'] and authority.get('markets',{}).get('HM',{}).get('evaluation_meta_sha256')==hashes['hm_eval_meta'],'AUTHORITY_HM_ARTIFACT_HASH_MISMATCH')
 artifacts={x.get('path'):x.get('sha256') for x in authority.get('fresh_result_artifacts',[]) if isinstance(x,dict)}
 artifact_map={'R15/HM/FEATURES_PRIVATE.npz':'hm_features_private_npz','R15/HM/FEATURES_RECEIPT.json':'hm_features_receipt','R15/HM/EVAL_META_PRIVATE.npz':'hm_eval_meta','R15/HM/REPORT.json':'hm_report','R15/HM/HMPACK/LOCAL/groups.csv':'hm_prepared_groups','R15/HM/HMPACK/LOCAL/EVENT_SHARDS_MANIFEST.json':None,'HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv':'hm_nine_point_tune_ledger'}
 for rel,key in artifact_map.items():
  actual=sha(run/rel)
  require(artifacts.get(rel)==actual,'RUN_ARTIFACT_RECEIPT_HASH_MISMATCH:'+rel)
  if key:require(actual==hashes[key],'RUN_ARTIFACT_HASH_MISMATCH:'+rel)
 # The diagnostic must consume exactly the integrated source copy and the source-locked H&M engine.
 b05=read(candidate/'R20_5_B05_INTEGRATION_RECEIPT.json')
 require(b05.get('status')=='PASS_B05_COPY_PATCH_ONLY' and sha(candidate/'run_reproduce.py')==b05.get('runner_sha256') and sha(candidate/'v10_engine/TOOLS/v10_fresh_analysis.py')==b05.get('patched_sha256'),'B05_INTEGRATION_SOURCE_MISMATCH')
 upstream=authority.get('upstream_program_sha256',{})
 upstream_paths=['run_reproduce.py','reproduce.py','formal_authority.py','build_delivery.py','requirements-lock.txt','TOLERANCE_POLICY.json','r15_engine/RUN.py','r15_engine/run_market.py','r15_engine/features.py','r15_engine/infra.py','r15_engine/models.py','r15_engine/stats.py','r16_fresh_x5.py','v10_engine/route_grocery.py','v10_engine/route_hm.py','v10_engine/route_rees46.py','v10_engine/TOOLS/x5_taskmap_generator.py','v10_engine/PROGRAMS/X5_H2/x5_science_engine_frozen.py','v10_engine/TOOLS/build_x5_fresh_pairs.py','v10_engine/TOOLS/v10_fresh_analysis.py','v10_engine/TOOLS/v9_postprocess.py','v10_engine/TOOLS/build_four_figures.py','v5_closure.py']
 candidate_hashes={}
 for rel in upstream_paths:
  actual=sha(candidate/rel);require(upstream.get(rel)==actual,'UPSTREAM_SOURCE_HASH_MISMATCH:'+rel);candidate_hashes[rel]=actual
 for key,rel in [('formal_group_crosswalk','r15_engine/V10_ENGINE/EVIDENCE/HM_PRODUCT_GROUP_225_CROSSWALK.csv'),('models_py','r15_engine/models.py'),('features_py','r15_engine/features.py'),('infra','r15_engine/infra.py'),('stats','r15_engine/stats.py')]:require(sha(candidate/rel)==locks[key],'B07_SOURCE_LOCK_MISMATCH:'+rel)
 required_artifacts=['SUMMARY.json','FINAL_REPRO_RECEIPT.json','SOURCE_PREFLIGHT.json','ENVIRONMENT_RECEIPT.json','R15_FIT_EXECUTION_AUDIT.json','CANDIDATE_FINAL_AUTHORITY.json','FRESH_RESULTS_LOCK.json','R15/HM/FEATURES_PRIVATE.npz','R15/HM/FEATURES_RECEIPT.json','R15/HM/EVAL_META_PRIVATE.npz','R15/HM/REPORT.json','R15/HM/HMPACK/LOCAL/groups.csv','R15/HM/HMPACK/LOCAL/EVENT_SHARDS_MANIFEST.json','HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv']
 run_hashes={rel:sha(run/rel) for rel in required_artifacts}
 return {'schema':'IJF_R20_5_B07_NEW_RUN_SOURCE_RECEIPT_1','status':'PASS_NEW_FORMAL_RUN_INPUTS','run_id':run_id,'run_receipt_sha256':{name:run_hashes[name] for name in ['SUMMARY.json','FINAL_REPRO_RECEIPT.json','SOURCE_PREFLIGHT.json','ENVIRONMENT_RECEIPT.json','R15_FIT_EXECUTION_AUDIT.json','CANDIDATE_FINAL_AUTHORITY.json','FRESH_RESULTS_LOCK.json']},'run_artifact_sha256':{name:run_hashes[name] for name in required_artifacts if name.startswith(('R15/HM/','HM/'))},'candidate_source_sha256':candidate_hashes,'b07_source_sha256':{'entrypoint':sha(Path(__file__)),'source_locks':sha(Path(__file__).with_name('B07_SOURCE_LOCKS.json'))},'runtime':actual_runtime,'population_claim':{k:v for k,v in pop.items() if k!='eval_event_fingerprint'},'formal_fit_count':74,'reused_fit_count':0,'full_run_evaluation_events':1610529,'fixed_resampling':{'reps':2000,'seed':2026111002,'cluster_levels':['hh','task']}}

def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--candidate',type=Path,required=True);a.add_argument('--out',type=Path);a.add_argument('--validate-only',action='store_true',help='verify fresh-run receipts only; does not load features or compute')
 args=a.parse_args();start=time.perf_counter();run=args.run.resolve();c=args.candidate.resolve();out=args.out.resolve() if args.out else None
 require((run/'SUMMARY.json').is_file(),'NEW_RUN_RECEIPT_MISSING')
 require(not (out and out.exists()),'USE_NEW_OUTPUT_DIRECTORY')
 require(not out or (not out.is_relative_to(run) and not out.is_relative_to(c)),'OUTPUT_INSIDE_RUN_OR_CANDIDATE')
 h=run/'R15/HM';engine=c/'r15_engine';locks=read(Path(__file__).with_name('B07_SOURCE_LOCKS.json'))
 paths={'hm_features_private_npz':h/'FEATURES_PRIVATE.npz','hm_features_receipt':h/'FEATURES_RECEIPT.json','hm_nine_point_tune_ledger':run/'HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv','hm_report':h/'REPORT.json','hm_prepared_groups':h/'HMPACK/LOCAL/groups.csv','formal_group_crosswalk':engine/'V10_ENGINE/EVIDENCE/HM_PRODUCT_GROUP_225_CROSSWALK.csv','hm_eval_meta':h/'EVAL_META_PRIVATE.npz','models_py':engine/'models.py','features_py':engine/'features.py','infra':engine/'infra.py','stats':engine/'stats.py'}
 hashes={k:sha(p) for k,p in paths.items()}
 require(all(hashes[k]==locks[k] for k in ('formal_group_crosswalk','models_py','features_py','infra','stats')),'B07_SOURCE_LOCK_MISMATCH')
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
 report=read(paths['hm_report']);rows=csvread(paths['hm_nine_point_tune_ledger']);groups=csvread(paths['hm_prepared_groups']);group_ids=[str(r[next(iter(r))]) for r in groups];formal={r['cluster_id'] for r in csvread(paths['formal_group_crosswalk']) if r['in_locked_eval'].lower()=='true'};tokens={g:f'G{i+1:03d}' for i,g in enumerate(sorted(group_ids))};ordered=[tokens[g] for g in group_ids if g in formal];require(len(ordered)==222 and len(rows)==23976,'LEDGER_ROSTER')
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
