"""New-run supplemental evidence and final-paper gate; no historical result inputs."""
import csv,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
from stage2_table_gate import evaluate
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def figure_gate(run,out):
 specs={'FIGURE_1_DIRECT_CONTRASTS.csv':('market','contrast'), 'FIGURE_2_DATA.csv':('market','depth_band'), 'FIGURE_3_DATA.csv':('panel','family','variant','setting','cluster_unit','contrast_id'), 'FIGURE_S1_DATA.csv':('arm','cluster_unit','contrast_id')}
 numeric={'estimate','ci_low','ci_high','events','market_event_share','common_target_share','gain_m0_minus_b1','bootstrap_reps','seed','hm_clusters','x5_clusters','valid_draws','clusters'}
 result=[]
 for name,keys in specs.items():
  try:
   ref=ROOT/'references/final_targets'/name; fresh=run/'FIGURES'/name
   a,b=rows(ref),rows(fresh)
   key=lambda r:tuple(r[k] for k in keys)
   x,y={key(r):r for r in a},{key(r):r for r in b}
   if len(x)!=len(a) or len(y)!=len(b) or x.keys()!=y.keys():raise ValueError('figure key coverage mismatch')
   for k,r in x.items():
    s=y[k]; bad=[]
    for f in numeric & r.keys():
     if not r[f]:continue
     if not s.get(f) or not math.isclose(float(r[f]),float(s[f]),rel_tol=0,abs_tol=1e-12):bad.append(f)
    result.append({'file':name,'key':list(k),'status':'REVIEW' if bad else 'PASS','fields_review':bad,'source_sha256':sha(fresh)})
  except Exception as exc:result.append({'file':name,'status':'BLOCKED','error':type(exc).__name__})
 ok=len(result)==44 and all(r['status']=='PASS' for r in result)
 receipt={'status':'PASS_FINAL_FIGURE_DATA' if ok else 'REVIEW_FINAL_FIGURE_DATA','rows':result,'scope':'44 reference data rows, not image pixel identity'};write(out/'FINAL_FIGURE_GATE.json',receipt);return receipt

def supplement_gate(run,out):
 targets=load(ROOT/'references/final_targets/SUPPLEMENT_TARGETS.json');results=[]
 for t in targets:
  r=dict(t)
  try:
   p=run/t['file'];v=load(p)
   for key in t['path']:v=v[key]
   d=t['decimals'];ok=math.isfinite(v) and abs(float(t['display'])-v)<=(0.5*10**(-d)+1e-12 if d else 0)
   r.update(value=v,status='PASS' if ok else 'REVIEW',source_sha256=sha(p))
  except Exception as exc:r.update(status='BLOCKED',error=type(exc).__name__)
  results.append(r)
 result={'status':'PASS_SUPPLEMENT_DISPLAY' if all(r['status']=='PASS' for r in results) else 'REVIEW_SUPPLEMENT_DISPLAY','checks':results,'scope':'selected supplemental results; not all narrative claims'};write(out/'FINAL_SUPPLEMENT_GATE.json',result);return result

def run_integration(run,rees_config):
 run=Path(run).resolve(); out=run/'FINAL_VALIDATION';out.mkdir(exist_ok=True)
 tasks=[]
 for task,script,args,receipt,status_key in [('B1','compute_b1_b2.py',['b1'],'B1_X5_LOW_MASS.json','status'),('B2','compute_b1_b2.py',['b2'],'B2_HM_TUNE_COMPARISON.json','status'),('B3','compute_b3.py',[],'B3_S62_SUPPLEMENT.json','overall_status'),('B4','compute_b4.py',[],'B4_H4_PAIRED_CI.json','status')]:
  dest=run/task;dest.mkdir(exist_ok=False);start=time.monotonic()
  env=os.environ.copy();env.update(R16_STAGE2_TASK_ROOT=str(dest),R16_AUTHORITY_WORK_ROOT=str(run),R16_FORMAL_RUN_ROOT=str(run),R16_CANDIDATE_ROOT=str(ROOT),R16_EVIDENCE_OUTPUT=str(dest),R16_REES_CONFIG=str(rees_config))
  with (dest/'execution.log').open('w',encoding='utf-8') as log: p=subprocess.run([sys.executable,'-B',str(ROOT/'supplement'/script),*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  r=dest/receipt; obj=load(r) if r.is_file() else {};ok=p.returncode==0 and str(obj.get(status_key,'')).startswith('PASS') and (task=='B4' or obj.get('run_id')==run.name)
  tasks.append({'task':task,'status':'PASS' if ok else 'BLOCKED','exit_code':p.returncode,'receipt':str(r.relative_to(run)).replace(os.sep,'/'),'sha256':sha(r) if r.is_file() else None,'seconds':round(time.monotonic()-start,2)})
 try: table=evaluate(run,out)
 except Exception as exc:table={'status':'BLOCKED_FINAL_TABLE_GATE','error':type(exc).__name__};write(out/'FINAL_TABLE_GATE.json',table)
 fig=figure_gate(run,out)
 sup=supplement_gate(run,out)
 ok=all(t['status']=='PASS' for t in tasks) and table['status']=='PASS_FINAL_TABLE_DISPLAY' and fig['status']=='PASS_FINAL_FIGURE_DATA' and sup['status']=='PASS_SUPPLEMENT_DISPLAY'
 result={'run_id':run.name,'status':'PASS_STAGE2_INTEGRATION' if ok else 'REVIEW_STAGE2_INTEGRATION','tasks':tasks,'table':table,'figure_status':fig['status'],'supplement_status':sup['status'],'narrative_full_trace':'NOT_CLOSED','publication_authorized':False};write(run/'STAGE2_INTEGRATION_RECEIPT.json',result);return result
