"""Final-paper verifier: same-run data only. Frozen table text is comparison-only."""
from pathlib import Path
import csv,json,math,argparse
from collections import Counter,defaultdict
import pandas as pd
import v4_acceptance as v
from build_return_evidence import map_table_cells
ROOT=Path(__file__).resolve().parent

def readrows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def exact(run,c,report):
 # Keys and source scope were independently audited in stage 1; no numerical values are stored in selectors.
 source=c.audit_source; sel=c.audit_selector; h=c.header.lower(); block=c.block_id
 if source.startswith('R15/') and source.endswith('/REPORT.json') and (sel.startswith(('contrasts.','stable_assortment_contrasts.','metrics.')) or c.audit_method=='exact block count and denominator'):
  market=source.split('/')[1]; r=report[market]
  if sel.startswith('metrics.'):
   value=r['metrics'][sel.split('.')[1]]['nll']
  else:
   store,key=sel.split('.',1) if '.' in sel else ('contrasts',sel.split('|')[-1]);o=r[store][key]
   if block=='MAIN:Table 4:P1':
    value= [o['mean'],*v.ci_value(o,'task' if 'interaction' in h else 'hh')] if c.column in ('5','7') else v.ci_value(o,'task')
   elif block=='SUPPLEMENT:Table S11.3:P1':
    if 'common depth' in h and 'ci' in h:value=v.ci_value(o['task'],'common_depth')
    elif 'common depth' in h:value=o['common_depth_gain']
    elif 'positive history' in h:value=o['positive_history_gain']
    elif 'observed' in h:value=o['mean']
    elif 'd=0' in h:value=next(x['gain'] for x in o['depth_bands'] if x['band']=='0')
    else:raise ValueError('unknown S11.3 field '+h)
   elif 'blocks' in h or 'weeks' in h:
    b=o['time_blocks'];value=[sum((x['mean']<0 if 'negative' in h else x['mean']>0) for x in b),len(b)]
   elif 'household ci' in h or 'hh ci' in h:value=v.ci_value(o,'hh')
   elif 'group ci' in h:value=v.ci_value(o,'task')
   elif 'events' in h:value=o['events']
   elif 'group' in h:value=o['task']['clusters']
   else:value=o['mean']
  return v.artifact_record(run,value,source,'Stage 1 semantic selector',sel)
 if source in ('ANALYSIS/TABLE1_MARKET_RESULTS.csv','ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv') and c.audit_method=='independent market and depth exact':
  m,band,field=sel.split('|');a=[r for r in readrows(run/source) if r['market']==m and r['depth_band']==band and (source.endswith('TABLE2_DEPTH_STRATIFIED.csv') or r['model_id']=={'GROCERY':'B1_PRIMARY','HM':'B1_PRIMARY','X5':'B1_CURRENT','REES46':'B1_CURRENT_D28'}[m])];assert len(a)==1,(m,band,len(a));return v.artifact_record(run,float(a[0][field]),source,'exact market/depth selector',sel)
 if source=='B4/B4_FRESH_HGB_T90_METRICS.csv':
  a=[r for r in readrows(run/source) if r['market']=='X5' and r['metric']==sel];assert len(a)==1;return v.artifact_record(run,float(a[0]['value']),source,'same-run B4 aggregate',sel)
 return None

def compare(display,value):
 ref=v.tokens(display); vals=list(value) if isinstance(value,(tuple,list)) else [value]
 if len(ref)!=len(vals) or not ref:return False,'shape'
 for (r,d,raw),x in zip(ref,vals):
  if not isinstance(x,(int,float)) or not math.isfinite(x):return False,'nonfinite'
  tol=0.5*10**(-d)+1e-11 if d else 0
  if abs(r-x)>tol:return False,'outside displayed precision'
 return True,''

def evaluate(run,output):
 run=Path(run).resolve(); r15=run/'R15'; targets=pd.read_csv(ROOT/'references/final_targets/TABLE_TARGETS.csv',dtype=str,keep_default_na=False)
 cells=list(targets.itertuples(index=False)); by={c.cell_id:c for c in cells}; reports={m:v.load_json(r15/m/'REPORT.json') for m in v.MARKETS}
 cross=v.load_json(r15/'SAFE_RETURN/CROSS_MARKET.json'); cov=v.load_json(run/'M6/SAFE/CROSS_COVERAGE.json')
 rows=defaultdict(list);last={};context={}
 for c in cells:rows[c.block_id,c.row].append(c)
 for block,row in sorted(rows,key=lambda k:(k[0],int(k[1]))):
  # Market context is determined only from explicit row identifiers, not numeric cells.
  explicit=next((m for c in rows[block,row] if (m:=v.market_of(c.row_label+' '+c.historical_display_text))),None)
  if explicit:last[block]=explicit
  if block in last:context[block,row]=last[block]
 idx={}
 for name,keys,file in [('TABLE1_MARKET_RESULTS',('market','model_id','depth_band'),'TABLE1_MARKET_RESULTS'),('TABLE1_ALL_MODELS',('market','model_id'),'TABLE1_ALL_MODELS'),('TABLE2_DEPTH_STRATIFIED',('market','model_id','depth_band'),'TABLE2_DEPTH_STRATIFIED'),('S5_SOURCE',('market','model_id','metric'),'S5_WINDOW_AND_HGB_SOURCE'),('S7_SOURCE',('market',),'S7_BOOTSTRAP_SOURCE'),('S8_MATRIX',('gain_curve_market','share_market'),'S8_COMPOSITION_MATRIX_FRESH'),('S8_PAIRWISE',('market_a','market_b'),'S8_PAIRWISE_DECOMPOSITION_FRESH'),('S8_LOMO',('held_out_market',),'S8_LOMO_FRESH'),('LAMBDA_SUMMARY',('market','depth_band'),'R16_LAMBDA_AUDIT_SUMMARY_FRESH'),('S6_2_REFRESH',('market','depth_band'),'S6_2_CURRENT_MINUS_OLDER_FRESH')]:
  idx[name]=v.csv_index(run/'ANALYSIS'/ (file+'.csv'),keys)
 idx['DEPTH_BOOTSTRAP']=pd.read_csv(run/'ANALYSIS/DEPTH_GAIN_BOOTSTRAP_2000.csv')
 for name in ('HM_LEDGER','HM_GROUP_DISTRIBUTION','X5_GROUP_DISTRIBUTION','X5_MASS'):idx[name]=v.load_json(run/'M6/SAFE'/ (name+'.json'))
 fallback=map_table_cells(run,r15,targets)
 out=[]; empirical=empirical_ids(targets)
 for c in cells:
  rec={'cell_id':c.cell_id,'header':c.header,'reference_display':c.historical_display_text,'source':'','sha256':'','selector':'','fresh_value':'','status':'STATIC_OR_UNCLASSIFIED','reason':''}
  if c.cell_id in empirical:
   try:
    a=exact(run,c,reports) if not c.audit_method.startswith('prior') else None
    if a is None:a=v.generic_map(run,r15,c,by,reports,cross,cov,idx,context) or fallback.get(c.cell_id)
    if a is None:raise ValueError('unmapped')
    # The stage 1 audit recorded source identity; do not accept a numerically coincidental alternative.
    if a['source_artifact']!=c.audit_source:raise ValueError('source mismatch: '+a['source_artifact']+' vs '+c.audit_source)
    if v.sha(run/a['source_artifact'])!=a['source_sha256']:raise ValueError('source hash mismatch')
    if c.audit_selector and a.get("selector") != c.audit_selector:raise ValueError("selector mismatch")
    good,reason=compare(c.historical_display_text,a['fresh_value']);rec.update(source=a['source_artifact'],sha256=a['source_sha256'],selector=a.get('selector','') or a.get('formula',''),fresh_value=json.dumps(a['fresh_value']),status='PASS_DISPLAY' if good else 'REVIEW',reason=reason)
   except Exception as e:rec.update(status='BLOCKED',reason=type(e).__name__+': '+str(e)[:200])
  out.append(rec)
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 with (output/'FINAL_TABLE_TRACE.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 counts=Counter(x['status'] for x in out);result={'status':'PASS_FINAL_TABLE_DISPLAY' if counts['PASS_DISPLAY']==1672 and counts['STATIC_OR_UNCLASSIFIED']==720 else 'REVIEW_FINAL_TABLE_DISPLAY','counts':dict(counts),'scope':'table comparison only; 720 static/unclassified cells and narrative source trace are separate review scope','targets_sha256':v.sha(ROOT/'references/final_targets/TABLE_TARGETS.csv')}
 (output/'FINAL_TABLE_GATE.json').write_text(json.dumps(result,indent=2)+'\n');return result

def empirical_ids(targets):return set(targets.loc[targets['class']=='EMPIRICAL','cell_id'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();r=evaluate(a.run,a.out);print(json.dumps(r));raise SystemExit(0 if r['status'].startswith('PASS') else 3)
