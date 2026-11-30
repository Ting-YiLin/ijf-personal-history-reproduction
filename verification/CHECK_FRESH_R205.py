"""Compare new-run artifacts only, with the approved manuscript's printed/plot targets."""
import argparse,csv,json,hashlib,math,re,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,r):p.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def write(p,rs):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def numbers(s):
 s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',str(s)).replace('−','-')
 return re.findall(r'(?<![A-Za-z0-9.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![A-Za-z0-9.])',s)
def displayed(s,v):
 if not isinstance(v,list):v=[v]
 a=numbers(s)
 return len(a)==len(v) and all(math.isfinite(float(y)) and abs(float(x)-float(y))<=(0.5000001*10**(-len(x.split('.')[1]))+1e-12 if '.' in x else 0) for x,y in zip(a,v))
def index_unique(rs,key):
 d={key(r):r for r in rs};assert len(d)==len(rs),'DUPLICATE_KEY';return d

def check_tables(run,out):
 ref=rows(ROOT/'R205_TABLE_TARGETS.csv');t=run/'FINAL_VALIDATION/FINAL_TABLE_TRACE.csv';lookup=index_unique(rows(t),lambda r:r['cell_id']) if t.is_file() else {};rs=[]
 assert len(ref)==1592
 for r in ref:
  rec=dict(r);rec.update(fresh_value='',source_sha256='',status='BLOCKED',reason='')
  try:
   x=lookup[r['old_cell']];p=(run/x['source']).resolve();assert p.is_relative_to(run) and p.is_file();assert x['source']==r['source'] and x['selector']==r['selector'],'SOURCE_OR_SELECTOR_MISMATCH';assert sha_cached(p)==x['sha256'],'SOURCE_SHA_MISMATCH';v=json.loads(x['fresh_value']);s=r['display']
   if r['table']=='M_Table_4_A' and r['column']=='1' and '%' in s:s=re.search(r'[\d.]+%',s).group()
   rec.update(fresh_value=x['fresh_value'],source_sha256=x['sha256'],status='PASS' if displayed(s,v) else 'REVIEW')
  except Exception as e:rec.update(reason=type(e).__name__+': '+str(e)[:160])
  rs.append(rec)
 write(out/'R20_5_CELL_TRACE.csv',rs);counts=dict(collections.Counter(r['status'] for r in rs));return {'status':'PASS' if counts=={'PASS':1592} else 'REVIEW','counts':counts,'scope':'current paper mapped empirical cells only'}
from functools import lru_cache
sha_cached=lru_cache(maxsize=None)(sha)
def check_figures(run,out):
 p=ROOT/'AUTHORITY/FIGURES';r=[]
 def check(fig,ref,key,src,selector,get,fields,tol):
  x={'figure':fig,'key':str(key),'source':src,'selector':selector,'reference':json.dumps({a:ref[a] for a in fields}),'fresh':'','source_sha256':'','max_abs_difference':'','tolerance':tol,'status':'BLOCKED','reason':''}
  try:
   v=get();d=max(abs(float(ref[a])-float(v[a])) for a in fields);x.update(fresh=json.dumps({a:float(v[a]) for a in fields}),source_sha256=sha_cached(run/src),max_abs_difference=d,status='PASS' if math.isfinite(d) and d<=tol else 'REVIEW')
  except Exception as e:x['reason']=type(e).__name__+': '+str(e)[:100]
  r.append(x)
 def contrast(m,c,g):
  v=load(run/f'R15/{m}/REPORT.json')['contrasts'][c];return {'estimate':v['mean'],'ci_low':v[g]['ci_low'],'ci_high':v[g]['ci_high']}
 trip=('estimate','ci_low','ci_high')
 for a in rows(p/'FIGURE_1_R18_2_DATA.csv'):
  m,c=a['market'],a['contrast'];check('1',a,c,f'R15/{m}/REPORT.json',c+' task',lambda:contrast(m,c,'task'),trip,5.00001e-7)
 def from_csv(src,match):
  q=[v for v in rows(run/src) if match(v)];assert len(q)==1;return q[0]
 for a in rows(p/'FIGURE_2_R18_2_COVERAGE.csv'):
  k=(a['market'],a['depth_band']);src='FIGURES/FIGURE_2_DATA.csv';check('2a',a,k,src,str(k),lambda:from_csv(src,lambda v:(v['market'],v['depth_band'])==k),('events','market_event_share','common_target_share','gain_m0_minus_b1','ci_low','ci_high'),1e-10)
 for a in rows(p/'FIGURE_2_R18_2_REVERSAL.csv'):
  k=(a['family'],a['variant']);src='FIGURES/FIGURE_3_DATA.csv';check('2b',a,k,src,str(k),lambda:from_csv(src,lambda v:(v['family'],v['variant'])==k and v['panel']=='standardisation'),trip,1e-10)
 for a in rows(p/'FIGURE_3_R18_2_HALF_LIFE.csv'):
  c=a['contrast_id'];check('3a',a,c,'R15/X5/REPORT.json',c+' task',lambda:contrast('X5',c,'task'),trip,1e-10)
 # Figure 3b: direct same-run M6 source, as in final R20.5 closure.
 src='M6/SAFE/X5_MASS.json'
 for a in rows(p/'FIGURE_3_R18_2_INTERACTION.csv'):
  k=a['contrast'].replace('−','-').replace(' ','').replace('-','_MINUS_')
  def mass():
   v=load(run/src)[k];return {'estimate':v['estimate'],'ci_low':v['task']['ci_low'],'ci_high':v['task']['ci_high']}
  check('3b',a,a['contrast'],src,k,mass,trip,5.00001e-7)
 for a in rows(p/'FIGURE_S1_DATA.csv'):
  c=a['contrast_id'];g='hh' if a['cluster_unit']=='household' else 'task';check('C.1',a,(c,g),'R15/X5/REPORT.json',c+' '+g,lambda:contrast('X5',c,g),trip,1e-10)
 write(out/'R20_5_FIGURE_TRACE.csv',r);counts=dict(collections.Counter(x['status'] for x in r));return {'status':'PASS' if counts=={'PASS':69} else 'REVIEW','counts':counts,'scope':'numeric plot data only; operator verifies rendering'}
def check_b07(path,out,run_id):
 ref=load(ROOT/'LOCKS/R20_5_APPENDIX_C3_B07_COMPARISON.json');r=[]
 if not path or not path.is_file():return {'status':'BLOCKED','reason':'B07_RESULT_MISSING'}
 d=load(path);assert d['run_id']==run_id and run_id!='R16-20261126T020843Z-d5d6890f'
 def add(n,v,t,dec):r.append({'field':n,'fresh':v,'target':t,'status':'PASS' if abs(v-t)<=0.5000001*10**(-dec)+1e-12 else 'REVIEW'})
 for k,n in [('legacy9','cumulative_tuning_9'),('cum12','cumulative_tuning_12'),('d289','current_tuning_9'),('d2812','current_tuning_12')]:add(k,d['means'][k],ref['arms'][n]['authority_display'],9)
 for k,refkey,grp in [('same_selector_grid','same_selector_grid_delta',('hh','task')),('same_selector_prior_grid_interaction','prior_by_grid_interaction',('task',))]:
  q=d['contrasts'][k];t=ref[refkey];add(k,q['mean'],t['authority_display'],6)
  for g in grp:
   target=t[('household' if g=='hh' else 'group')+'_ci_authority_display'];
   for i,n in enumerate(('ci_low','ci_high')):add(k+'_'+g+'_'+n,q[g][n],target[i],6)
   add(k+'_'+g+'_valid',q[g]['valid_draws'],2000,0)
 for b in d['blocks']:add('positive_'+b['block'],int(b['same_selector_grid_delta']>0),1,0)
 add('four_blocks',len(d['blocks']),4,0)
 add('four_arms',len(d['historical_arm_replay_errors']),4,0)
 r.append({'field':'max_arm_replay_error','fresh':max(map(abs,d['historical_arm_replay_errors'].values())),'target':0,'status':'PASS' if max(map(abs,d['historical_arm_replay_errors'].values()))<=1e-12 else 'REVIEW'})
 write(out/'R20_5_B07_TRACE.csv',r);return {'status':'PASS' if all(x['status']=='PASS' for x in r) else 'REVIEW','checks':len(r),'source_sha256':sha(path)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--b07',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run=a.run.resolve();
 if run.name=='R16-20261126T020843Z-d5d6890f':raise SystemExit('HISTORICAL_RUN_REJECTED')
 a.out.mkdir(parents=True,exist_ok=True);result={}
 for name,fn in [('tables',lambda:check_tables(run,a.out)),('figures',lambda:check_figures(run,a.out)),('b07',lambda:check_b07(a.b07,a.out,run.name))]:
  try:result[name]=fn()
  except Exception as e:result[name]={'status':'BLOCKED','error_type':type(e).__name__}
 result['status']='PASS_MAPPED_NUMERIC_GATES_ONLY' if all(v['status']=='PASS' for v in result.values()) else 'REVIEW_MAPPED_NUMERIC_GATES';result['run_id']=run.name;result['narrative_full_trace']='OPERATOR_REQUIRED';save(a.out/'R20_5_NUMERIC_GATE.json',result);print(json.dumps(result,indent=2));return 0 if result['status'].startswith('PASS') else 3
if __name__=='__main__':raise SystemExit(main())
