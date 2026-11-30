"""New read-only feature adapters. Frozen source state functions remain unchanged."""
from infra import *
import numpy as np
import pandas as pd
from collections import defaultdict
import shutil,subprocess,datetime

def x5_features(src,bindings,work):
 sys.path.insert(0,str(ENGINE));import route_x5_h3 as route
 e,_=route.load_engine()
 raw=src['retailhero_original_zip']; mp=check(path(bindings['x5_preoutcome_mapping']['path']),LOCKS['X5_PREOUTCOME_MAPPING']); lm_binding=bindings.get('x5_fresh_lambda_map')
 if not isinstance(lm_binding,dict) or not lm_binding.get('path') or not lm_binding.get('sha256'):raise RuntimeError('X5_FRESH_RAW_LAMBDA_MAP_REQUIRED')
 lm=check(path(lm_binding['path']),lm_binding['sha256'])
 cache=work/'mapped.npz'; old=bindings.get('x5_previous_run','')
 if old:
  old=path(old);r=read(old/'RECEIPT.json');
  if r['provider_raw_sha256']!=LOCKS['X5_RAW_SOURCE'] or r['preoutcome_mapping_sha256']!=LOCKS['X5_PREOUTCOME_MAPPING'] or r['frozen_engine_sha256']!=sha(ENGINE/'PROGRAMS/X5_H3/PROGRAM/core_engine.py'):raise RuntimeError('X5_RESUME_LINEAGE')
  cache=check(old/'GENERATED_THIS_RUN/C_MAPPED_EVENTS_H3_RAW.npz',r['fresh_cache_sha256'])
 else:
  e.build_augmented_cache(raw,mp,cache,LOCKS['X5_RAW_SOURCE'],LOCKS['X5_PREOUTCOME_MAPPING'],lambda x:print(x,flush=True))
 a=e.load_cache(cache);e.validate_cache(a)
 with lm.open(encoding='utf-8-sig',newline='') as f:lmap=e.lambda_map_from_rows(list(csv.DictReader(f)),a['task_hash'])
 ix=np.flatnonzero((a['week']>=9)&(a['week']<=16));n=len(ix)
 data={k:np.empty((n,6),np.float64) for k in ('RAW','T30','T180','CUM','D28','OLD')}
 for k in ('y','hh','task','week','t','day','tx'):data[k]=a[k][ix]
 data['key']=ix.astype(np.int64);data['block']=np.zeros(n,np.int16);data['timeblock']=data['week'];data['train']=data['week']<=10;data['eval']=~data['train'];data['fixed_lam']=np.empty(n);data['common_support']=np.empty(n,bool)
 jx=0
 for ti,(lo,hi) in enumerate(e.task_slices(a['task'],200)):
  state=e.TaskState(6);i=lo
  while i<hi:
   t=int(a['t'][i]);j=i+1
   while j<hi and a['t'][j]==t:j+=1
   batch=[]
   for k in range(i,j):
    h=int(a['hh'][k]);d=int(a['day'][k]);y=int(a['y'][k]);batch.append((h,t,d,y))
    if not 9<=a['week'][k]<=16:continue
    f=state.score_features(h,t,d)
    if ix[jx]!=k:raise RuntimeError('X5_FEATURE_ALIGNMENT')
    for dst,sk in [('RAW','raw'),('T30','p30'),('T180','p180'),('CUM','cum'),('D28','cur'),('OLD','lag')]:data[dst][jx]=f[sk]
    own_cur,own_lag=state.get_hh(h).own_windows(d)
    data['common_support'][jx]=bool(np.all(state.current-own_cur>0) and np.all(state.lagged-own_lag>0))
    data['fixed_lam'][jx]=lmap[ti][e.coarse_bin(f['k'])];jx+=1
   state.update_batch(batch);i=j
  if (ti+1)%25==0:print('X5 features',ti+1,'/200',flush=True)
 if jx!=n:raise RuntimeError('X5_FEATURE_COUNT')
 if old and (old/'PRIVATE_TASK_OUTPUTS').is_dir():
  fs=sorted((old/'PRIVATE_TASK_OUTPUTS').glob('task_*.npz'))
  if len(fs)!=200:raise RuntimeError('X5_PRIOR_TASK_FILE_COUNT')
  for ti,f in enumerate(fs):
   z=loadnp(f);mask=data['eval']&(data['task']==ti)
   for k in ('hh','task','week','t','y','tx'):
    if k in z and not np.array_equal(z[k],data[k][mask]):raise RuntimeError('X5_PRIOR_EVENT_IDENTITY_MISMATCH')
 return data,{'cache_sha256':sha(cache),'mapping_sha256':sha(mp),'lambda_sha256':sha(lm)}

def hm_prepare(src,bindings,work):
 sys.path.insert(0,str(ENGINE));import route_hm as r
 pack=path(bindings['hm_prepared_pack']) if bindings.get('hm_prepared_pack') else work/'HMPACK'
 if not bindings.get('hm_prepared_pack'):
  orig=ENGINE/'PROGRAMS/HM/HMPACK';pack.mkdir(exist_ok=True)
  for sub in ('PROGRAM','CFG'):shutil.copytree(orig/sub,pack/sub,dirs_exist_ok=True)
  (pack/'INPUT').mkdir(exist_ok=True)
  tx=pack/'INPUT/transactions_train.csv';art=pack/'INPUT/articles.csv'
  if not tx.is_file() or sha(tx)!=r.EXPECTED_TX:r.copy_from_zip(src['transactions_provider_raw'],tx)
  if not art.is_file() or sha(art)!=r.EXPECTED_ART:shutil.copyfile(src['articles_provider_raw'],art)
  check(art,r.EXPECTED_ART)
  for script in ('prepare_frozen_groups.py','prepare_event_shards.py'):
   with (work/(script+'.log')).open('w',encoding='utf-8') as log:subprocess.run([sys.executable,'-u',str(pack/'PROGRAM'/script)],cwd=pack,stdout=log,stderr=subprocess.STDOUT,check=True)
 local=pack/'LOCAL';groups=check(local/'groups.csv',r.EXPECTED_GROUPS);man=check(local/'EVENT_SHARDS_MANIFEST.json',r.EXPECTED_EVENTS_MANIFEST)
 rows=read(man)
 if len(rows)!=225:raise RuntimeError('HM_SHARD_MANIFEST_COUNT')
 for row in rows:check(local/'EVENT_SHARDS'/ (row['group_id']+'.csv'),row['sha256'])
 return local,{'groups_sha256':sha(groups),'shard_manifest_sha256':sha(man)}

def simple_features(market,src,bindings,work):
 # Exact original construction, market priors, same-time batch history. Only
 # training/evaluation windows are retained; warmup still updates state.
 frames=[];lineage={}
 if market=='GROCERY':
  g=module(ENGINE/'PROGRAMS/GROCERY/grocery_raw_b1_adapter.py','grocery_source')
  design=bindings.get('grocery_retained_design')
  if not isinstance(design,dict) or not design.get('path') or design.get('sha256')!=GROCERY_RETAINED_DESIGN_SHA256:raise RuntimeError('GROCERY_RETAINED_DESIGN_BINDING_REQUIRED')
  design_path=check(path(design['path']),GROCERY_RETAINED_DESIGN_SHA256)
  ev,_=g.build_events(src['transactions_provider_raw'],design_path)
  for gid,df in ev.groupby('task_id',sort=True):frames.append((str(gid),df.rename(columns={'week':'week_index'})))
 else:
  local,lineage=hm_prepare(src,bindings,work)
  h=module(ENGINE/'PROGRAMS/HM/hm_b1_adapter.py','hm_source')
  groups=pd.read_csv(local/'groups.csv',dtype=str,keep_default_na=False)
  if len(groups)!=225:raise RuntimeError('HM_GENERATED_GROUP_COUNT')
  selected=[]
  for gid,_,*cands in groups.itertuples(index=False,name=None):
   shard=pd.read_csv(local/'EVENT_SHARDS'/(gid+'.csv'),dtype=str,keep_default_na=False)
   if len(shard):
    weeks=pd.to_numeric(shard.week_index,errors='raise').astype(int)
    has_eval=bool(((weeks>=33)&(weeks<=53)).any())
   else:has_eval=False
   if not has_eval:continue
   df=shard
   df['event_time']=pd.to_datetime(df.event_time,utc=True);df['week_index']=pd.to_numeric(df.week_index).astype(int);df['choice_idx']=df.target_sku.map({s:i for i,s in enumerate(cands)})
   if df.choice_idx.isna().any():raise RuntimeError('HM_TARGET_MAPPING')
   df['task_id']=gid;df['source_row_key']=df.event_id
   frames.append((gid,df));selected.append(gid)
  if len(selected)!=222 or len(set(selected))!=222:raise RuntimeError('HM_EVAL_GROUP_COUNT')
  lineage.update({'generated_groups':225,'evaluation_groups':len(selected),'selection_rule':'contains at least one event in frozen evaluation weeks 33-53','frozen_crosswalk_used':False})
 rows=[]
 for gi,(gid,df) in enumerate(frames):
  if market=='HM':
   curr=h.b0_by_event(df);cum=h.market_prior_by_event(df,None)
  df=df.sort_values(['event_time','event_id'],kind='mergesort');state={}
  for _,batch in df.groupby('event_time',sort=False):
   for r in batch.itertuples(index=False):
    w=int(r.week_index);hh=str(r.household_id);y=int(r.choice_idx)
    if 28<=w<=53:
     own=state.get(hh,np.zeros(6)).copy()
     if market=='HM':key=(str(r.event_id),str(r.source_row_key));p=curr[key];c=cum[key]
     else:p=np.array([getattr(r,'market_p'+str(j)) for j in range(6)]);c=p
     rows.append((token(r.event_id),token(hh),gi,w,y,own,p,c,int(r.event_time.value),str(r.event_id)))
   for r in batch.itertuples(index=False):
    hh=str(r.household_id);state.setdefault(hh,np.zeros(6))[int(r.choice_idx)]+=1
  if (gi+1)%25==0:print(market,'features',gi+1,'/',len(frames),flush=True)
 if not rows:raise RuntimeError('FEATURES_EMPTY')
 out={k:np.asarray([r[i] for r in rows],dtype=dtype) for i,(k,dtype) in enumerate([('key',np.uint64),('hh',np.uint64),('task',np.int32),('week',np.int16),('y',np.int8),('RAW',np.float64),('D28',np.float64),('CUM',np.float64),('t',np.int64),('source_sort',str)])}
 # rolling folds reference same pre-event features, no duplicated history update
 return out,lineage

def rees_features(src,bindings,work):
 e=module(ENGINE/'CODE/legacy/src/models/rees46_transport_engine_frozen.py','rees_source');cfgpath=check_rees_design(path(bindings['rees_frozen_config']));cfg=read(cfgpath)
 if list(map(float,cfg['lambda_grid']))!=[.5,1.,2.,3.,5.,8.,12.,20.,40.]:raise RuntimeError('REES_FROZEN_GRID_MISMATCH')
 if bindings.get('rees_previous_run'):
  r=module(ENGINE/'ENGINEERING_CANDIDATE/rees46_route.py','rees_route');purchase,mapping,_=r.resolve_resume_cache(path(bindings['rees_previous_run']),SOURCE_LOCKS['REES46'],LOCKS['REES46_FROZEN_ENGINE'],sha(cfgpath))
 else:
  purchase=work/'purchase_events.bin';mapping=work/'mapping.json';e.build_mappings_and_purchase_cache([src[k] for k in SOURCE_LOCKS['REES46']],cfg,purchase,mapping,progress=print)
 blocks=e.load_binding(mapping);pairs,cats=e.mapping_union(blocks);byday={}
 for bi,b in enumerate(blocks):
  d=datetime.date.fromisoformat(b['start']);end=datetime.date.fromisoformat(b['end'])
  while d<=end:byday[d.toordinal()]=bi;d+=datetime.timedelta(days=1)
 pst={};ust={};last={};rows=[]
 def flush(batch):
  if not batch:return
  t,day,*_=batch[0];bi=byday.get(day);b=blocks[bi] if bi is not None else None
  if b is not None:
   for _,_,uid,cid,pid in batch:
    alts=b['alt'].get(cid)
    if alts is None or pid not in alts:continue
    f=e.market_and_personal_features([(cid,p) for p in b['mapping'][cid]],uid,t,day,pst,ust,last)
    support=True
    for product in b['mapping'][cid]:
     ps=pst[(cid,product)];us=ust.get((uid,cid,product));oc,ol=us.window_counts(day) if us is not None else (0,0)
     support=support and ps.current-oc>0 and ps.lagged-ol>0
    rows.append((len(rows),e.stable_u64(str(uid).encode(),person=b'MRSPUSR1'),e.stable_u64(str(cid).encode(),person=b'MRSPCAT1'),bi,b['scope']=='DEV',int(alts[pid]),f['raw'],f['cum'],f['cur'],f['lag'],support))
  for _,_,uid,cid,pid in batch:
   if cid in cats:last[(uid,cid)]=t
   k=(cid,pid)
   if k not in pairs:continue
   if k not in pst:pst[k]=e.ProductState()
   pst[k].update(uid,t,day);uk=(uid,cid,pid)
   if uk not in ust:ust[uk]=e.UserProdState()
   ust[uk].update(day)
 with purchase.open('rb',buffering=16*1024*1024) as f:
  batch=[];cur=None;n=0
  while True:
   r=f.read(e.REC_STRUCT.size)
   if not r:break
   if len(r)!=e.REC_STRUCT.size:raise RuntimeError('REES_CACHE_TRUNCATED')
   t,day,uid,cid,pid=e.REC_STRUCT.unpack(r)
   if cur!=t:flush(batch);batch=[];cur=t
   if cid in cats or (cid,pid) in pairs:batch.append((t,day,uid,cid,pid))
   n+=1
   if n%1000000==0:print('REES scan',n,flush=True)
  flush(batch)
 if not rows:raise RuntimeError('REES_EMPTY')
 out={k:np.asarray([r[i] for r in rows],dtype=dtype) for i,(k,dtype) in enumerate([('key',np.int64),('hh',np.uint64),('task',np.uint64),('timeblock',np.int16),('train',bool),('y',np.int8),('RAW',np.float64),('CUM',np.float64),('D28',np.float64),('OLD',np.float64),('common_support',bool)])};out['eval']=~out['train'];out['fallback']=np.array(float(cfg['lambda_fallback']))
 return out,{'purchase_sha256':sha(purchase),'mapping_sha256':sha(mapping),'frozen_config_sha256':sha(cfgpath)}

def split(d,m):
 if m in ('GROCERY','HM'):
  for b,(tr,ev) in FOLDS.items():yield b,(d['week']>=tr[0])&(d['week']<=tr[1]),(d['week']>=ev[0])&(d['week']<=ev[1])
 else:yield 'ALL',d['train'],d['eval']
def validate(d,m):
 ev=np.zeros(len(d['y']),bool)
 for b,t,v in split(d,m):
  if not t.any() or not v.any() or (t&v).any():raise RuntimeError('SPLIT_EMPTY_OR_OVERLAP')
  ev|=v
 if len(np.unique(d['key']))!=len(ev):raise RuntimeError('DUPLICATE_EVENT_KEY')
 if ev.sum()!=EXPECTED[m]['events'] or len(np.unique(d['hh'][ev]))!=EXPECTED[m]['clusters']:raise RuntimeError('FORMAL_POPULATION_MISMATCH')
 depth=d['RAW'].sum(axis=1)
 expected_bands={'GROCERY':[10505,10959,13476,5634],'HM':[257890,33120,1808,28],'X5':[567529,328500,230088,63526],'REES46':[63762,15903,5901,1900]}
 if [int(np.sum(ev & mask)) for mask in (depth==0,(depth>0)&(depth<=2),(depth>=3)&(depth<=9),depth>=10)]!=expected_bands[m]:raise RuntimeError('DEPTH_ROSTER_MISMATCH')
 for k in ('D28','CUM','OLD'):
  if k in d and (not np.isfinite(d[k]).all() or (d[k]<=0).any() or not np.allclose(d[k].sum(axis=1),1,atol=1e-12)):raise RuntimeError('INVALID_MARKET_PRIOR')
 actual=float(-np.log(d['D28'][ev,d['y'][ev]]).mean())
 tasks=len(np.unique(d['task'][ev]));expected_tasks={'GROCERY':99,'HM':222,'X5':200,'REES46':402}
 if tasks!=expected_tasks[m]:raise RuntimeError('FORMAL_TASK_COUNT_MISMATCH')
 return {'events':int(ev.sum()),'clusters':len(np.unique(d['hh'][ev])),'tasks':tasks,'m0_nll':actual,'depth_counts':expected_bands[m], 'eval_event_fingerprint':hashlib.sha256(b''.join(np.ascontiguousarray(d[k][ev]).tobytes() for k in ('key','hh','task','y','week','t','tx','timeblock') if k in d)).hexdigest()}
