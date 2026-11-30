from __future__ import annotations
import csv, io, json, math, statistics, time, zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

EPS=1e-15
DAY_US=86400*1_000_000
LN2=math.log(2.0)
J=6
GRID=[0.5,1.0,2.0,3.0,5.0,8.0,12.0,20.0,40.0]
BINS=['0_2','3_9','10_plus']


def stable_u64(raw: bytes) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8,person=b'MRSPCZ01').digest(),'little',signed=False)

def stable_hex(text: str) -> str:
    import hashlib
    return hashlib.sha256(('MRSP_CZ_TASK|'+text).encode('utf-8')).hexdigest()[:24]

def parse_iso_us(raw: bytes|str):
    if isinstance(raw,bytes): s=raw.decode('ascii',errors='strict').strip()
    else: s=raw.strip()
    if s.endswith(' UTC'): s=s[:-4]
    date_s,time_s=s.replace('T',' ').split(' ',1)
    y,m,d=map(int,date_s.split('-')); hhmmss=time_s.split('+',1)[0].split('Z',1)[0]
    parts=hhmmss.split(':'); hh=int(parts[0]); mm=int(parts[1]); secpart=parts[2]
    if '.' in secpart:
        ss_s,frac=secpart.split('.',1); ss=int(ss_s); micro=int((frac+'000000')[:6])
    else: ss=int(secpart); micro=0
    import datetime as dt
    ordv=dt.date(y,m,d).toordinal(); us=ordv*DAY_US+(hh*3600+mm*60+ss)*1_000_000+micro
    return us,ordv

def week_index(day_ord:int,week1_ord:int)->int: return ((day_ord-week1_ord)//7)+1

def coarse_bin(k:int)->str:
    if k<=2:return '0_2'
    if k<=9:return '3_9'
    return '10_plus'

def normalize_counts(counts):
    x=np.maximum(np.asarray(counts,dtype=np.float64),0.0); s=float(x.sum())
    return x/s if s>0 else np.full(len(x),1.0/len(x),dtype=np.float64)

def b1_prob(personal,market,lam):
    x=np.asarray(personal,dtype=np.float64)+float(lam)*np.asarray(market,dtype=np.float64); s=float(x.sum())
    if s<=0:return np.full(len(x),1.0/len(x),dtype=np.float64)
    p=x/s; p=np.maximum(p,EPS); p/=p.sum(); return p

def mass_preserve(decayed,raw):
    d=np.asarray(decayed,dtype=np.float64); r=np.asarray(raw,dtype=np.float64)
    rt=float(r.sum()); dt=float(d.sum())
    if rt<=0:return np.zeros_like(d)
    if not np.isfinite(dt) or dt<=0: raise FloatingPointError(f'MASS_PRESERVE_DECAY_TOTAL_INVALID raw_total={rt} decay_total={dt}')
    out=d*(rt/dt)
    if not np.all(np.isfinite(out)): raise FloatingPointError('MASS_PRESERVE_NONFINITE')
    if abs(float(out.sum())-rt)>max(1e-12,1e-12*rt): raise FloatingPointError('MASS_PRESERVE_TOTAL_FAIL')
    return out

@dataclass
class HHState:
    J:int=J
    raw:np.ndarray=field(init=False); d30:np.ndarray=field(init=False); d180:np.ndarray=field(init=False)
    decay_last_day:int|None=None; last_ts:int|None=None; recent56:deque=field(default_factory=deque)
    def __post_init__(self):
        self.raw=np.zeros(self.J,dtype=np.float64); self.d30=np.zeros(self.J,dtype=np.float64); self.d180=np.zeros(self.J,dtype=np.float64)
    def decay_view(self,day:int,H:int):
        arr=self.d30 if H==30 else self.d180
        if self.decay_last_day is None:return arr.copy()
        delta=max(0,day-self.decay_last_day); return arr*math.exp(-LN2*delta/H)
    def advance_decay_inplace(self,day:int):
        if self.decay_last_day is not None:
            delta=max(0,day-self.decay_last_day)
            if delta:
                self.d30*=math.exp(-LN2*delta/30.0); self.d180*=math.exp(-LN2*delta/180.0)
        self.decay_last_day=day
    def own_windows(self,day:int):
        while self.recent56 and day-self.recent56[0][0]>56:self.recent56.popleft()
        cur=np.zeros(self.J,dtype=np.float64); lag=np.zeros(self.J,dtype=np.float64)
        for d,a in self.recent56:
            age=day-d
            if 1<=age<=28:cur[a]+=1.0
            elif 29<=age<=56:lag[a]+=1.0
        return cur,lag

class TaskState:
    def __init__(self,J:int=J):
        self.J=J; self.global_cum=np.zeros(J); self.current=np.zeros(J); self.lagged=np.zeros(J); self.daily={}; self.last_advanced_day=None; self.hh={}
    def get_hh(self,h):
        x=self.hh.get(h)
        if x is None:x=HHState(self.J);self.hh[h]=x
        return x
    def advance_day(self,day:int):
        if self.last_advanced_day is None:self.last_advanced_day=day;return
        if day<self.last_advanced_day:raise RuntimeError('TASK_TIME_RUNS_BACKWARD')
        if day==self.last_advanced_day:return
        for d in range(self.last_advanced_day+1,day+1):
            b=self.daily.get(d-1)
            if b is not None:self.current+=b
            b=self.daily.get(d-29)
            if b is not None:self.current-=b;self.lagged+=b
            b=self.daily.get(d-57)
            if b is not None:self.lagged-=b;self.daily.pop(d-57,None)
        self.last_advanced_day=day
    def score_features(self,h:int,t:int,day:int):
        self.advance_day(day);hs=self.get_hh(h);own_cur,own_lag=hs.own_windows(day)
        cum=np.maximum(self.global_cum-hs.raw,0.0)+1.0
        cur=np.maximum(self.current-own_cur,0.0)+1.0
        lag=np.maximum(self.lagged-own_lag,0.0)+1.0
        raw=hs.raw.copy(); k=int(round(float(raw.sum())))
        return {'raw':raw,'k':k,'p30':hs.decay_view(day,30),'p180':hs.decay_view(day,180),'cum':normalize_counts(cum),'cur':normalize_counts(cur),'lag':normalize_counts(lag)}
    def update_batch(self,events):
        for h,t,day,a in events:
            self.advance_day(day);hs=self.get_hh(h);hs.advance_decay_inplace(day)
            hs.raw[a]+=1.0;hs.d30[a]+=1.0;hs.d180[a]+=1.0;hs.last_ts=t;hs.recent56.append((day,a));self.global_cum[a]+=1.0
            b=self.daily.get(day)
            if b is None:b=np.zeros(self.J,dtype=np.float64);self.daily[day]=b
            b[a]+=1.0

def load_cache(path:Path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def task_slices(tasks,ntasks):
    left=np.searchsorted(tasks,np.arange(ntasks),side='left');right=np.searchsorted(tasks,np.arange(ntasks),side='right');return list(zip(left,right))

def load_mapping(path:Path,expected_sha:str|None=None,J_:int=J):
    from common import sha256_file
    if expected_sha and sha256_file(path).lower()!=expected_sha.lower():raise RuntimeError('MAPPING_HASH_MISMATCH')
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    if 'mapping' not in obj or not isinstance(obj['mapping'],list):raise RuntimeError('MAPPING_SCHEMA')
    for m in obj['mapping']:
        if len(m.get('alternatives',[]))!=J_:raise RuntimeError('MAPPING_NOT_J6')
    return obj

def build_augmented_cache(raw:Path,mapping:Path,out:Path,raw_sha:str,map_sha:str,progress):
    from common import sha256_file,atomic_savez
    if sha256_file(raw,progress=True).lower()!=raw_sha.lower():raise RuntimeError('RAW_HASH_MISMATCH')
    mp=load_mapping(mapping,map_sha,J)
    prod={};task_hash=[]
    for ti,m in enumerate(mp['mapping']):
        task_hash.append(stable_hex(str(m['task_group'])))
        for ai,p in enumerate(m['alternatives']):
            key=str(p).encode('utf-8')
            if key in prod:raise RuntimeError('X5_PRODUCT_IN_MULTIPLE_TASKS')
            prod[key]=(ti,ai)
    week1_ord=parse_iso_us('2018-11-26 00:00:00')[1]
    T=[];D=[];W=[];H=[];G=[];Y=[];TX=[]; lines=kept=bytes_done=0;t0=time.time();last=t0
    with zipfile.ZipFile(raw) as z:
        names=[n for n in z.namelist() if Path(n).name.lower()=='purchases.csv']
        if len(names)!=1:raise RuntimeError('X5_PURCHASES_MEMBER_NOT_UNIQUE')
        total=max(z.getinfo(names[0]).file_size,1)
        with z.open(names[0]) as f:
            first=f.readline();bytes_done+=len(first);header=first.decode('utf-8-sig').rstrip('\r\n').split(',');idx={n:i for i,n in enumerate(header)}
            need=['client_id','transaction_id','transaction_datetime','product_id']
            if any(n not in idx for n in need):raise RuntimeError('X5_TRANSACTION_SCHEMA_MISMATCH')
            maxidx=max(idx[n] for n in need)
            for line in f:
                lines+=1;bytes_done+=len(line);parts=line.rstrip(b'\r\n').split(b',',maxidx+1)
                if len(parts)<=maxidx:continue
                hit=prod.get(parts[idx['product_id']])
                if hit is None:continue
                uid=parts[idx['client_id']];txid=parts[idx['transaction_id']]
                if not uid:continue
                if not txid:raise RuntimeError(f'X5_TRANSACTION_ID_EMPTY_AT_RAW_ROW_{lines}')
                t,day=parse_iso_us(parts[idx['transaction_datetime']]);ti,ai=hit
                T.append(t);D.append(day);W.append(week_index(day,week1_ord));H.append(stable_u64(uid));G.append(ti);Y.append(ai);TX.append(stable_u64(uid+b'\x1f'+txid+b'\x1f'+parts[idx['transaction_datetime']]));kept+=1
                now=time.time()
                if now-last>=15:
                    elapsed=now-t0;rate=bytes_done/max(elapsed,1e-9);eta=(total-bytes_done)/rate if rate>0 else None
                    progress(f'CACHE_BUILD rows={lines:,} mapped={kept:,} progress={100*bytes_done/total:.1f}% elapsed={elapsed:.0f}s ETA={(f"{eta:.0f}s" if eta is not None else "unknown")}');last=now
    arrs={'t':np.asarray(T,np.int64),'day':np.asarray(D,np.int32),'week':np.asarray(W,np.int16),'hh':np.asarray(H,np.uint64),'task':np.asarray(G,np.int16),'y':np.asarray(Y,np.int8),'tx':np.asarray(TX,np.uint64),'task_hash':np.asarray(task_hash,dtype='U24')}
    order=np.lexsort((arrs['t'],arrs['task']))
    for k in ['t','day','week','hh','task','y','tx']:arrs[k]=arrs[k][order]
    atomic_savez(out,**arrs)
    return {'raw_rows_scanned':lines,'mapped_events':kept,'tasks':len(task_hash)}

def _new_score_grid():return {b:{lam:[0.0,0] for lam in GRID} for b in BINS}

def choose_lambda(scores):
    chosen={}; tune_rows=[];present=[]
    for b in BINS:
        best=None;bestscore=-1e300
        for lam in GRID:
            ss,n=scores[b][lam]
            if not n:continue
            val=ss/n
            if val>bestscore:bestscore=val;best=lam
        if best is not None:chosen[b]=float(best);present.append(float(best))
    fallback=float(statistics.median(present)) if present else 5.0
    for b in BINS:chosen.setdefault(b,fallback)
    return chosen

def tune_task(cache,lo,hi):
    state=TaskState(J); score_sets={'ORIG':_new_score_grid(),'R_RAW':_new_score_grid(),'R_T30':_new_score_grid(),'R_T180':_new_score_grid()}
    i=lo
    while i<hi:
        t=int(cache['t'][i]);j=i+1
        while j<hi and int(cache['t'][j])==t:j+=1
        batch=[]
        for ix in range(i,j):
            w=int(cache['week'][ix]);h=int(cache['hh'][ix]);day=int(cache['day'][ix]);y=int(cache['y'][ix]);f=state.score_features(h,t,day);batch.append((h,t,day,y))
            if 9<=w<=10:
                b=coarse_bin(f['k'])
                for name,personal,market in [('ORIG',f['raw'],f['cum']),('R_RAW',f['raw'],f['cur']),('R_T30',f['p30'],f['cur']),('R_T180',f['p180'],f['cur'])]:
                    pt=float(np.asarray(personal,dtype=np.float64).sum())
                    py0=float(personal[y]); my=float(market[y])
                    for lam in GRID:
                        # Match the frozen original tuning arithmetic: market is a normalized probability vector, so denominator is personal_total + lambda.
                        py=max((py0+float(lam)*my)/(pt+float(lam)),EPS)
                        score_sets[name][b][lam][0]+=math.log(py);score_sets[name][b][lam][1]+=1
        state.update_batch(batch);i=j
    chosen={k:choose_lambda(v) for k,v in score_sets.items()}
    rows=[]
    for setting,scores in score_sets.items():
        for b in BINS:
            for lam in GRID:
                ss,n=scores[b][lam]; rows.append({'setting':setting,'maturity_bin':b,'lambda':lam,'logprob_sum':ss,'tune_n':n,'mean_logprob':(ss/n if n else None),'selected':int(float(chosen[setting][b])==float(lam))})
    return chosen,rows

ARMS=['F_RAW','F_T30','F_T180','R_RAW','R_T30','R_T180','M_T30','M_T180']

def score_task(cache,lo,hi,orig_lmap,retuned):
    state=TaskState(J); rec={k:[] for k in ['hh','task','week','t','y','tx']+['loss_'+a for a in ARMS]}; anomalies=[]; i=lo
    has_tx='tx' in cache
    while i<hi:
        t=int(cache['t'][i]);j=i+1
        while j<hi and int(cache['t'][j])==t:j+=1
        batch=[]
        for ix in range(i,j):
            w=int(cache['week'][ix]);h=int(cache['hh'][ix]);day=int(cache['day'][ix]);y=int(cache['y'][ix]);f=state.score_features(h,t,day);batch.append((h,t,day,y))
            if not (11<=w<=16):continue
            b=coarse_bin(f['k']); lam0=float(orig_lmap[b])
            try:m30=mass_preserve(f['p30'],f['raw']);m180=mass_preserve(f['p180'],f['raw'])
            except Exception as e:
                anomalies.append({'task':int(cache['task'][ix]),'t':t,'hh':h,'error':repr(e)});raise
            ps={
              'F_RAW':b1_prob(f['raw'],f['cur'],lam0),'F_T30':b1_prob(f['p30'],f['cur'],lam0),'F_T180':b1_prob(f['p180'],f['cur'],lam0),
              'R_RAW':b1_prob(f['raw'],f['cur'],retuned['R_RAW'][b]),'R_T30':b1_prob(f['p30'],f['cur'],retuned['R_T30'][b]),'R_T180':b1_prob(f['p180'],f['cur'],retuned['R_T180'][b]),
              'M_T30':b1_prob(m30,f['cur'],lam0),'M_T180':b1_prob(m180,f['cur'],lam0)}
            rec['hh'].append(h);rec['task'].append(int(cache['task'][ix]));rec['week'].append(w);rec['t'].append(t);rec['y'].append(y);rec['tx'].append(int(cache['tx'][ix]) if has_tx else 0)
            for a,p in ps.items():rec['loss_'+a].append(-math.log(max(float(p[y]),EPS)))
        state.update_batch(batch);i=j
    out={}
    for k,v in rec.items():
        if k=='hh' or k=='tx':dt=np.uint64
        elif k in ('task','week'):dt=np.int16
        elif k=='t':dt=np.int64
        elif k=='y':dt=np.int8
        else:dt=np.float64
        out[k]=np.asarray(v,dtype=dt)
    return out,anomalies

def validate_cache(cache):
    req=['t','day','week','hh','task','y','task_hash']; miss=[k for k in req if k not in cache]
    if miss:raise RuntimeError('CACHE_FIELDS_MISSING '+','.join(miss))
    n=len(cache['t'])
    for k in ['day','week','hh','task','y']:
        if len(cache[k])!=n:raise RuntimeError('CACHE_LENGTH_MISMATCH '+k)
    if len(cache['task_hash'])!=200:raise RuntimeError(f'CACHE_TASK_HASH_COUNT expected=200 got={len(cache["task_hash"])}')
    if np.any(np.diff(cache['task'])<0):raise RuntimeError('CACHE_TASK_ORDER_FAIL')
    # task then timestamp monotonic
    for lo,hi in task_slices(cache['task'],200):
        if hi>lo and np.any(np.diff(cache['t'][lo:hi])<0):raise RuntimeError('CACHE_TIME_ORDER_FAIL')
    return {'mapped_events':n,'tasks':len(cache['task_hash']),'has_tx':('tx' in cache)}

def parse_canonical_return(path:Path):
    out={'lambda_rows':None,'event':None,'h3':None,'cache_receipt':None,'source_hash':None}
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        def csv_rows(name):return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
        if 'C/LAMBDA_MAP_HASHED_TASKS.csv' in names:out['lambda_rows']=csv_rows('C/LAMBDA_MAP_HASHED_TASKS.csv')
        if 'C/EVENT_COUNTS.csv' in names:out['event']=csv_rows('C/EVENT_COUNTS.csv')[0]
        if 'C/H3_PRIVATE_CLOCK.csv' in names:out['h3']=csv_rows('C/H3_PRIVATE_CLOCK.csv')[0]
        if 'C/H2_SHARED_STATE.csv' in names:out['h2']=csv_rows('C/H2_SHARED_STATE.csv')[0]
        if 'CACHE_RECEIPTS.json' in names:out['cache_receipt']=json.loads(z.read('CACHE_RECEIPTS.json').decode('utf-8'))['C']
    return out

def lambda_map_from_rows(rows,task_hash):
    if rows is None:return None
    rr=sorted(rows,key=lambda r:int(r['task_index']))
    if len(rr)!=200:raise RuntimeError('CANONICAL_LAMBDA_ROWS_NOT_200')
    out=[]
    for i,r in enumerate(rr):
        if int(r['task_index'])!=i:raise RuntimeError('CANONICAL_LAMBDA_INDEX_GAP')
        if 'task_hash' in r and str(r['task_hash'])!=str(task_hash[i]):raise RuntimeError(f'CANONICAL_TASK_HASH_MISMATCH task={i}')
        out.append({b:float(r[b]) for b in BINS})
    return out

def aggregate_arm_metrics(task_files):
    sums={a:0.0 for a in ARMS}; n=0; hhs=[];tasks=[]
    for p in task_files:
        with np.load(p,allow_pickle=False) as z:
            m=len(z['hh']);n+=m;hhs.append(z['hh']);tasks.append(z['task'])
            for a in ARMS:sums[a]+=float(z['loss_'+a].sum())
    hh=np.concatenate(hhs) if hhs else np.array([],dtype=np.uint64); task=np.concatenate(tasks) if tasks else np.array([],dtype=np.int16)
    rows=[{'setting':a,'mean_nll':sums[a]/n if n else None,'events':n,'households':int(len(np.unique(hh))),'tasks':int(len(np.unique(task)))} for a in ARMS]
    return rows,hh,task

def household_aggregates(task_files):
    # Collect event arrays once, aggregate per household for exact event-weighted paired bootstrap.
    hhs=[]; losses={a:[] for a in ARMS}
    for p in task_files:
        with np.load(p,allow_pickle=False) as z:
            hhs.append(z['hh'])
            for a in ARMS:losses[a].append(z['loss_'+a])
    hh=np.concatenate(hhs); uniq,inv=np.unique(hh,return_inverse=True);H=len(uniq);cnt=np.bincount(inv,minlength=H).astype(np.float64)
    sums={}
    for a in ARMS:sums[a]=np.bincount(inv,weights=np.concatenate(losses[a]),minlength=H).astype(np.float64)
    return uniq,cnt,sums

def bootstrap_contrasts(task_files,contrasts,reps,seed,progress=None):
    uniq,cnt,sums=household_aggregates(task_files);H=len(uniq);K=len(contrasts);diff=np.empty((H,K),dtype=np.float64)
    for k,(left,right) in enumerate(contrasts):diff[:,k]=sums[left]-sums[right]
    rng=np.random.default_rng(seed);out=np.empty((reps,K),dtype=np.float64);t0=time.time();last=t0
    for r in range(reps):
        idx=rng.integers(0,H,size=H);weights=np.bincount(idx,minlength=H).astype(np.float64);den=float(weights@cnt);out[r]=(weights@diff)/den
        now=time.time()
        if progress and (now-last>=15 or r+1==reps):
            rate=(r+1)/max(now-t0,1e-9);eta=(reps-r-1)/rate if rate>0 else None;progress(f'BOOTSTRAP rep={r+1}/{reps} elapsed={now-t0:.0f}s ETA={(f"{eta:.0f}s" if eta is not None else "unknown")}');last=now
    return out
