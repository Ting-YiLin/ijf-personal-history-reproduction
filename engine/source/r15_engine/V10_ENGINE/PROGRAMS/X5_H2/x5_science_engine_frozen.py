from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import time
import zipfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EPS = 1e-15
DAY_US = 86400 * 1_000_000
LN2 = math.log(2.0)


def utcstamp():
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


def expand(s: str) -> Path:
    return Path(os.path.expandvars(s)).expanduser()


def sha256_file(p: Path, progress=None) -> str:
    h = hashlib.sha256(); total = p.stat().st_size; done = 0; last = 0; t0 = time.time()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(b); done += len(b)
            if progress and done - last >= 2 * 1024**3:
                progress(f'HASH {p.name}: {done/1024**3:.1f}/{total/1024**3:.1f} GiB elapsed={time.time()-t0:.0f}s')
                last = done
    return h.hexdigest()


def stable_u64(raw: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8, person=b'MRSPCZ01').digest(), 'little', signed=False)


def stable_hex(text: str) -> str:
    return hashlib.sha256(('MRSP_CZ_TASK|' + text).encode('utf-8')).hexdigest()[:24]


def parse_iso_us(raw: bytes | str) -> tuple[int, int]:
    if isinstance(raw, bytes):
        s = raw.decode('ascii', errors='strict').strip()
    else:
        s = raw.strip()
    if s.endswith(' UTC'):
        s = s[:-4]
    # Supports YYYY-MM-DD HH:MM:SS[.ffffff] and T separator.
    date_s, time_s = s.replace('T', ' ').split(' ', 1)
    y, m, d = map(int, date_s.split('-'))
    hhmmss = time_s.split('+',1)[0].split('Z',1)[0]
    parts = hhmmss.split(':')
    hh = int(parts[0]); mm = int(parts[1]); secpart = parts[2]
    if '.' in secpart:
        ss_s, frac = secpart.split('.',1)
        ss = int(ss_s); micro = int((frac + '000000')[:6])
    else:
        ss = int(secpart); micro = 0
    import datetime as _dt
    ordv = _dt.date(y,m,d).toordinal()
    us = ordv * DAY_US + (hh*3600 + mm*60 + ss) * 1_000_000 + micro
    return us, ordv


def week_index(day_ord: int, week1_ord: int) -> int:
    return ((day_ord - week1_ord) // 7) + 1


def coarse_bin(k: int) -> str:
    if k <= 2: return '0_2'
    if k <= 9: return '3_9'
    return '10_plus'


def normalize_counts(counts: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    s = float(x.sum())
    return x / s if s > 0 else np.full(len(x), 1.0/len(x), dtype=np.float64)


def b1_prob(personal: np.ndarray, market: np.ndarray, lam: float) -> np.ndarray:
    x = np.asarray(personal, dtype=np.float64) + float(lam) * np.asarray(market, dtype=np.float64)
    s = float(x.sum())
    if s <= 0:
        return np.full(len(x), 1.0/len(x), dtype=np.float64)
    p = x/s
    p = np.maximum(p, EPS); p /= p.sum()
    return p


def entropy_neg(p: np.ndarray) -> float:
    p = np.maximum(np.asarray(p, dtype=float), EPS)
    p /= p.sum()
    # Negative normalized entropy: larger is more certain.
    return -float(-(p*np.log(p)).sum()/math.log(len(p)))


@dataclass
class HHState:
    J: int
    raw: np.ndarray = field(init=False)
    d30: np.ndarray = field(init=False)
    d90: np.ndarray = field(init=False)
    d180: np.ndarray = field(init=False)
    decay_last_day: int | None = None
    last_ts: int | None = None
    recent56: deque = field(default_factory=deque)

    def __post_init__(self):
        self.raw = np.zeros(self.J, dtype=np.float64)
        self.d30 = np.zeros(self.J, dtype=np.float64)
        self.d90 = np.zeros(self.J, dtype=np.float64)
        self.d180 = np.zeros(self.J, dtype=np.float64)

    def decay_view(self, day: int, H: int) -> np.ndarray:
        arr = {30:self.d30,90:self.d90,180:self.d180}[H]
        if self.decay_last_day is None:
            return arr.copy()
        delta = max(0, day - self.decay_last_day)
        return arr * math.exp(-LN2 * delta / H)

    def advance_decay_inplace(self, day: int):
        if self.decay_last_day is not None:
            delta = max(0, day-self.decay_last_day)
            if delta:
                self.d30 *= math.exp(-LN2*delta/30.0)
                self.d90 *= math.exp(-LN2*delta/90.0)
                self.d180 *= math.exp(-LN2*delta/180.0)
        self.decay_last_day = day

    def own_windows(self, day: int) -> tuple[np.ndarray,np.ndarray]:
        while self.recent56 and day - self.recent56[0][0] > 56:
            self.recent56.popleft()
        cur=np.zeros(self.J,dtype=np.float64); lag=np.zeros(self.J,dtype=np.float64)
        for d,a in self.recent56:
            age=day-d
            if 1 <= age <= 28: cur[a]+=1.0
            elif 29 <= age <= 56: lag[a]+=1.0
        return cur,lag


class TaskState:
    def __init__(self,J:int):
        self.J=J
        self.global_cum=np.zeros(J,dtype=np.float64)
        self.current=np.zeros(J,dtype=np.float64)
        self.lagged=np.zeros(J,dtype=np.float64)
        self.daily={}
        self.last_advanced_day=None
        self.hh={}
        # each alt: [top1_t, top1_h, top2_t, top2_h]
        self.top2=[[None,None,None,None] for _ in range(J)]

    def get_hh(self,h:int)->HHState:
        x=self.hh.get(h)
        if x is None:
            x=HHState(self.J); self.hh[h]=x
        return x

    def advance_day(self, day:int):
        if self.last_advanced_day is None:
            self.last_advanced_day=day; return
        if day < self.last_advanced_day:
            raise RuntimeError('TASK_TIME_RUNS_BACKWARD')
        if day == self.last_advanced_day: return
        for d in range(self.last_advanced_day+1, day+1):
            b=self.daily.get(d-1)
            if b is not None: self.current += b
            b=self.daily.get(d-29)
            if b is not None:
                self.current -= b; self.lagged += b
            b=self.daily.get(d-57)
            if b is not None:
                self.lagged -= b; self.daily.pop(d-57,None)
        self.last_advanced_day=day

    def market_recency(self,h:int,t:int)->np.ndarray:
        out=np.zeros(self.J,dtype=np.float64)
        for a,(t1,h1,t2,h2) in enumerate(self.top2):
            tt = t1 if h1 is not None and h1 != h else t2
            if tt is not None:
                gap=max(0.0,(t-tt)/DAY_US)
                out[a]=math.exp(-min(gap,3650.0)/30.0)
        return out

    def score_features(self,h:int,t:int,day:int):
        self.advance_day(day)
        hs=self.get_hh(h)
        own_cur,own_lag=hs.own_windows(day)
        cum_counts=np.maximum(self.global_cum-hs.raw,0.0)+1.0
        cur_counts=np.maximum(self.current-own_cur,0.0)+1.0
        lag_counts=np.maximum(self.lagged-own_lag,0.0)+1.0
        mp_cum=normalize_counts(cum_counts)
        mp_cur=normalize_counts(cur_counts)
        mp_lag=normalize_counts(lag_counts)
        raw=hs.raw.copy(); k=int(round(float(raw.sum())))
        p30=hs.decay_view(day,30); p90=hs.decay_view(day,90); p180=hs.decay_view(day,180)
        gap=-1.0 if hs.last_ts is None else min((t-hs.last_ts)/DAY_US,3650.0)
        rec=self.market_recency(h,t)
        return {'raw':raw,'k':k,'p30':p30,'p90':p90,'p180':p180,
                'cum':mp_cum,'cur':mp_cur,'lag':mp_lag,'gap':gap,'market_rec':rec}

    def _update_top2(self,a:int,h:int,t:int):
        t1,h1,t2,h2=self.top2[a]
        if h1 == h:
            t1=t
        elif h2 == h:
            t2=t
            if t1 is None or t2>t1:
                t1,h1,t2,h2=t2,h2,t1,h1
        else:
            if t1 is None or t>=t1:
                t2,h2=t1,h1; t1,h1=t,h
            elif t2 is None or t>t2:
                t2,h2=t,h
        self.top2[a]=[t1,h1,t2,h2]

    def update_batch(self, events):
        # events tuples (h,t,day,a)
        for h,t,day,a in events:
            self.advance_day(day)
            hs=self.get_hh(h)
            hs.advance_decay_inplace(day)
            hs.raw[a]+=1.0; hs.d30[a]+=1.0; hs.d90[a]+=1.0; hs.d180[a]+=1.0
            hs.last_ts=t; hs.recent56.append((day,a))
            self.global_cum[a]+=1.0
            b=self.daily.get(day)
            if b is None:
                b=np.zeros(self.J,dtype=np.float64); self.daily[day]=b
            b[a]+=1.0
            self._update_top2(a,h,t)


def hgb_feature(feat, market_key: str) -> np.ndarray:
    raw=np.asarray(feat['raw'],dtype=np.float64); k=int(feat['k'])
    shares=raw/k if k else np.zeros_like(raw)
    return np.asarray([*feat[market_key], *np.log1p(raw), *shares, math.log1p(k), feat['gap'], *feat['market_rec']],dtype=np.float32)


def load_mapping(path:Path, expected_sha:str, J:int):
    got=sha256_file(path)
    if got.lower()!=expected_sha.lower():
        raise RuntimeError(f'MAPPING_HASH_MISMATCH {path} expected={expected_sha} got={got}')
    x=json.loads(path.read_text(encoding='utf-8'))
    if int(x.get('J'))!=J: raise RuntimeError(f'MAPPING_J_MISMATCH {path}')
    mapping=x.get('mapping') or []
    if len(mapping)!=200: raise RuntimeError(f'MAPPING_TASK_COUNT_MISMATCH {path} got={len(mapping)}')
    return x


def _arrsave(path:Path, **arrs):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrs)
    os.replace(tmp,path)


def build_x5_cache(zip_path:Path, mapping_json:dict, week1_ord:int, cache:Path, progress=print):
    prod={}
    task_hash=[]
    for ti,m in enumerate(mapping_json['mapping']):
        task_hash.append(stable_hex(str(m['task_group'])))
        alts=m['alternatives']
        if len(alts)!=6: raise RuntimeError('X5_MAPPING_NOT_J6')
        for ai,p in enumerate(alts):
            key=str(p).encode('utf-8')
            if key in prod: raise RuntimeError('X5_PRODUCT_IN_MULTIPLE_TASKS')
            prod[key]=(ti,ai)
    T=[];D=[];W=[];H=[];G=[];Y=[]; lines=0; kept=0; t0=time.time()
    with zipfile.ZipFile(zip_path) as z:
        names=[n for n in z.namelist() if Path(n).name.lower()=='purchases.csv']
        if len(names)!=1: raise RuntimeError('X5_PURCHASES_MEMBER_NOT_UNIQUE')
        with z.open(names[0]) as f:
            header=f.readline().decode('utf-8-sig').rstrip('\r\n').split(',')
            idx={n:i for i,n in enumerate(header)}
            need=['client_id','transaction_datetime','product_id']
            if any(n not in idx for n in need): raise RuntimeError('X5_SCHEMA_MISMATCH')
            maxidx=max(idx[n] for n in need)
            for line in f:
                lines+=1
                parts=line.rstrip(b'\r\n').split(b',', maxidx+1)
                if len(parts)<=maxidx: continue
                hit=prod.get(parts[idx['product_id']])
                if hit is None: continue
                t,day=parse_iso_us(parts[idx['transaction_datetime']])
                ti,ai=hit
                uid=parts[idx['client_id']]
                if not uid: continue
                T.append(t);D.append(day);W.append(week_index(day,week1_ord));H.append(stable_u64(uid));G.append(ti);Y.append(ai);kept+=1
                if kept%250000==0: progress(f'X5_CACHE kept={kept:,} scanned={lines:,} elapsed={time.time()-t0:.0f}s')
                if lines%10_000_000==0: progress(f'X5_SCAN rows={lines:,} kept={kept:,} elapsed={time.time()-t0:.0f}s')
    arrs={'t':np.asarray(T,dtype=np.int64),'day':np.asarray(D,dtype=np.int32),'week':np.asarray(W,dtype=np.int16),
          'hh':np.asarray(H,dtype=np.uint64),'task':np.asarray(G,dtype=np.int16),'y':np.asarray(Y,dtype=np.int8),
          'task_hash':np.asarray(task_hash,dtype='U24')}
    order=np.lexsort((arrs['t'],arrs['task']))
    for k in ['t','day','week','hh','task','y']: arrs[k]=arrs[k][order]
    _arrsave(cache,**arrs)
    return {'raw_rows_scanned':lines,'mapped_events':kept,'tasks':len(mapping_json['mapping']),'cache_sha256':sha256_file(cache)}


def build_rees_cache(raw_files, mapping_json:dict, week1_ord:int, cache:Path, progress=print):
    prod={}; task_hash=[]
    for ti,m in enumerate(mapping_json['mapping']):
        task_hash.append(stable_hex(str(m['task_group'])))
        cat=str(m['task_group']).encode('ascii')
        alts=m['alternatives']
        if len(alts)!=6: raise RuntimeError('REES_MAPPING_NOT_J6')
        for ai,p in enumerate(alts):
            key=str(p).encode('ascii')
            if key in prod: raise RuntimeError('REES_PRODUCT_IN_MULTIPLE_TASKS')
            prod[key]=(cat,ti,ai)
    T=[];D=[];W=[];H=[];G=[];Y=[]; lines=0; purch=0; kept=0;t0=time.time()
    for fi,fp in enumerate(raw_files,1):
        progress(f'REES_CACHE file={fi}/{len(raw_files)} {fp.name}')
        with gzip.open(fp,'rb') as f:
            header=f.readline().rstrip(b'\r\n').split(b',')
            expect=[b'event_time',b'event_type',b'product_id',b'category_id',b'category_code',b'brand',b'price',b'user_id',b'user_session']
            if header!=expect: raise RuntimeError(f'REES_SCHEMA_MISMATCH {fp.name}')
            for line in f:
                lines+=1
                parts=line.rstrip(b'\r\n').split(b',',8)
                if len(parts)<9 or parts[1]!=b'purchase':
                    if lines%25_000_000==0: progress(f'REES_SCAN rows={lines:,} purchase={purch:,} kept={kept:,} elapsed={time.time()-t0:.0f}s')
                    continue
                purch+=1
                hit=prod.get(parts[2])
                if hit is None: continue
                cat,ti,ai=hit
                if parts[3]!=cat: continue
                t,day=parse_iso_us(parts[0])
                uid=parts[7]
                if not uid: continue
                T.append(t);D.append(day);W.append(week_index(day,week1_ord));H.append(stable_u64(uid));G.append(ti);Y.append(ai);kept+=1
                if kept%250000==0: progress(f'REES_CACHE kept={kept:,} purchase={purch:,} scanned={lines:,} elapsed={time.time()-t0:.0f}s')
                if lines%25_000_000==0: progress(f'REES_SCAN rows={lines:,} purchase={purch:,} kept={kept:,} elapsed={time.time()-t0:.0f}s')
    arrs={'t':np.asarray(T,dtype=np.int64),'day':np.asarray(D,dtype=np.int32),'week':np.asarray(W,dtype=np.int16),
          'hh':np.asarray(H,dtype=np.uint64),'task':np.asarray(G,dtype=np.int16),'y':np.asarray(Y,dtype=np.int8),
          'task_hash':np.asarray(task_hash,dtype='U24')}
    order=np.lexsort((arrs['t'],arrs['task']))
    for k in ['t','day','week','hh','task','y']: arrs[k]=arrs[k][order]
    _arrsave(cache,**arrs)
    return {'raw_rows_scanned':lines,'purchase_rows_scanned':purch,'mapped_events':kept,'tasks':len(mapping_json['mapping']),'cache_sha256':sha256_file(cache)}


def load_cache(path:Path):
    z=np.load(path,allow_pickle=False)
    return {k:z[k] for k in z.files}


def task_slices(tasks:np.ndarray, ntasks:int):
    # cache sorted by task then timestamp
    left=np.searchsorted(tasks,np.arange(ntasks),side='left')
    right=np.searchsorted(tasks,np.arange(ntasks),side='right')
    return list(zip(left,right))


def tune_and_train(cache, cfg, dataset_label, progress=print):
    from sklearn.ensemble import HistGradientBoostingClassifier
    J=cfg['J']; ntasks=len(cache['task_hash']); grid=[float(x) for x in cfg['lambda_grid']]
    slices=task_slices(cache['task'],ntasks)
    lambda_maps=[]; tune_rows=[]; train_cum_chunks=[];train_cur_chunks=[];train_y=[]
    for ti,(lo,hi) in enumerate(slices):
        state=TaskState(J)
        scores={b:{lam:[0.0,0] for lam in grid} for b in ['0_2','3_9','10_plus']}
        tc=[];tr=[];ty=[]
        i=lo
        while i<hi:
            t=int(cache['t'][i]); j=i+1
            while j<hi and int(cache['t'][j])==t: j+=1
            batch=[]
            for ix in range(i,j):
                w=int(cache['week'][ix]); h=int(cache['hh'][ix]); day=int(cache['day'][ix]); y=int(cache['y'][ix])
                feat=state.score_features(h,t,day)
                if 9<=w<=10:
                    b=coarse_bin(feat['k']); k=float(feat['raw'].sum()); ry=float(feat['raw'][y]); my=float(feat['cum'][y])
                    for lam in grid:
                        py=max((ry+lam*my)/(k+lam),EPS)
                        scores[b][lam][0]+=math.log(py);scores[b][lam][1]+=1
                if 5<=w<=10:
                    tc.append(hgb_feature(feat,'cum'));tr.append(hgb_feature(feat,'cur'));ty.append(y)
                batch.append((h,t,day,y))
            state.update_batch(batch);i=j
        chosen={};present=[]
        for b in ['0_2','3_9','10_plus']:
            best=None;bestscore=-1e300
            for lam in grid:
                ss,n=scores[b][lam]
                if not n: continue
                val=ss/n
                if val>bestscore: bestscore=val;best=lam
            if best is not None: chosen[b]=float(best);present.append(float(best))
        fallback=float(statistics.median(present)) if present else float(cfg['lambda_fallback'])
        for b in ['0_2','3_9','10_plus']: chosen.setdefault(b,fallback)
        lambda_maps.append(chosen)
        tune_rows.append({'task_index':ti,'task_hash':str(cache['task_hash'][ti]),**chosen})
        if tc:
            train_cum_chunks.append(np.vstack(tc));train_cur_chunks.append(np.vstack(tr));train_y.extend(ty)
        if (ti+1)%25==0: progress(f'{dataset_label} TUNE task={ti+1}/{ntasks}')
    Xc=np.concatenate(train_cum_chunks,axis=0) if train_cum_chunks else np.empty((0,26),dtype=np.float32)
    Xr=np.concatenate(train_cur_chunks,axis=0) if train_cur_chunks else np.empty((0,26),dtype=np.float32)
    yy=np.asarray(train_y,dtype=np.int64)
    if not len(yy): raise RuntimeError(f'{dataset_label}_HGB_TRAIN_EMPTY')
    kw=cfg['hgb']
    def fit(X):
        m=HistGradientBoostingClassifier(learning_rate=float(kw['learning_rate']),max_iter=int(kw['max_iter']),
            max_leaf_nodes=int(kw['max_leaf_nodes']),min_samples_leaf=int(kw['min_samples_leaf']),
            l2_regularization=float(kw['l2_regularization']),early_stopping=bool(kw['early_stopping']),random_state=int(kw['random_state']))
        m.fit(X,yy);return m
    progress(f'{dataset_label} HGB fit rows={len(yy):,}')
    mc=fit(Xc); mr=fit(Xr)
    return lambda_maps,tune_rows,mc,mr,{'train_rows':int(len(yy)),'classes_cum':[int(x) for x in mc.classes_],'classes_current':[int(x) for x in mr.classes_]}

def aligned_proba(model,X,J):
    raw=model.predict_proba(X); out=np.full((len(raw),J),EPS,dtype=float)
    for col,cls in enumerate(model.classes_): out[:,int(cls)]=raw[:,col]
    out/=out.sum(axis=1,keepdims=True);return out


class MetricAgg:
    def __init__(self,bins=10):
        self.n=0;self.nll=0.0;self.correct=0;self.brier=0.0;self.bins=bins
        self.bc=np.zeros(bins,dtype=np.int64);self.bconf=np.zeros(bins);self.bcorr=np.zeros(bins)
    def add(self,p,y):
        p=np.maximum(np.asarray(p,dtype=float),EPS);p/=p.sum();self.n+=1
        self.nll+=-math.log(float(p[y]));pred=int(np.argmax(p));ok=int(pred==y);self.correct+=ok
        oh=np.zeros(len(p));oh[y]=1.0;self.brier+=float(((p-oh)**2).sum())
        conf=float(p.max());b=min(int(conf*self.bins),self.bins-1);self.bc[b]+=1;self.bconf[b]+=conf;self.bcorr[b]+=ok
    def result(self):
        if not self.n:return {'events':0,'mean_nll':None,'accuracy':None,'brier':None,'ece_10':None}
        ece=0.0
        for b in range(self.bins):
            if self.bc[b]:ece+=(self.bc[b]/self.n)*abs(self.bcorr[b]/self.bc[b]-self.bconf[b]/self.bc[b])
        return {'events':self.n,'mean_nll':self.nll/self.n,'accuracy':self.correct/self.n,'brier':self.brier/self.n,'ece_10':ece}


def score_dataset(cache,cfg,dataset_label,lambda_maps,hgb_cum,hgb_cur,progress=print):
    J=cfg['J'];ntasks=len(cache['task_hash']);slices=task_slices(cache['task'],ntasks)
    b1names=['B1_CUM_RAW_FIXED','B1_CURRENT_D28_RAW_FIXED','B1_LAGGED_D28_RAW_FIXED','B1_CURRENT_D28_T30_FIXED','B1_CURRENT_D28_T90_FIXED','B1_CURRENT_D28_T180_FIXED']
    names=b1names+['HGB_CUM','HGB_CURRENT_D28']
    agg={n:MetricAgg() for n in names};blockagg={b:{n:MetricAgg() for n in names} for b in ['A','B','C']}
    extagg={f'EXT_{i}':{n:MetricAgg() for n in names} for i in range(1,7)} if dataset_label=='Z' else {}
    rec={k:[] for k in ['hh','task','block','nll_cum','nll_cur','nll_lag','nll_t30','nll_t180','nll_hgb_cum','nll_hgb_cur','maxprob','negentropy','error']}
    task_block_nll=defaultdict(lambda: {'A':[0.0,0],'B':[0.0,0],'C':[0.0,0]})
    primary_events=0
    for ti,(lo,hi) in enumerate(slices):
        state=TaskState(J);i=lo;lmap=lambda_maps[ti]
        pending=[]; Xc=[]; Xr=[]
        while i<hi:
            t=int(cache['t'][i]);j=i+1
            while j<hi and int(cache['t'][j])==t:j+=1
            batch=[]
            for ix in range(i,j):
                h=int(cache['hh'][ix]);day=int(cache['day'][ix]);w=int(cache['week'][ix]);y=int(cache['y'][ix])
                f=state.score_features(h,t,day);batch.append((h,t,day,y))
                if not (11<=w<=28):continue
                b=coarse_bin(f['k']);lam=float(lmap[b])
                ps={
                  'B1_CUM_RAW_FIXED':b1_prob(f['raw'],f['cum'],lam),
                  'B1_CURRENT_D28_RAW_FIXED':b1_prob(f['raw'],f['cur'],lam),
                  'B1_LAGGED_D28_RAW_FIXED':b1_prob(f['raw'],f['lag'],lam),
                  'B1_CURRENT_D28_T30_FIXED':b1_prob(f['p30'],f['cur'],lam),
                  'B1_CURRENT_D28_T90_FIXED':b1_prob(f['p90'],f['cur'],lam),
                  'B1_CURRENT_D28_T180_FIXED':b1_prob(f['p180'],f['cur'],lam)}
                Xc.append(hgb_feature(f,'cum'));Xr.append(hgb_feature(f,'cur'))
                pending.append((h,w,y,ps))
            state.update_batch(batch);i=j
        if pending:
            pc=aligned_proba(hgb_cum,np.vstack(Xc),J);pr=aligned_proba(hgb_cur,np.vstack(Xr),J)
            for q,(h,w,y,ps) in enumerate(pending):
                ps['HGB_CUM']=pc[q];ps['HGB_CURRENT_D28']=pr[q]
                if 11<=w<=16:
                    primary_events+=1;block='A' if w<=12 else ('B' if w<=14 else 'C')
                    for n,pv in ps.items():agg[n].add(pv,y);blockagg[block][n].add(pv,y)
                    vals={n:-math.log(max(float(pv[y]),EPS)) for n,pv in ps.items()}
                    base=ps['B1_CURRENT_D28_RAW_FIXED'];maxp=float(base.max());err=int(np.argmax(base)!=y)
                    rec['hh'].append(h);rec['task'].append(ti);rec['block'].append({'A':0,'B':1,'C':2}[block]);
                    rec['nll_cum'].append(vals['B1_CUM_RAW_FIXED']);rec['nll_cur'].append(vals['B1_CURRENT_D28_RAW_FIXED']);rec['nll_lag'].append(vals['B1_LAGGED_D28_RAW_FIXED'])
                    rec['nll_t30'].append(vals['B1_CURRENT_D28_T30_FIXED']);rec['nll_t180'].append(vals['B1_CURRENT_D28_T180_FIXED'])
                    rec['nll_hgb_cum'].append(vals['HGB_CUM']);rec['nll_hgb_cur'].append(vals['HGB_CURRENT_D28'])
                    rec['maxprob'].append(maxp);rec['negentropy'].append(entropy_neg(base));rec['error'].append(err)
                    tb=task_block_nll[ti][block];tb[0]+=vals['B1_CURRENT_D28_T180_FIXED'];tb[1]+=1
                elif dataset_label=='Z' and 17<=w<=28:
                    ex=f'EXT_{(w-17)//2+1}'
                    for n,pv in ps.items():extagg[ex][n].add(pv,y)
        if (ti+1)%25==0:progress(f'{dataset_label} SCORE task={ti+1}/{ntasks} primary_events={primary_events:,}')
    arr={k:np.asarray(v,dtype=(np.uint64 if k=='hh' else (np.int16 if k=='task' else (np.int8 if k in ['block','error'] else np.float64)))) for k,v in rec.items()}
    metrics={n:agg[n].result() for n in names}
    blocks={b:{n:blockagg[b][n].result() for n in names} for b in blockagg}
    extensions={e:{n:extagg[e][n].result() for n in names} for e in extagg}
    return metrics,blocks,extensions,arr,task_block_nll

def risk_curve(score,error,grid):
    score=np.asarray(score,dtype=float);error=np.asarray(error,dtype=float);n=len(score)
    order=np.argsort(-score,kind='mergesort');e=error[order]
    rows=[]
    for c in grid:
        k=max(1,min(n,int(round(c*n))))
        risk=float(e[:k].mean());rows.append({'target_coverage':float(c),'accepted_n':k,'actual_coverage':k/n,'selective_accuracy':1-risk,'selective_risk':risk,'threshold':float(score[order[k-1]])})
    x=np.asarray([r['actual_coverage'] for r in rows]); y=np.asarray([r['selective_risk'] for r in rows])
    aurc=float(np.trapezoid(y,x)/(x[-1]-x[0])) if len(x)>1 and x[-1]>x[0] else float(y.mean())
    random_risk=float(error.mean());delta=aurc-random_risk
    return rows,aurc,random_risk,delta


def _group_index(hh):
    uniq,inv=np.unique(hh,return_inverse=True);return uniq,inv


def cluster_bootstrap_multi(values,hh,reps,seed):
    values=np.asarray(values,dtype=float)
    if values.ndim==1: values=values[:,None]
    _,inv=_group_index(hh);H=int(inv.max()+1) if len(inv) else 0;K=values.shape[1]
    sums=np.zeros((H,K),dtype=np.float64)
    for k in range(K): sums[:,k]=np.bincount(inv,weights=values[:,k],minlength=H)
    cnt=np.bincount(inv,minlength=H).astype(float)
    rng=np.random.default_rng(seed);out=np.empty((reps,K),dtype=np.float64)
    for r in range(reps):
        idx=rng.integers(0,H,size=H);den=cnt[idx].sum();out[r]=sums[idx].sum(axis=0)/den
    return out

def cluster_bootstrap_mean(value,hh,reps,seed):
    value=np.asarray(value,dtype=float);_,inv=_group_index(hh);H=int(inv.max()+1) if len(inv) else 0
    sums=np.bincount(inv,weights=value,minlength=H);cnt=np.bincount(inv,minlength=H).astype(float)
    rng=np.random.default_rng(seed);out=np.empty(reps)
    for r in range(reps):
        idx=rng.integers(0,H,size=H);out[r]=sums[idx].sum()/cnt[idx].sum()
    return out


def cluster_bootstrap_aurc(score,error,hh,grid,reps,seed):
    # Bootstrap uses score thresholds frozen from the observed sample. This preserves the selection rule
    # while allowing cluster multiplicities to vary without re-optimizing any threshold on outcomes.
    score=np.asarray(score,float);err=np.asarray(error,float);_,inv=_group_index(hh);H=int(inv.max()+1)
    curve,aurc,rr,delta=risk_curve(score,err,grid)
    thresholds=np.asarray([r['threshold'] for r in curve]);
    # Household aggregates at each frozen threshold.
    ac=np.zeros((H,len(grid)),dtype=np.float64);ae=np.zeros_like(ac)
    for q,th in enumerate(thresholds):
        m=score>=th
        ac[:,q]=np.bincount(inv[m],minlength=H)
        ae[:,q]=np.bincount(inv[m],weights=err[m],minlength=H)
    totalc=np.bincount(inv,minlength=H).astype(float);totale=np.bincount(inv,weights=err,minlength=H)
    x=np.asarray(grid,dtype=float);rng=np.random.default_rng(seed);out=np.empty(reps)
    for r in range(reps):
        idx=rng.integers(0,H,size=H)
        counts=ac[idx].sum(axis=0);errs=ae[idx].sum(axis=0);risks=np.divide(errs,counts,out=np.full_like(errs,np.nan),where=counts>0)
        a=float(np.trapezoid(risks,x)/(x[-1]-x[0]))
        rand=float(totale[idx].sum()/totalc[idx].sum());out[r]=a-rand
    return curve,aurc,rr,delta,out


def rankdata(a):
    a=np.asarray(a,float);order=np.argsort(a,kind='mergesort');r=np.empty(len(a),float);i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[order[j]]==a[order[i]]:j+=1
        rank=(i+j-1)/2+1;r[order[i:j]]=rank;i=j
    return r


def spearman(a,b):
    if len(a)<2:return float('nan')
    x=rankdata(a);y=rankdata(b);sx=x.std();sy=y.std()
    return float(np.corrcoef(x,y)[0,1]) if sx>0 and sy>0 else float('nan')


def h5_stat(task_block_nll,min_each=20):
    rows=[]
    for ti,d in task_block_nll.items():
        if all(d[b][1]>=min_each for b in ['A','B','C']):
            rows.append((ti,*[d[b][0]/d[b][1] for b in ['A','B','C']],*[d[b][1] for b in ['A','B','C']]))
    if len(rows)<2:return rows,float('nan'),[]
    vals=np.asarray([[r[1],r[2],r[3]] for r in rows])
    pairs=[spearman(vals[:,0],vals[:,1]),spearman(vals[:,0],vals[:,2]),spearman(vals[:,1],vals[:,2])]
    finite=[q for q in pairs if np.isfinite(q)]
    return rows,(float(np.mean(finite)) if finite else float('nan')),pairs


def h5_bootstrap(rows,reps,seed):
    if not rows:return np.full(reps,np.nan)
    vals=np.asarray([[r[1],r[2],r[3]] for r in rows]);G=len(vals);rng=np.random.default_rng(seed);out=np.empty(reps)
    for r in range(reps):
        ix=rng.integers(0,G,size=G);v=vals[ix]
        q=[spearman(v[:,0],v[:,1]),spearman(v[:,0],v[:,2]),spearman(v[:,1],v[:,2])]
        finite=[v for v in q if np.isfinite(v)];out[r]=(float(np.mean(finite)) if finite else np.nan)
    return out


def ci(arr):
    a=np.asarray(arr,float);a=a[np.isfinite(a)]
    if not len(a):return [None,None]
    return [float(np.quantile(a,.025)),float(np.quantile(a,.975))]


def write_csv(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        path.write_text('',encoding='utf-8');return
    if fields is None:fields=list(rows[0].keys())
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

