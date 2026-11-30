from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import statistics
import struct
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EPS=1e-15
DAY_US=86400*1_000_000
REC_STRUCT=struct.Struct('<qIQQQ')  # t_us, day_ord, user_id, category_id, product_id
VIEW_STRUCT=struct.Struct('<IQQI')   # day_ord, category_id, product_id, view_count
PURCHASE_DTYPE=np.dtype([('t','<i8'),('day','<u4'),('uid','<u8'),('cid','<u8'),('pid','<u8')],align=False)


def utcstamp():
    return time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())


def expand(s:str)->Path:
    return Path(os.path.expandvars(s)).expanduser()


def sha256_file(p:Path, progress=None)->str:
    h=hashlib.sha256(); total=p.stat().st_size; done=0; last=0; t0=time.time()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):
            h.update(b); done+=len(b)
            if progress and done-last>=2*1024**3:
                progress(f'HASH {p.name}: {done/1024**3:.1f}/{total/1024**3:.1f} GiB elapsed={time.time()-t0:.0f}s')
                last=done
    return h.hexdigest()


def stable_u64(raw:bytes, person=b'MRSPRT01')->int:
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8,person=person).digest(),'little',signed=False)


def stable_order(seed:str,*parts)->str:
    return hashlib.sha256('|'.join([seed,*map(str,parts)]).encode('utf-8')).hexdigest()


def parse_iso_us(raw:bytes)->tuple[int,int]:
    s=raw.decode('ascii',errors='strict').strip()
    if s.endswith(' UTC'): s=s[:-4]
    date_s,time_s=s.replace('T',' ').split(' ',1)
    y,m,d=map(int,date_s.split('-'))
    hhmmss=time_s.split('+',1)[0].split('Z',1)[0]
    hh,mm,secpart=hhmmss.split(':')
    if '.' in secpart:
        ss_s,frac=secpart.split('.',1); ss=int(ss_s); micro=int((frac+'000000')[:6])
    else:
        ss=int(secpart); micro=0
    ordv=dt.date(y,m,d).toordinal()
    us=ordv*DAY_US+(int(hh)*3600+int(mm)*60+ss)*1_000_000+micro
    return us,ordv


def coarse_bin(k:int)->str:
    if k<=2:return '0_2'
    if k<=9:return '3_9'
    return '10_plus'


def normalize(x):
    a=np.maximum(np.asarray(x,dtype=float),0.0); s=float(a.sum())
    return a/s if s>0 else np.full(len(a),1/len(a),dtype=float)


def b1_prob(personal,market,lam):
    x=np.asarray(personal,dtype=float)+float(lam)*np.asarray(market,dtype=float); s=float(x.sum())
    if s<=0:return np.full(len(x),1/len(x),dtype=float)
    p=np.maximum(x/s,EPS);p/=p.sum();return p


def make_blocks():
    out=[]
    # January development blocks fixed by apparatus lineage.
    s=dt.date(2020,1,1)
    for i in range(4):
        a=s+dt.timedelta(days=7*i); b=a+dt.timedelta(days=6)
        out.append({'id':f'J{i+1}','scope':'DEV','start':a,'end':b})
    # Formal prequential blocks Feb 1 through Apr 30.
    a=dt.date(2020,2,1); k=1; end=dt.date(2020,4,30)
    while a<=end:
        b=min(a+dt.timedelta(days=6),end)
        out.append({'id':f'F{k:02d}','scope':'FORMAL','start':a,'end':b})
        a=b+dt.timedelta(days=1);k+=1
    for q in out:
        q['selector_start']=q['start']-dt.timedelta(days=28)
        q['selector_end']=q['start']-dt.timedelta(days=1)
    return out


def date_to_block(blocks):
    d={}
    for bi,b in enumerate(blocks):
        x=b['start']
        while x<=b['end']:
            d[x.toordinal()]=bi;x+=dt.timedelta(days=1)
    return d


@dataclass
class ViewProdState:
    daily: deque = field(default_factory=deque)  # (day_ord,count)

    def add_day(self,day,count):
        while self.daily and self.daily[0][0] < day-27:
            self.daily.popleft()
        self.daily.append((day,count))

    def eligible(self,origin_day,min_views,min_days_half):
        lo=origin_day-28; mid=origin_day-14; hi=origin_day-1
        while self.daily and self.daily[0][0] < lo:
            self.daily.popleft()
        total=0; old=0; new=0
        for d,c in self.daily:
            if d<lo or d>hi:continue
            total+=c
            if d<mid: old+=1
            else:new+=1
        return total>=min_views and old>=min_days_half and new>=min_days_half


def build_mappings_and_purchase_cache(raw_files,cfg,cache_bin,binding_json,progress=print):
    """One raw pass, robust to within-file row ordering.

    Views are aggregated to product-day counts within each monthly file, then projected into
    the frozen selector windows. Purchases are cached and deterministically sorted by exact
    timestamp before any predictive scoring.
    """
    blocks=make_blocks();selector=cfg['selector'];seed=selector['seed'];J=int(selector['J'])
    # A calendar day belongs to at most four rolling 28-day selector windows.
    date_windows=defaultdict(list)
    for bi,b in enumerate(blocks):
        x=b['selector_start'];off=0
        while x<=b['selector_end']:
            date_windows[x.toordinal()].append((bi,off));x+=dt.timedelta(days=1);off+=1
    tmp_purchase=cache_bin.with_suffix('.unsorted.tmp')
    tmp_view=cache_bin.with_suffix('.views.tmp')
    cache_bin.parent.mkdir(parents=True,exist_ok=True)
    raw_rows=views=purchases=0;t0=time.time()
    with tmp_purchase.open('wb',buffering=16*1024*1024) as pout, tmp_view.open('wb',buffering=16*1024*1024) as vout:
        for fi,fp in enumerate(raw_files,1):
            progress(f'RAW_SCAN file={fi}/{len(raw_files)} {fp.name}')
            month_views=defaultdict(int)
            with gzip.open(fp,'rb') as f:
                header=f.readline().rstrip(b'\r\n').split(b',')
                expect=[b'event_time',b'event_type',b'product_id',b'category_id',b'category_code',b'brand',b'price',b'user_id',b'user_session']
                if header!=expect:raise RuntimeError(f'REES_SCHEMA_MISMATCH {fp.name}')
                for line in f:
                    raw_rows+=1;parts=line.rstrip(b'\r\n').split(b',',8)
                    if len(parts)<9:continue
                    et=parts[1]
                    if et not in (b'view',b'purchase'):continue
                    try:t,day=parse_iso_us(parts[0]);cid=int(parts[3]);pid=int(parts[2])
                    except Exception:continue
                    if et==b'view':
                        month_views[(day,cid,pid)]+=1;views+=1
                    else:
                        try:uid=int(parts[7])
                        except Exception:continue
                        pout.write(REC_STRUCT.pack(t,day,uid,cid,pid));purchases+=1
                    if raw_rows%25_000_000==0:
                        progress(f'RAW_SCAN rows={raw_rows:,} views={views:,} purchases={purchases:,} month_view_keys={len(month_views):,} elapsed={time.time()-t0:.0f}s')
            for (day,cid,pid),cnt in month_views.items():
                vout.write(VIEW_STRUCT.pack(day,cid,pid,cnt))
            progress(f'VIEW_MONTH_AGG {fp.name} keys={len(month_views):,}')
            del month_views
    # Project product-day view aggregates into each frozen block selector window.
    block_stats=[{} for _ in blocks]  # key -> [total_views, 28-bit active-day mask]
    with tmp_view.open('rb',buffering=16*1024*1024) as f:
        while True:
            b=f.read(VIEW_STRUCT.size)
            if not b:break
            if len(b)!=VIEW_STRUCT.size:raise RuntimeError('TRUNCATED_VIEW_AGG_CACHE')
            day,cid,pid,cnt=VIEW_STRUCT.unpack(b)
            for bi,off in date_windows.get(day,[]):
                key=(cid,pid);x=block_stats[bi].get(key)
                if x is None:block_stats[bi][key]=[cnt,1<<off]
                else:x[0]+=cnt;x[1]|=1<<off
    mappings=[]
    for bi,b in enumerate(blocks):
        by_cat=defaultdict(list)
        for (cid,pid),(cnt,mask) in block_stats[bi].items():
            old=(mask & ((1<<14)-1)).bit_count();new=(mask>>14).bit_count()
            if cnt>=int(selector['min_views']) and old>=int(selector['min_active_days_each_14d']) and new>=int(selector['min_active_days_each_14d']):
                by_cat[cid].append(pid)
        cats=[c for c,v in by_cat.items() if len(v)>=J]
        cats=sorted(cats,key=lambda c:stable_order(seed,b['id'],'CAT',c))[:int(selector['max_categories_per_block'])]
        mp={}
        for cid in cats:
            pids=sorted(by_cat[cid],key=lambda p:stable_order(seed,b['id'],'ALT',cid,p))[:J]
            mp[str(cid)]=[int(p) for p in pids]
        mappings.append(mp);progress(f'MAPPING_FROZEN {b["id"]} categories={len(mp)}')
    del block_stats
    # Sort all purchases by exact timestamp. 6.85M rows is bounded and fits the host memory budget.
    if tmp_purchase.stat().st_size%PURCHASE_DTYPE.itemsize:raise RuntimeError('UNSORTED_PURCHASE_CACHE_SIZE_MISMATCH')
    arr=np.fromfile(tmp_purchase,dtype=PURCHASE_DTYPE)
    progress(f'PURCHASE_SORT_START rows={len(arr):,}')
    order=np.argsort(arr['t'],kind='stable')
    arr[order].tofile(cache_bin)
    del order,arr
    tmp_purchase.unlink(missing_ok=True);tmp_view.unlink(missing_ok=True)
    binding={'selector':selector,'blocks':[]}
    for b,m in zip(blocks,mappings):
        raw=json.dumps(m,sort_keys=True,separators=(',',':')).encode('utf-8')
        binding['blocks'].append({'id':b['id'],'scope':b['scope'],'start':str(b['start']),'end':str(b['end']),'selector_start':str(b['selector_start']),'selector_end':str(b['selector_end']),'categories':len(m),'mapping_sha256':hashlib.sha256(raw).hexdigest(),'mapping':m})
    binding_json.parent.mkdir(parents=True,exist_ok=True);binding_json.write_text(json.dumps(binding,separators=(',',':')),encoding='utf-8')
    return {'raw_rows':raw_rows,'view_rows':views,'purchase_rows':purchases,'purchase_cache_sha256':sha256_file(cache_bin),'binding_sha256':sha256_file(binding_json),'blocks':len(blocks)}


@dataclass
class ProductState:
    cum:int=0
    daily:dict=field(default_factory=dict)
    current:int=0
    lagged:int=0
    last_day:int|None=None
    top1_t:int|None=None
    top1_u:int|None=None
    top2_t:int|None=None
    top2_u:int|None=None

    def advance(self,day):
        if self.last_day is None:self.last_day=day;return
        if day<self.last_day:raise RuntimeError('PURCHASE_TIME_RUNS_BACKWARD')
        if day==self.last_day:return
        for d in range(self.last_day+1,day+1):
            self.current+=self.daily.get(d-1,0)
            x=self.daily.get(d-29,0);self.current-=x;self.lagged+=x
            x=self.daily.get(d-57,0);self.lagged-=x;self.daily.pop(d-57,None)
        self.last_day=day

    def recency(self,uid,t):
        tt=self.top1_t if self.top1_u is not None and self.top1_u!=uid else self.top2_t
        if tt is None:return 0.0
        gap=max(0.0,(t-tt)/DAY_US)
        return math.exp(-min(gap,3650.0)/30.0)

    def update(self,uid,t,day):
        self.advance(day);self.cum+=1;self.daily[day]=self.daily.get(day,0)+1
        if self.top1_u==uid:self.top1_t=t
        elif self.top2_u==uid:
            self.top2_t=t
            if self.top1_t is None or self.top2_t>self.top1_t:
                self.top1_t,self.top1_u,self.top2_t,self.top2_u=self.top2_t,self.top2_u,self.top1_t,self.top1_u
        elif self.top1_t is None or t>=self.top1_t:
            self.top2_t,self.top2_u=self.top1_t,self.top1_u;self.top1_t,self.top1_u=t,uid
        elif self.top2_t is None or t>self.top2_t:
            self.top2_t,self.top2_u=t,uid


@dataclass
class UserProdState:
    raw:int=0
    recent:deque=field(default_factory=deque)
    def window_counts(self,day):
        while self.recent and day-self.recent[0]>56:self.recent.popleft()
        cur=lag=0
        for d in self.recent:
            a=day-d
            if 1<=a<=28:cur+=1
            elif 29<=a<=56:lag+=1
        return cur,lag
    def update(self,day):
        self.raw+=1;self.recent.append(day)


def load_binding(path:Path):
    x=json.loads(path.read_text(encoding='utf-8'));blocks=[]
    for b in x['blocks']:
        mp={int(cid):[int(p) for p in pids] for cid,pids in b['mapping'].items()}
        alt={cid:{pid:i for i,pid in enumerate(pids)} for cid,pids in mp.items()}
        blocks.append({**{k:v for k,v in b.items() if k!='mapping'},'mapping':mp,'alt':alt})
    return blocks


def mapping_union(blocks):
    pairs=set();cats=set()
    for b in blocks:
        for cid,pids in b['mapping'].items():
            cats.add(cid)
            for p in pids:pairs.add((cid,p))
    return pairs,cats


def market_and_personal_features(choice,uid,t,day,pstates,ustates,user_cat_last):
    raw=[];cum=[];cur=[];lag=[];rec=[]
    for cid,pid in choice:
        ps=pstates.get((cid,pid))
        if ps is None:ps=ProductState();pstates[(cid,pid)]=ps
        ps.advance(day)
        us=ustates.get((uid,cid,pid));own_raw=0;own_cur=0;own_lag=0
        if us is not None:
            own_raw=us.raw;own_cur,own_lag=us.window_counts(day)
        raw.append(own_raw)
        cum.append(max(ps.cum-own_raw,0)+1)
        cur.append(max(ps.current-own_cur,0)+1)
        lag.append(max(ps.lagged-own_lag,0)+1)
        rec.append(ps.recency(uid,t))
    raw=np.asarray(raw,dtype=float);k=int(raw.sum())
    gap=-1.0
    lt=user_cat_last.get((uid,choice[0][0]))
    if lt is not None:gap=min(max((t-lt)/DAY_US,0.0),3650.0)
    return {'raw':raw,'k':k,'cum':normalize(cum),'cur':normalize(cur),'lag':normalize(lag),'gap':gap,'rec':np.asarray(rec,dtype=float)}


def alt_feature(feat,market_key,j):
    k=max(int(feat['k']),0);share=(feat['raw'][j]/k if k else 0.0)
    return np.asarray([feat[market_key][j],math.log1p(feat['raw'][j]),share,math.log1p(k),feat['gap'],feat['rec'][j]],dtype=np.float32)


def tune_lambdas(tune_stats,grid,fallback):
    chosen={};present=[]
    for b in ['0_2','3_9','10_plus']:
        best=None;bestscore=-1e300
        for lam in grid:
            ss,n=tune_stats[b][lam]
            if n:
                v=ss/n
                if v>bestscore:bestscore=v;best=float(lam)
        if best is not None:chosen[b]=best;present.append(best)
    fb=float(statistics.median(present)) if present else float(fallback)
    for b in ['0_2','3_9','10_plus']:chosen.setdefault(b,fb)
    return chosen


def fit_hgb(Xc,Xr,y,cfg):
    from sklearn.ensemble import HistGradientBoostingClassifier
    kw=cfg['hgb']
    def fit(X):
        m=HistGradientBoostingClassifier(learning_rate=float(kw['learning_rate']),max_iter=int(kw['max_iter']),max_leaf_nodes=int(kw['max_leaf_nodes']),min_samples_leaf=int(kw['min_samples_leaf']),l2_regularization=float(kw['l2_regularization']),early_stopping=bool(kw['early_stopping']),random_state=int(kw['random_state']))
        m.fit(X,y);return m
    return fit(Xc),fit(Xr)


def hgb_choice_prob(model,X6):
    q=model.predict_proba(X6)
    if q.shape[1]==1:
        score=np.full(len(X6),0.5)
    else:
        cls=list(model.classes_);col=cls.index(1) if 1 in cls else -1;score=q[:,col]
    score=np.maximum(np.asarray(score,dtype=float),EPS);return score/score.sum()


def risk_curve(score,error,grid):
    score=np.asarray(score,float);error=np.asarray(error,float);n=len(score);order=np.argsort(-score,kind='mergesort');e=error[order];rows=[]
    for c in grid:
        k=max(1,min(n,int(round(float(c)*n))));risk=float(e[:k].mean())
        rows.append({'target_coverage':float(c),'accepted_n':k,'actual_coverage':k/n,'selective_accuracy':1-risk,'selective_risk':risk,'threshold':float(score[order[k-1]])})
    x=np.asarray([r['actual_coverage'] for r in rows]);y=np.asarray([r['selective_risk'] for r in rows])
    aurc=float(np.trapezoid(y,x)/(x[-1]-x[0]));rr=float(error.mean());return rows,aurc,rr,aurc-rr


def group_index(hh):return np.unique(hh,return_inverse=True)


def cluster_bootstrap_multi(values,hh,reps,seed):
    v=np.asarray(values,float);v=v[:,None] if v.ndim==1 else v;_,inv=group_index(hh);H=int(inv.max()+1);K=v.shape[1]
    sums=np.zeros((H,K));cnt=np.bincount(inv,minlength=H).astype(float)
    for k in range(K):sums[:,k]=np.bincount(inv,weights=v[:,k],minlength=H)
    rng=np.random.default_rng(seed);out=np.empty((reps,K))
    for r in range(reps):
        ix=rng.integers(0,H,size=H);out[r]=sums[ix].sum(axis=0)/cnt[ix].sum()
    return out


def cluster_bootstrap_aurc(score,error,hh,grid,reps,seed):
    score=np.asarray(score,float);err=np.asarray(error,float);_,inv=group_index(hh);H=int(inv.max()+1)
    curve,aurc,rr,delta=risk_curve(score,err,grid);ths=np.asarray([r['threshold'] for r in curve]);x=np.asarray(grid,float)
    ac=np.zeros((H,len(grid)));ae=np.zeros_like(ac)
    for q,th in enumerate(ths):
        m=score>=th;ac[:,q]=np.bincount(inv[m],minlength=H);ae[:,q]=np.bincount(inv[m],weights=err[m],minlength=H)
    tc=np.bincount(inv,minlength=H).astype(float);te=np.bincount(inv,weights=err,minlength=H)
    rng=np.random.default_rng(seed);out=np.empty(reps)
    for r in range(reps):
        ix=rng.integers(0,H,size=H);counts=ac[ix].sum(axis=0);errs=ae[ix].sum(axis=0);risks=np.divide(errs,counts,out=np.full_like(errs,np.nan),where=counts>0)
        out[r]=float(np.trapezoid(risks,x)/(x[-1]-x[0]))-float(te[ix].sum()/tc[ix].sum())
    return curve,aurc,rr,delta,out


def ci(a):
    x=np.asarray(a,float);x=x[np.isfinite(x)]
    return [float(np.quantile(x,.025)),float(np.quantile(x,.975))] if len(x) else [None,None]


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:path.write_text('',encoding='utf-8');return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)


def score_transport(cache_bin,binding_path,cfg,progress=print):
    blocks=load_binding(binding_path);pairs,categories=mapping_union(blocks)
    block_by_day={}
    for bi,b in enumerate(blocks):
        s=dt.date.fromisoformat(b['start']);e=dt.date.fromisoformat(b['end']);x=s
        while x<=e:block_by_day[x.toordinal()]=bi;x+=dt.timedelta(days=1)
    pstates={};ustates={};user_cat_last={}
    grid=[float(x) for x in cfg['lambda_grid']]
    tune_stats={b:{lam:[0.0,0] for lam in grid} for b in ['0_2','3_9','10_plus']}
    Xc=[];Xr=[];Y=[]
    FXc=[];FXr=[];FY=[]
    lmap=None;hgb_c=None;hgb_r=None
    evidence={k:[] for k in ['hh','cat','month','block','nll_cum','nll_cur','nll_lag','nll_hgb_cum','nll_hgb_cur','maxprob','error']}
    formal_counts=defaultdict(int);dev_events=0;formal_events=0

    size=cache_bin.stat().st_size
    if size%REC_STRUCT.size:raise RuntimeError('PURCHASE_CACHE_RECORD_SIZE_MISMATCH')
    n=size//REC_STRUCT.size
    progress(f'PURCHASE_SCORE_SCAN rows={n:,} selected_pairs={len(pairs):,} categories={len(categories):,}')

    def finalize_models():
        nonlocal lmap,hgb_c,hgb_r
        if lmap is not None:return
        lmap=tune_lambdas(tune_stats,grid,cfg['lambda_fallback'])
        if not Y:raise RuntimeError('JANUARY_HGB_TRAIN_EMPTY')
        progress(f'JANUARY_TUNE_PASS lambda={lmap} hgb_long_rows={len(Y):,}')
        hgb_c,hgb_r=fit_hgb(np.vstack(Xc),np.vstack(Xr),np.asarray(Y,dtype=np.int8),cfg)
        progress('JANUARY_HGB_FIT_PASS')

    with cache_bin.open('rb',buffering=16*1024*1024) as f:
        pending=[];current_t=None;seen=0
        def flush(batch):
            nonlocal dev_events,formal_events
            if not batch:return
            t=batch[0][0];day=batch[0][1]
            bi=block_by_day.get(day);b=blocks[bi] if bi is not None else None
            if b and b['scope']=='FORMAL' and lmap is None:finalize_models()
            # score all qualifying outcome events before any purchase state update
            for _t,_day,uid,cid,pid in batch:
                if b is None:continue
                amap=b['alt'].get(cid)
                if amap is None or pid not in amap:continue
                pids=b['mapping'][cid];choice=[(cid,p) for p in pids];y=amap[pid]
                feat=market_and_personal_features(choice,uid,t,day,pstates,ustates,user_cat_last)
                if b['scope']=='DEV':
                    dev_events+=1;bb=coarse_bin(feat['k']);k=float(feat['raw'].sum());ry=float(feat['raw'][y]);my=float(feat['cum'][y])
                    for lam in grid:
                        py=max((ry+lam*my)/(k+lam),EPS);tune_stats[bb][lam][0]+=math.log(py);tune_stats[bb][lam][1]+=1
                    # long-format, permutation-safe HGB training
                    for j in range(6):
                        Xc.append(alt_feature(feat,'cum',j));Xr.append(alt_feature(feat,'cur',j));Y.append(1 if j==y else 0)
                else:
                    formal_events+=1;formal_counts[b['id']]+=1;bb=coarse_bin(feat['k']);lam=float(lmap[bb])
                    pcum=b1_prob(feat['raw'],feat['cum'],lam);pcur=b1_prob(feat['raw'],feat['cur'],lam);plag=b1_prob(feat['raw'],feat['lag'],lam)
                    FXc.append(np.vstack([alt_feature(feat,'cum',j) for j in range(6)]));FXr.append(np.vstack([alt_feature(feat,'cur',j) for j in range(6)]));FY.append(y)
                    evidence['hh'].append(stable_u64(str(uid).encode(),person=b'MRSPUSR1'))
                    evidence['cat'].append(stable_u64(str(cid).encode(),person=b'MRSPCAT1'))
                    evidence['month'].append(dt.date.fromordinal(day).month);evidence['block'].append(bi)
                    evidence['nll_cum'].append(-math.log(max(float(pcum[y]),EPS)));evidence['nll_cur'].append(-math.log(max(float(pcur[y]),EPS)))
                    evidence['nll_lag'].append(-math.log(max(float(plag[y]),EPS)))
                    evidence['maxprob'].append(float(pcur.max()));evidence['error'].append(int(np.argmax(pcur)!=y))
            # update all selected-union product histories after scoring equal timestamp batch
            for _t,_day,uid,cid,pid in batch:
                if cid in categories:user_cat_last[(uid,cid)]=t
                key=(cid,pid)
                if key not in pairs:continue
                ps=pstates.get(key)
                if ps is None:ps=ProductState();pstates[key]=ps
                ps.update(uid,t,day)
                uk=(uid,cid,pid);us=ustates.get(uk)
                if us is None:us=UserProdState();ustates[uk]=us
                us.update(day)
        while True:
            b=f.read(REC_STRUCT.size)
            if not b:break
            if len(b)!=REC_STRUCT.size:raise RuntimeError('TRUNCATED_PURCHASE_CACHE')
            t,day,uid,cid,pid=REC_STRUCT.unpack(b);seen+=1
            if current_t is None:current_t=t
            if t!=current_t:
                flush(pending);pending=[];current_t=t
            # Keep all purchases in selected categories for user-category gap, plus selected pair histories.
            if cid in categories or (cid,pid) in pairs:pending.append((t,day,uid,cid,pid))
            if seen%1_000_000==0:progress(f'PURCHASE_SCORE progress={seen:,}/{n:,} dev={dev_events:,} formal={formal_events:,}')
        flush(pending)
    if lmap is None:finalize_models()
    if not formal_events:raise RuntimeError('FORMAL_EVAL_EMPTY')
    # Batch HGB scoring for the complete formal set (far faster than per-event estimator calls).
    progress(f'HGB_FORMAL_BATCH_SCORE_START events={formal_events:,}')
    AXc=np.vstack(FXc);AXr=np.vstack(FXr);yy=np.asarray(FY,dtype=np.int8)
    def positive_score(model,X):
        q=model.predict_proba(X);cls=list(model.classes_)
        if q.shape[1]==1:return np.full(len(X),0.5,dtype=float)
        col=cls.index(1) if 1 in cls else -1
        return np.maximum(q[:,col],EPS)
    sc=positive_score(hgb_c,AXc).reshape(-1,6);sr=positive_score(hgb_r,AXr).reshape(-1,6)
    sc/=sc.sum(axis=1,keepdims=True);sr/=sr.sum(axis=1,keepdims=True)
    idx=np.arange(len(yy));evidence['nll_hgb_cum']=(-np.log(np.maximum(sc[idx,yy],EPS))).tolist();evidence['nll_hgb_cur']=(-np.log(np.maximum(sr[idx,yy],EPS))).tolist()
    del AXc,AXr,sc,sr,yy,FXc,FXr,FY
    progress('HGB_FORMAL_BATCH_SCORE_PASS')

    # evidence arrays
    arr={
      'hh':np.asarray(evidence['hh'],dtype=np.uint64),'cat':np.asarray(evidence['cat'],dtype=np.uint64),
      'month':np.asarray(evidence['month'],dtype=np.int8),'block':np.asarray(evidence['block'],dtype=np.int16),
      'nll_cum':np.asarray(evidence['nll_cum'],float),'nll_cur':np.asarray(evidence['nll_cur'],float),'nll_lag':np.asarray(evidence['nll_lag'],float),
      'nll_hgb_cum':np.asarray(evidence['nll_hgb_cum'],float),'nll_hgb_cur':np.asarray(evidence['nll_hgb_cur'],float),
      'maxprob':np.asarray(evidence['maxprob'],float),'error':np.asarray(evidence['error'],dtype=np.int8)}
    reps=int(cfg['bootstrap_reps']);seed=int(cfg['bootstrap_seed']);gridcov=cfg['risk_coverage_grid']
    curve,aurc,rr,h1delta,h1boot=cluster_bootstrap_aurc(arr['maxprob'],arr['error'],arr['hh'],gridcov,reps,seed+1)
    d1=arr['nll_cur']-arr['nll_cum'];d2=arr['nll_cur']-arr['nll_lag'];d4=arr['nll_hgb_cur']-arr['nll_hgb_cum']
    bm=cluster_bootstrap_multi(np.column_stack([d1,d2,d4]),arr['hh'],reps,seed+2)
    c1,c2,c4=[bm[:,i] for i in range(3)]
    h1_support=(h1delta<0 and ci(h1boot)[1] is not None and ci(h1boot)[1]<0)
    h2_support=(float(d1.mean())<0 and float(d2.mean())<0 and ci(c1)[1] is not None and ci(c1)[1]<0 and ci(c2)[1] is not None and ci(c2)[1]<0)
    h4_support=(float(d4.mean())<0 and ci(c4)[1] is not None and ci(c4)[1]<0)
    if h1_support and h2_support:decision='CORE_H1_H2_TRANSPORT_SUPPORTED'
    elif h2_support:decision='H2_TRANSPORT_SUPPORTED_H1_NOT_SUPPORTED'
    elif h1_support:decision='H1_TRANSPORT_SUPPORTED_H2_NOT_SUPPORTED'
    else:decision='CORE_TRANSPORT_NOT_SUPPORTED'

    months=[]
    for m in [2,3,4]:
        q=arr['month']==m
        if not q.any():continue
        months.append({'month':m,'events':int(q.sum()),'unique_users':int(len(np.unique(arr['hh'][q]))),
            'current_minus_cum_nll':float(d1[q].mean()),'current_minus_lagged_nll':float(d2[q].mean()),'hgb_current_minus_cum_nll':float(d4[q].mean()),
            'b1_current_accuracy':float(1-arr['error'][q].mean())})
    result={
      'metrics':{'B1_CUM_NLL':float(arr['nll_cum'].mean()),'B1_CURRENT_D28_NLL':float(arr['nll_cur'].mean()),'B1_LAGGED_D28_NLL':float(arr['nll_lag'].mean()),'B1_CURRENT_D28_ACCURACY':float(1-arr['error'].mean()),'HGB_CUM_NLL':float(arr['nll_hgb_cum'].mean()),'HGB_CURRENT_D28_NLL':float(arr['nll_hgb_cur'].mean())},
      'development_events':dev_events,'formal_events':formal_events,'formal_unique_users':int(len(np.unique(arr['hh']))),'formal_unique_categories':int(len(np.unique(arr['cat']))),
      'lambda_map':lmap,
      'H1':{'delta_aurc':h1delta,'aurc':aurc,'random_risk':rr,'bootstrap_ci':ci(h1boot),'supported':h1_support},
      'H2':{'current_minus_cum_nll':float(d1.mean()),'current_minus_cum_ci':ci(c1),'current_minus_lagged_nll':float(d2.mean()),'current_minus_lagged_ci':ci(c2),'supported':h2_support},
      'H4':{'hgb_current_minus_cum_nll':float(d4.mean()),'bootstrap_ci':ci(c4),'supported':h4_support},
      'decision':decision,'formal_block_counts':dict(formal_counts),'months':months}
    boot={'H1_delta':h1boot,'H2_current_minus_cum':c1,'H2_current_minus_lagged':c2,'H4_hgb_current_minus_cum':c4}
    return result,arr,curve,boot
