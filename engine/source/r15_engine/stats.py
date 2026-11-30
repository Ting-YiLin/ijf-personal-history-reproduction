"""Paired event-weighted cluster inference; no fitting in this module."""
from infra import *
import numpy as np
from models import bands,TARGET,loss,metrics
REPS=2000

def interval(draws):
 valid=np.isfinite(draws);x=draws[valid];return {'ci_low':float(np.quantile(x,.025)) if len(x) else None,'ci_high':float(np.quantile(x,.975)) if len(x) else None,'valid_draws':int(len(x)),'invalid_draws':int(len(draws)-len(x))}
def cluster_draws(values,group,depth=None,reps=REPS,seed=SEED,return_positive=False):
 # One paired draw shared across all contrasts/bands. Aggregate first.
 v=np.asarray(values,dtype=np.float64);v=v[:,None] if v.ndim==1 else v
 _,idx=np.unique(group,return_inverse=True);h=int(idx.max())+1;K=v.shape[1]
 counts=np.bincount(idx,minlength=h).astype(float);sums=np.column_stack([np.bincount(idx,weights=v[:,i],minlength=h) for i in range(K)])
 if depth is not None:
  ds=np.column_stack([np.bincount(idx,weights=(depth==b),minlength=h) for b in range(4)])
  ss=np.stack([np.column_stack([np.bincount(idx,weights=v[:,i]*(depth==b),minlength=h) for b in range(4)]) for i in range(K)],axis=1).reshape(h,K*4)
  stacked=np.column_stack((counts,sums,ds,ss))
 else:stacked=np.column_stack((counts,sums))
 rng=np.random.default_rng(seed);out=np.empty((reps,K));bd=np.full((reps,K,4),np.nan) if depth is not None else None;positive=np.full((reps,K),np.nan) if depth is not None else None
 for r in range(reps):
  sample=rng.integers(0,h,size=h);weights=np.bincount(sample,minlength=h).astype(float);z=weights@stacked
  out[r]=z[1:K+1]/z[0]
  if depth is not None:
   den=z[K+1:K+5];num=z[K+5:].reshape(K,4);bd[r]=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
   if den[1:].sum()>0:positive[r]=num[:,1:].sum(axis=1)/den[1:].sum()
 return (out,bd,h,positive) if return_positive else (out,bd,h)

def summarize(contrasts,meta,out,reps=REPS):
 if not contrasts:return {},{}
 names=list(contrasts);vals=np.column_stack([contrasts[k] for k in names]);n=len(vals);depth=bands(meta['depth']);rows={k:{'mean':float(vals[:,i].mean()),'events':n} for i,k in enumerate(names)};draws={}
 # Chunk contrast matrices to keep X5 RAM bounded. Same seed/group order => paired draws align.
 for groupkey in ('hh','task'):
  allband={};alldraw={};allpos={}
  for start in range(0,len(names),8):
   stop=min(start+8,len(names));chunk=vals[:,start:stop];draw,bd,h=cluster_draws(chunk,meta[groupkey],reps=reps)
   for j,k in enumerate(names[start:stop]):rows[k][groupkey]={**interval(draw[:,j]),'clusters':h}
  # Depth standardization only for B comparisons, not every C contrast.
  band_names=[k for k in names if k.startswith('B_')]
  for start in range(0,len(band_names),3):
   ks=band_names[start:start+3];vs=np.column_stack([contrasts[k] for k in ks]);d,bd,h,pos=cluster_draws(vs,meta[groupkey],depth,reps,return_positive=True)
   for j,k in enumerate(ks):
    x=bd[:,j,:];allband[k]=x;alldraw[k]=d[:,j];allpos[k]=pos[:,j];std=x@TARGET
    rows[k][groupkey]['common_depth']=interval(std)
    rows[k][groupkey]['bands']=[interval(x[:,b]) for b in range(4)];rows[k][groupkey]['positive_history']=interval(pos[:,j])
  draws[groupkey]={'bands':allband,'overall':alldraw,'positive':allpos}
 for i,k in enumerate(names):
  x=vals[:,i];row=rows[k];row['time_blocks']=[]
  for b in np.unique(meta['timeblock']):
   mask=meta['timeblock']==b;row['time_blocks'].append({'block':str(b),'events':int(mask.sum()),'mean':float(x[mask].mean()),'leave_one_block_mean':float(x[~mask].mean()) if (~mask).any() else None})
  if k.startswith('B_'):
   means=[];counts=[];rows[k]['depth_bands']=[]
   for b in range(4):
    mask=depth==b;count=int(mask.sum());counts.append(count);mean=float(x[mask].mean()) if count else None;means.append(mean)
    rows[k]['depth_bands'].append({'band':('0','1-2','3-9','10+')[b],'events':count,'households':len(np.unique(meta['hh'][mask])),'tasks':len(np.unique(meta['task'][mask])),'gain':mean})
   row['depth_shares']=[c/n for c in counts];row['common_depth_gain']=float(np.asarray(means)@TARGET) if all(x is not None for x in means) else None;row['positive_history_gain']=float(x[depth>0].mean()) if (depth>0).any() else None
 return rows,draws

def cross_market(out,market_reports,drawsets):
 # LOMO from the other three market curves, descriptive only; compare independent market bootstrap samples.
 report={}
 for name in ('B_B1_GATED','B_LOGIT_GATED','B_HGB_GATED','B_LOGIT_NATIVE','B_HGB_NATIVE'):
  if any(name not in market_reports.get(m,{}).get('contrasts',{}) for m in MARKETS):continue
  curves={m:np.array([r['gain'] for r in market_reports[m]['contrasts'][name]['depth_bands']],float) for m in MARKETS}
  shares={m:np.array(market_reports[m]['contrasts'][name]['depth_shares']) for m in MARKETS}
  if any(not np.isfinite(x).all() for x in curves.values()):continue
  item={'lomo':[],'hm_minus_x5':{}}
  for held in MARKETS:
   pred=float(shares[held]@np.mean([curves[m] for m in MARKETS if m!=held],axis=0));obs=float(shares[held]@curves[held]);item['lomo'].append({'market':held,'prediction':pred,'observed':obs,'error':pred-obs,'relative_error':(pred-obs)/obs if obs else None})
  for typ in ('observed','standardized','positive_history'):
   def point(m):
    row=market_reports[m]['contrasts'][name];return row[{'observed':'mean','standardized':'common_depth_gain','positive_history':'positive_history_gain'}[typ]]
   row={'estimate':point('HM')-point('X5')}
   for g in ('hh','task'):
    if ('HM',g,name) not in drawsets or ('X5',g,name) not in drawsets:continue
    a,aa,ap=drawsets[('HM',g,name)];b,bb,bp=drawsets[('X5',g,name)];perm=np.random.default_rng(SEED+2).permutation(len(b))
    if typ=='standardized':a=aa@TARGET;b=bb@TARGET
    elif typ=='positive_history':
     a=ap;b=bp
    row[g]=interval(a-b[perm])
   item['hm_minus_x5'][typ]=row
  report[name]=item
 dump(out,report);return report
