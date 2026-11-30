"""Locked new model families. No adaptive hyperparameter selection."""
from infra import *
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import math,time
GRID9=np.array([.5,1,2,3,5,8,12,20,40]);GRID12=np.r_[[.05,.1,.25],GRID9]
TARGET=np.array([.5863983085,.2102871364,.1497958178,.0535187373])
EPS=1e-15

def bands(d):return np.select([d==0,d<=2,d<=9],[0,1,2],default=3).astype(np.int8)
def maturity(d):return np.select([d<=2,d<=9],[0,1],default=2).astype(np.int8)
def personal(d,form,idx):
 if form in ('RAW','T30','T180'):return d[form][idx]
 raw=d['RAW'][idx];dec=d['T'+form[1:]][idx];mass=raw.sum(1);s=dec.sum(1)
 if np.any((mass>0)&(s<=0)):raise RuntimeError('MASS_PRESERVE_INVALID')
 return dec*np.divide(mass,s,out=np.zeros_like(s),where=s>0)[:,None]
def feature(d,idx,window,form,full,family):
 m=d[window][idx];lm=np.log(m)
 if not full:return lm[:,:,None]
 n=personal(d,form,idx);s=n.sum(1);depth=d['RAW'][idx].sum(1);r=np.divide(n,s[:,None],out=np.zeros_like(n),where=s[:,None]>0)
 ls=np.log1p(s)[:,None];ld=np.log1p(depth)[:,None]
 x=[lm,np.log1p(n),r,ls*lm,ld*r]
 if family=='HGB':x.extend([np.broadcast_to(ls,lm.shape),np.broadcast_to(ld,lm.shape)])
 return np.stack(x,axis=2)
def objective(beta,x,y,alpha):
 # Mean event NLL, not long-row average. Chunking bounds scratch memory.
 f=0.;g=np.zeros_like(beta);n=len(y)
 for start in range(0,n,32768):
  z=x[start:start+32768];yy=y[start:start+len(z)];u=np.einsum('njk,k->nj',z,beta,optimize=True);p=softmax(u,axis=1)
  f+=float(np.sum(logsumexp(u,axis=1)-u[np.arange(len(z)),yy]));p[np.arange(len(z)),yy]-=1
  g+=np.einsum('nj,njk->k',p,z,optimize=True)
 return f/n+alpha/2*float(beta@beta),g/n+alpha*beta

def fit_predict(family,x,y,z,penalty,threads,smoke=False):
 start=time.monotonic()
 with threadpool_limits(limits=threads):
  if family=='LOGIT':
   r=minimize(objective,np.zeros(x.shape[-1]),args=(x,y,penalty),method='L-BFGS-B',jac=True,options={'maxiter':500,'ftol':1e-12,'gtol':1e-7,'maxls':50})
   grad=float(np.max(np.abs(r.jac)))
   if not r.success or not np.isfinite(r.x).all() or grad>1e-4:raise RuntimeError('LOGIT_CONVERGENCE_FAIL')
   p=softmax(np.einsum('njk,k->nj',z,r.x,optimize=True),axis=1)
   # Predict a fixed alternative permutation; inversion must recover the original.
   perm=np.array([3,0,5,2,1,4]);q=softmax(np.einsum('njk,k->nj',z[:128,perm,:],r.x,optimize=True),axis=1)
   if not np.allclose(q[:,np.argsort(perm)],p[:128],atol=1e-12):raise RuntimeError('LOGIT_PERMUTATION')
   detail={'iterations':int(r.nit),'gradient_max':grad,'converged':True,'coefficients':r.x.tolist()}
  else:
   yy=(np.arange(6)[None,:]==y[:,None]).astype(np.int8).ravel();xx=np.ascontiguousarray(x.reshape(-1,x.shape[-1]),dtype=np.float32)
   model=HistGradientBoostingClassifier(learning_rate=.05,max_iter=3 if smoke else 200,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=penalty,early_stopping=False,random_state=20260930)
   model.fit(xx,yy);del xx
   if model.n_iter_!=(3 if smoke else 200):raise RuntimeError('HGB_ITERATION_COUNT')
   def pred(a):
    out=np.empty((len(a),6),np.float64)
    for i in range(0,len(a),65536):
     zz=a[i:i+65536];v=model.predict_proba(np.ascontiguousarray(zz.reshape(-1,a.shape[-1]),dtype=np.float32))[:,1].reshape(-1,6);v=np.maximum(v,EPS);out[i:i+len(zz)]=v/v.sum(1,keepdims=True)
    return out
   p=pred(z);perm=np.array([3,0,5,2,1,4]);q=pred(z[:128,perm,:])
   if not np.allclose(q[:,np.argsort(perm)],p[:128],atol=1e-12):raise RuntimeError('HGB_PERMUTATION')
   detail={'iterations':int(model.n_iter_),'converged_fixed_iterations':True}
 if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-12):raise RuntimeError('INVALID_PROBABILITY')
 detail['elapsed_seconds']=round(time.monotonic()-start,3);detail['train_events']=len(x);detail['eval_events']=len(z)
 try:
  import psutil
  mi=psutil.Process().memory_info();detail['process_rss_bytes_after_fit']=int(mi.rss);detail['process_peak_working_set_bytes']=int(mi.peak_wset) if hasattr(mi,'peak_wset') else None
 except ImportError:
  try:
   import resource
   detail['process_peak_rss_bytes']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
  except ImportError:detail['memory_measurement']='NOT_AVAILABLE'
 return p,detail

def loss(p,y):return -np.log(np.maximum(p[np.arange(len(y)),y],EPS))
def b1(n,m,lam):
 l=np.broadcast_to(lam,(len(n),))[:,None];p=(n+l*m)/(n.sum(1,keepdims=True)+l);return p

def choose_grid(d,tr,ev,window,form,grid,mode,market):
 # Reproduce original per-cell tuning objective, lower candidate on exact tie,
 # and within-task median fallback. Grocery and REES pool by depth band.
 tr=np.flatnonzero(tr);ev=np.flatnonzero(ev)
 if market=='GROCERY' and 'source_sort' in d:tr=tr[np.lexsort((d['source_sort'][tr],d['t'][tr]))]
 nt=personal(d,form,tr);ne=personal(d,form,ev);mt=d[window][tr];me=d[window][ev];y=d['y'][tr]
 dep=d['RAW'].sum(1);bt=maturity(dep[tr]);be=maturity(dep[ev]);tt=d['task'][tr] if market in ('HM','X5') else np.zeros(len(tr),np.int64);te=d['task'][ev] if market in ('HM','X5') else np.zeros(len(ev),np.int64)
 st=nt.sum(1);ny=nt[np.arange(len(tr)),y];my=mt[np.arange(len(tr)),y]
 per=np.empty(len(ev));audit=[]
 # Preserve row order and summation arithmetic for exact ties where feasible.
 def index_by_task(a):
  order=np.argsort(a,kind='stable');sorted_a=a[order];keys,starts=np.unique(sorted_a,return_index=True);ends=np.r_[starts[1:],len(a)];return {k:order[i:j] for k,i,j in zip(keys,starts,ends)}
 it=index_by_task(tt);ie=index_by_task(te);empty=np.empty(0,np.int64)
 for task in np.union1d(tt,te):
  train_ids=it.get(task,empty);eval_ids=ie.get(task,empty);selected={};details={};selection_details={}
  for band in range(3):
   ids=train_ids[bt[train_ids]==band];scores=[]
   if len(ids):
    for lam in grid:
     probs=np.maximum((ny[ids]+float(lam)*my[ids])/(st[ids]+float(lam)),EPS)
     # Original implementations sum scalar log terms in event order.
     total=sum(-math.log(float(v)) for v in probs);scores.append((total/len(ids),float(lam)))
    best=min(scores);ordered=sorted(scores);best_loss=best[0]
    tied=[float(lam) for loss_value,lam in scores if loss_value==best_loss]
    second=ordered[1] if len(ordered)>1 else (None,None)
    selected[band]=best[1];details[band]=(len(ids),best[0])
   else:
    ordered=[];tied=[];best_loss=None;second=(None,None);scores=[]
   selection_detail=(
    {"exact_best_tie_count":len(tied),
     "exact_best_tie_lambdas":tied,
     "second_best_lambda":float(second[1]) if second[1] is not None else None,
     "second_best_mean_tune_nll":float(second[0]) if second[0] is not None else None,
     "best_to_second_gap":float(second[0]-best_loss) if second[0] is not None and best_loss is not None else None,
     "candidate_mean_tune_nll":{str(lam):float(loss_value) for loss_value,lam in scores}}
    )
   if len(ids):selection_details[band]=selection_detail
   else:selection_details[band]=selection_detail
  fallback=float(np.median(list(selected.values()))) if selected else (float(d['fallback']) if market=='REES46' else 5.)
  for band in range(3):
   if band not in selected and market=='GROCERY':raise RuntimeError('GROCERY_EMPTY_TUNE_BAND')
   value=selected.get(band,fallback);per[eval_ids[be[eval_ids]==band]]=value
   n,best=details.get(band,(0,None));audit.append({'cell':len(audit),'band':band,'lambda':value,'tune_events':n,'tune_nll':best,'fallback':not n,**selection_details[band]})
 # For historical CUM tune/D28 eval, caller uses per selected lambdas.
 return per,audit

def fit_arms(market):
 # (window, personal form, full, strong/weak); all A/B D28 RAW strong shared.
 windows=('CUM','D28','OLD') if market in ('X5','REES46') else ('D28',)
 arms=[(w,'RAW',f,'STRONG') for w in windows for f in (False,True)]
 if market=='X5':
  arms.extend((w,form,True,p) for w in ('D28',) for form in ('RAW','T30','T180','M30','M180') for p in ('STRONG','WEAK') if (form,p)!=('RAW','STRONG'))
 return arms

def arm_id(family,w,form,full,reg):return '_'.join((family,w,form,'FULL' if full else 'MARKET',reg))
def penalty(family,reg):return (.01 if reg=='STRONG' else .0001) if family=='LOGIT' else (1. if reg=='STRONG' else .01)

def metrics(p,y):
 l=loss(p,y);conf=p.max(1);correct=np.argmax(p,1)==y;bins=np.minimum((conf*10).astype(int),9);brier=(p*p).sum(1)-2*p[np.arange(len(y)),y]+1
 return {'nll':float(l.mean()),'brier':float(brier.mean()),'ece':float(np.abs(np.bincount(bins,weights=conf-correct,minlength=10)).sum()/len(y)),'accuracy':float(correct.mean())}
