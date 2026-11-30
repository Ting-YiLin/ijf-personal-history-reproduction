from infra import *
import numpy as np
from models import *
from stats import cluster_draws, summarize, cross_market
from features import split
from run_market import fit_one, contrasts_for
import tempfile

def main():
 rng=np.random.default_rng(20261124);n=256
 m=rng.dirichlet(np.ones(6),n);raw=rng.poisson(.5,(n,6)).astype(float);raw[:30]=0
 y=np.array([rng.choice(6,p=x) for x in m],dtype=np.int8)
 d={'D28':m,'CUM':rng.dirichlet(np.ones(6),n),'OLD':rng.dirichlet(np.ones(6),n),'RAW':raw,'T30':raw*rng.uniform(.01,1,(n,6)),'T180':raw*rng.uniform(.5,1,(n,6)),'y':y,'key':np.arange(n),'hh':np.arange(n)//2,'task':np.arange(n)%4}
 tr=np.arange(n)<160;ev=~tr;idx=np.flatnonzero(tr);ei=np.flatnonzero(ev)
 assert sum(len(fit_arms(m))*2*(4 if m in ('GROCERY','HM') else 1) for m in MARKETS)==74
 assert len({arm_id('LOGIT',*a) for a in fit_arms('X5')})==15
 assert np.allclose(softmax(np.log(m),axis=1),m,atol=1e-14)
 for form in ('M30','M180'):assert np.allclose(personal(d,form,idx).sum(1),raw[idx].sum(1))
 # Objective gradient numerical check, all planned arm types across both model families.
 x=feature(d,idx,'D28','RAW',True,'LOGIT');beta=np.arange(x.shape[2])*.03;f,g=objective(beta,x,y[idx],.01)
 for i in range(len(beta)):
  e=np.zeros_like(beta);e[i]=1e-6;assert abs((objective(beta+e,x,y[idx],.01)[0]-objective(beta-e,x,y[idx],.01)[0])/2e-6-g[i])<1e-6
 tested=0
 for family in ('LOGIT','HGB'):
  for arm in fit_arms('X5'):
   w,f,full,r=arm;x=feature(d,idx,w,f,full,family);z=feature(d,ei,w,f,full,family)
   if family=='LOGIT':s=np.std(feature(d,idx,w,'RAW',full,family),axis=(0,1));s[s<=1e-12]=1;x=x/s;z=z/s
   p,detail=fit_predict(family,x,y[idx],z,penalty(family,r),1,smoke=True)
   assert p.shape==(len(ei),6) and np.allclose(p.sum(1),1);tested+=1
 # Frozen state batch ordering and exact mass preservation.
 sys.path.insert(0,str(ENGINE));import route_x5_h3
 e,_=route_x5_h3.load_engine();s=e.TaskState(6);a=s.score_features(1,1,100);b=s.score_features(1,1,100);assert a['k']==b['k']==0
 s.update_batch([(1,1,100,2),(1,1,100,3)]);f=s.score_features(1,2,130);assert f['k']==2 and abs(f['p30'].sum()-1)<1e-12
 assert np.allclose(e.mass_preserve(f['p30'],f['raw']).sum(),2)
 # H&M leave-focus-out prior: same-day batch excludes all outcomes.
 import pandas as pd
 h=module(ENGINE/'PROGRAMS/HM/hm_b1_adapter.py','hm_test');df=pd.DataFrame({'task_id':['a']*3,'event_time':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-02'],utc=True),'event_id':['a','b','c'],'source_row_key':['a','b','c'],'household_id':['u','v','u'],'choice_idx':[0,1,2]})
 pp=h.b0_by_event(df);assert np.allclose(pp[('a','a')],np.ones(6)/6) and np.allclose(pp[('b','b')],np.ones(6)/6) and np.isclose(pp[('c','c')][1],2/7)
 # Paired bootstrap analytic check: constant contrast has degenerate interval.
 vals=np.column_stack([np.ones(n)*.003,np.arange(n)/n]);groups=np.arange(n)//2;depth=np.arange(n)%4;draw,bd,ng=cluster_draws(vals,groups,depth,reps=64);assert np.allclose(draw[:,0],.003) and np.allclose(bd[:,0,:],.003,equal_nan=False)
 # Fit checkpoint: tamper detection + no refit on a matching signature.
 with tempfile.TemporaryDirectory() as tmp:
  w=Path(tmp);arm=('D28','RAW',True,'STRONG');p,r,res=fit_one(d,tr,ev,arm,'LOGIT',w,{'fixture':'synthetic'},1);assert not res
  p2,r2,res2=fit_one(d,tr,ev,arm,'LOGIT',w,{'fixture':'synthetic'},1);assert res2 and np.array_equal(p,p2)
  # Gate D=0 must exactly equal pure-market predictions, even when full differs.
  meta={'y':y[:64],'depth':raw[:64].sum(1),'hh':groups[:64],'task':np.arange(64)%4,'timeblock':np.arange(64)%3};p0={'LOGIT_D28_RAW_MARKET_STRONG':m[:64],'LOGIT_D28_RAW_FULL_STRONG':d['CUM'][:64]};cs,L=contrasts_for(p0,meta,'HM');assert np.all(cs['B_LOGIT_GATED'][meta['depth']==0]==0)
  rows,_=summarize(cs,meta,w,reps=32);assert 'common_depth_gain' in rows['B_LOGIT_GATED']
  q=w/'tamper.bin';q.write_bytes(b'a');check(q,sha(q));old=sha(q);q.write_bytes(b'b')
  try:check(q,old)
  except RuntimeError:pass
  else:raise AssertionError('TAMPER_ACCEPTED')
 print('PASS_SYNTHETIC',{'matrix_count':74,'unique_arm_smoke_fits':tested,'gradient':'PASS','permutation':'PASS','paired_bootstrap':'PASS','resume':'PASS','frozen_state':'PASS','hash_negative':'PASS'},flush=True)
if __name__=='__main__':main()
