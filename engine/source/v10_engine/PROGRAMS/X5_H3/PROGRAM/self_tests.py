from __future__ import annotations
import json, math, tempfile
from pathlib import Path
import numpy as np
from core_engine import TaskState,b1_prob,mass_preserve,coarse_bin,choose_lambda,GRID,_new_score_grid,bootstrap_contrasts,ARMS


def _ok(name,fn,rows):
    try:
        fn(); rows.append({'test':name,'status':'PASS','detail':''})
    except Exception as e:
        rows.append({'test':name,'status':'FAIL','detail':repr(e)})


def test_same_timestamp_batch_order():
    day=737000;t=day*86400*1_000_000
    def run(order):
        s=TaskState(6);f0=s.score_features(1,t,day);batch=[(h,t,day,a) for h,a in order];s.update_batch(batch);f1=s.score_features(3,t+1,day)
        return f0['cur'],f1['cur'],s.global_cum.copy()
    a=run([(1,0),(2,1)]);b=run([(2,1),(1,0)])
    for x,y in zip(a,b):assert np.allclose(x,y,rtol=0,atol=0)

def test_market_excludes_focus_household_and_today():
    d=737000;t=d*86400*1_000_000;s=TaskState(6)
    s.update_batch([(1,t,d,0),(2,t,d,1)])
    # same day target: today's purchases must not be in CURRENT_D28.
    f=s.score_features(1,t+1,d);assert np.allclose(f['cur'],np.full(6,1/6))
    # next day: global current contains both, but focus household's own option is subtracted.
    f=s.score_features(1,t+86400*1_000_000,d+1)
    expected=np.array([1,2,1,1,1,1],dtype=float); expected/=expected.sum();assert np.allclose(f['cur'],expected)

def test_current_window_boundaries():
    d=737100;s=TaskState(6)
    for age,a in sorted([(1,0),(28,1),(29,2),(56,3),(57,4)], reverse=True):
        dd=d-age;tt=dd*86400*1_000_000;s.update_batch([(100+age,tt,dd,a)])
    f=s.score_features(999,d*86400*1_000_000,d)
    # Current global window includes age 1 and 28 only; +1 smoothing all alternatives.
    ex=np.array([2,2,1,1,1,1],float);ex/=ex.sum();assert np.allclose(f['cur'],ex)
    lag=np.array([1,1,2,2,1,1],float);lag/=lag.sum();assert np.allclose(f['lag'],lag)

def test_decay_exact():
    d=737000;s=TaskState(6);t=d*86400*1_000_000;s.update_batch([(1,t,d,0)])
    f=s.score_features(1,(d+30)*86400*1_000_000,d+30);assert abs(f['p30'][0]-0.5)<1e-12
    f=s.score_features(1,(d+180)*86400*1_000_000,d+180);assert abs(f['p180'][0]-0.5)<1e-12

def test_mass_preserve():
    raw=np.array([3.,2.,1.,0,0,0]);d=np.array([1.5,.5,.25,0,0,0]);m=mass_preserve(d,raw)
    assert abs(m.sum()-raw.sum())<1e-12;assert np.allclose(m[:3]/m[:3].sum(),d[:3]/d[:3].sum())
    assert np.all(mass_preserve(np.zeros(6),np.zeros(6))==0)
    try:mass_preserve(np.zeros(6),raw);raise AssertionError('expected fail')
    except FloatingPointError:pass

def test_no_history_probability():
    personal=np.zeros(6);market=np.array([.1,.2,.3,.1,.2,.1]);p=b1_prob(personal,market,5);assert np.allclose(p,market/market.sum())

def test_tie_uses_first_grid():
    s=_new_score_grid();
    for lam in GRID:s['0_2'][lam]=[0.0,1]
    c=choose_lambda(s);assert c['0_2']==GRID[0]

def test_fallback_median():
    s=_new_score_grid();s['0_2'][1.0]=[10,1];s['3_9'][8.0]=[10,1]
    c=choose_lambda(s);assert c['10_plus']==4.5

def test_bootstrap_cluster_event_weighting():
    import core_engine
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'task_000.npz';hh=np.array([1,1,2],dtype=np.uint64);task=np.zeros(3,dtype=np.int16)
        kw={'hh':hh,'task':task}
        for a in ARMS:kw['loss_'+a]=np.array([1.,3.,2.])
        kw['loss_F_T180']=np.array([0.,2.,2.])
        np.savez_compressed(p,**kw)
        out=core_engine.bootstrap_contrasts([p],[('F_T180','F_RAW')],5,123)
        # Recompute using same RNG and original event-weighted cluster semantics.
        rng=np.random.default_rng(123);expected=[];sums=np.array([-2.,0.]);cnt=np.array([2.,1.])
        for _ in range(5):
            idx=rng.integers(0,2,size=2);expected.append(sums[idx].sum()/cnt[idx].sum())
        assert np.allclose(out[:,0],expected)


def test_eval_labels_do_not_change_lambda():
    import core_engine as ce
    # One task with tune rows in weeks 9-10 and evaluation-only rows in week 11.
    base_day=737000
    weeks=np.array([9,9,10,10,11,11],dtype=np.int16)
    day=np.array([base_day+i for i in range(6)],dtype=np.int32)
    t=day.astype(np.int64)*86400*1_000_000
    cache={
      't':t,'day':day,'week':weeks,'hh':np.array([1,2,1,2,1,2],dtype=np.uint64),
      'task':np.zeros(6,dtype=np.int16),'y':np.array([0,1,0,1,2,3],dtype=np.int8),
      'task_hash':np.array(['x'],dtype='U24')
    }
    c1,_=ce.tune_task(cache,0,6)
    cache2={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in cache.items()}
    cache2['y'][-2:]=np.array([5,5],dtype=np.int8)
    c2,_=ce.tune_task(cache2,0,6)
    assert c1==c2

def test_maturity_bins():
    assert coarse_bin(0)=='0_2' and coarse_bin(2)=='0_2' and coarse_bin(3)=='3_9' and coarse_bin(9)=='3_9' and coarse_bin(10)=='10_plus'

def run_all():
    rows=[]
    tests=[
      ('same_timestamp_batch_order',test_same_timestamp_batch_order),
      ('market_excludes_focus_household_and_today',test_market_excludes_focus_household_and_today),
      ('current_window_boundaries',test_current_window_boundaries),
      ('decay_exact',test_decay_exact),
      ('mass_preserve',test_mass_preserve),
      ('no_history_probability',test_no_history_probability),
      ('tie_uses_first_grid',test_tie_uses_first_grid),
      ('fallback_median',test_fallback_median),
      ('bootstrap_cluster_event_weighting',test_bootstrap_cluster_event_weighting),
      ('eval_labels_do_not_change_lambda',test_eval_labels_do_not_change_lambda),
      ('maturity_bins',test_maturity_bins),
    ]
    for name,fn in tests:_ok(name,fn,rows)
    return {'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL','tests':rows}

if __name__=='__main__':
    print(json.dumps(run_all(),indent=2))
