from __future__ import annotations
import datetime as dt, json, tempfile, zipfile, gzip, csv
from pathlib import Path
import numpy as np
from science_engine import TaskState,b1_prob,risk_curve,cluster_bootstrap_mean,parse_iso_us,build_x5_cache,build_rees_cache,load_cache

# Exact-time batch / calendar-window semantics.
J=6; day=dt.date(2020,1,1).toordinal();t=day*86400_000000
s=TaskState(J)
f1=s.score_features(1,t,day);f2=s.score_features(2,t,day)
assert np.allclose(f1['cum'],np.full(J,1/J)) and np.allclose(f2['cur'],np.full(J,1/J))
s.update_batch([(1,t,day,0),(2,t,day,1)])
f3=s.score_features(1,t,day)
assert np.allclose(f3['cur'],np.full(J,1/J))  # same calendar day is age 0, excluded from D28
assert f3['cum'][1] > f3['cum'][0]          # other household enters cumulative; own choice excluded
# Next day: yesterday enters current D28 and own event remains excluded.
t2=(day+1)*86400_000000
f4=s.score_features(1,t2,day+1)
assert f4['cur'][1] > f4['cur'][0]
# Decay ordering for an old private event.
s2=TaskState(J);s2.update_batch([(1,t,day,0)])
f=s2.score_features(1,(day+60)*86400_000000,day+60)
assert f['p180'][0] > f['p30'][0] > 0
# B1 normalization.
p=b1_prob(np.array([1,0,0,0,0,0.]),np.full(J,1/J),5);assert abs(p.sum()-1)<1e-12
# Risk curve deterministic sanity.
rows,aurc,rr,delta=risk_curve(np.array([.9,.8,.2,.1]),np.array([0,0,1,1]),[.5,1.0]);assert delta<0
# Tiny raw-format cache builder tests.
with tempfile.TemporaryDirectory() as td:
 td=Path(td);week1=dt.date(2020,1,6).toordinal()
 mp={'J':6,'mapping':[{'task_group':f'g{i}','alternatives':[f'p{i}_{j}' for j in range(6)]} for i in range(200)]}
 # X5
 zp=td/'x.zip'
 with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
  z.writestr('purchases.csv','client_id,transaction_id,transaction_datetime,regular_points_received,express_points_received,regular_points_spent,express_points_spent,purchase_sum,store_id,product_id,product_quantity,trn_sum_from_iss,trn_sum_from_red\n'+
             'u1,t1,2020-01-06 01:00:00,0,0,0,0,1,s,p0_0,1,1,\n'+'u2,t2,2020-01-06 01:00:00,0,0,0,0,1,s,other,1,1,\n')
 info=build_x5_cache(zp,mp,week1,td/'c.npz',progress=lambda x:None);assert info['mapped_events']==1
 # REES
 gz=td/'r.csv.gz'
 with gzip.open(gz,'wt',encoding='utf-8',newline='') as f:
  f.write('event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session\n')
  f.write('2020-01-06 01:00:00 UTC,purchase,p0_0,g0,c,b,1,u1,s1\n')
  f.write('2020-01-06 01:00:01 UTC,view,p0_0,g0,c,b,1,u1,s1\n')
 info=build_rees_cache([gz],mp,week1,td/'z.npz',progress=lambda x:None);assert info['mapped_events']==1
print('SELF_TEST_PASS')
