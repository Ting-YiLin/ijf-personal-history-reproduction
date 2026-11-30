from __future__ import annotations
import argparse,csv,gzip,hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np

EPS=1e-15

def sha256(p:Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_engine(path:Path):
    spec=importlib.util.spec_from_file_location('frozen_x5_engine',str(path));m=importlib.util.module_from_spec(spec);import sys;sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def load_lambda(path:Path):
    with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if not rows: raise RuntimeError('EMPTY_LAMBDA_MAP')
    cols=set(rows[0]);
    needed={'task_hash','0_2','3_9','10_plus'}
    if not needed.issubset(cols): raise RuntimeError(f'LAMBDA_COLUMNS_MISSING have={sorted(cols)}')
    return {str(r['task_hash']):{b:float(r[b]) for b in ['0_2','3_9','10_plus']} for r in rows}

def fit_fopt_tune(eng,cache):
    """Fit the frozen shared Fopt alpha from this cache's weeks 9-10 only."""
    tuner_path=Path(__file__).resolve().parents[1]/'legacy_readonly'/'fopt_tune.py'
    spec=importlib.util.spec_from_file_location('r11_fopt_tune_locked',str(tuner_path))
    module=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    m0_rows=[];h0_rows=[];labels=[]
    slices=eng.task_slices(cache['task'],len(cache['task_hash']))
    for lo,hi in slices:
        state=eng.TaskState(6);i=lo
        while i<hi:
            t=int(cache['t'][i]);j=i+1
            while j<hi and int(cache['t'][j])==t:j+=1
            batch=[]
            for ix in range(i,j):
                wk=int(cache['week'][ix]);h=int(cache['hh'][ix]);day=int(cache['day'][ix]);y=int(cache['y'][ix])
                feat=state.score_features(h,t,day);batch.append((h,t,day,y))
                if 9<=wk<=10:
                    m0=np.asarray(feat['cur'],dtype=np.float64)
                    raw=np.asarray(feat['raw'],dtype=np.float64)
                    p0=(raw+1.0)/(float(feat['k'])+6.0)
                    h0=p0 if int(feat['k'])>0 else m0
                    m0_rows.append(float(m0[y]));h0_rows.append(float(h0[y]));labels.append(y)
            state.update_batch(batch);i=j
    result=module.fit_fopt_alpha(np.asarray(m0_rows,dtype=np.float64),np.asarray(h0_rows,dtype=np.float64))
    result.update({'tune_weeks':[9,10],'tune_observed_class_sha256':hashlib.sha256(np.asarray(list(zip(m0_rows,h0_rows,labels)),dtype=np.float64).tobytes()).hexdigest(),
                   'source':'fresh provider RAW cache; locked X5 H2 engine; no historical event-loss arrays','alpha_source_sha256':sha256(tuner_path)})
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--engine',required=True);ap.add_argument('--cache',required=True);ap.add_argument('--lambda-map',required=True);ap.add_argument('--out',default='INPUT/REPLAY/X5_LOSS_MATRIX.csv.gz');ap.add_argument('--receipt',default='OUTPUT/X5_REPLAY_RECEIPT.json')
    a=ap.parse_args(); engine_p=Path(a.engine); cache_p=Path(a.cache); lambda_p=Path(a.lambda_map); out=Path(a.out); receipt=Path(a.receipt)
    eng=load_engine(engine_p); cache=eng.load_cache(cache_p); lmap=load_lambda(lambda_p)
    if len(cache['task_hash'])!=200: raise RuntimeError(f'X5_TASK_COUNT_{len(cache["task_hash"])}')
    out.parent.mkdir(parents=True,exist_ok=True); receipt.parent.mkdir(parents=True,exist_ok=True)
    fields=['row_index','cluster_id','task_index','week','m0_cum_nll','b1_cum_nll','m0_current_nll','b1_current_nll','m0_lagged_nll','b1_lagged_nll']
    pair_path=out.with_name('PAIR_LOSSES_PRIVATE.csv.gz')
    pair_fields=['market','method_id','model_id','event_key','cluster_id','task_id','block_id','history_depth','depth_band','y',
                 'm0_nll','b1_nll','m0_nll_cum','m0_nll_current','m0_nll_lagged','b1_nll_cum','b1_nll_current','b1_nll_lagged',
                 'h0_nll','f50_nll','fopt_nll','m0_brier','b1_brier','h0_brier','f50_brier','fopt_brier',
                 'm0_confidence','m0_correct','b1_confidence','b1_correct','h0_confidence','h0_correct','f50_confidence','f50_correct','fopt_confidence','fopt_correct']
    fopt=fit_fopt_tune(eng,cache)
    (receipt.parent/'FOPT_TUNE_RECEIPT.json').write_text(json.dumps(fopt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sums={k:0.0 for k in fields[4:]}; n=0; clusters=set()
    slices=eng.task_slices(cache['task'],len(cache['task_hash']))
    with gzip.open(out,'wt',encoding='utf-8',newline='') as f, gzip.open(pair_path,'wt',encoding='utf-8',newline='') as pair_f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        pair_writer=csv.DictWriter(pair_f,fieldnames=pair_fields);pair_writer.writeheader()
        for ti,(lo,hi) in enumerate(slices):
            th=str(cache['task_hash'][ti]);
            if th not in lmap: raise RuntimeError(f'LAMBDA_TASK_HASH_MISSING:{th}')
            state=eng.TaskState(6); i=lo
            while i<hi:
                t=int(cache['t'][i]); j=i+1
                while j<hi and int(cache['t'][j])==t:j+=1
                batch=[]; rows=[]
                for ix in range(i,j):
                    h=int(cache['hh'][ix]);day=int(cache['day'][ix]);wk=int(cache['week'][ix]);y=int(cache['y'][ix])
                    feat=state.score_features(h,t,day); batch.append((h,t,day,y))
                    if not (11<=wk<=16): continue
                    b=eng.coarse_bin(feat['k']); lam=float(lmap[th][b])
                    vals=[]; model_probs={}
                    for key in ['cum','cur','lag']:
                        m=np.asarray(feat[key],dtype=float); m=np.maximum(m,EPS);m/=m.sum();
                        b1=np.asarray(eng.b1_prob(feat['raw'],feat[key],lam),dtype=float);b1=np.maximum(b1,EPS);b1/=b1.sum()
                        vals += [-math.log(float(m[y])), -math.log(float(b1[y]))]
                        model_probs[key]=(m,b1)
                    raw=np.asarray(feat['raw'],dtype=np.float64)
                    p0=(raw+1.0)/(float(feat['k'])+6.0)
                    m0=np.asarray(feat['cur'],dtype=np.float64)
                    h0=p0 if int(feat['k'])>0 else m0
                    f50=0.5*p0+0.5*m0 if int(feat['k'])>0 else m0
                    fopt_p=(1.0-fopt['alpha'])*m0+fopt['alpha']*h0
                    rows.append((h,wk,ti,int(feat['k']),y,vals,model_probs['cur'],m0,h0,f50,fopt_p))
                state.update_batch(batch);i=j
                for h,wk,ti,depth,y,vals,current_pair,m0,h0,f50,fopt_p in rows:
                    d={'row_index':n,'cluster_id':h,'task_index':ti,'week':wk,
                       'm0_cum_nll':vals[0],'b1_cum_nll':vals[1],'m0_current_nll':vals[2],'b1_current_nll':vals[3],'m0_lagged_nll':vals[4],'b1_lagged_nll':vals[5]}
                    w.writerow(d); clusters.add(h);n+=1
                    for k,v in zip(fields[4:],vals): sums[k]+=v
                    m0,b1=current_pair
                    band='0' if depth==0 else ('1-2' if depth<=2 else ('3-9' if depth<=9 else '10+'))
                    m0_conf=float(m0.max());b1_conf=float(b1.max())
                    pair_writer.writerow({'market':'X5','method_id':'V9_X5_ORIGINAL_H2','model_id':'B1_CURRENT',
                        'event_key':n-1,'cluster_id':h,'task_id':ti,'block_id':wk,'history_depth':depth,'depth_band':band,'y':y,
                        'm0_nll':vals[2],'b1_nll':vals[3],
                        'm0_nll_cum':vals[0],'m0_nll_current':vals[2],'m0_nll_lagged':vals[4],
                        'b1_nll_cum':vals[1],'b1_nll_current':vals[3],'b1_nll_lagged':vals[5],
                        'h0_nll':float(-math.log(max(float(h0[y]),EPS))),
                        'f50_nll':float(-math.log(max(float(f50[y]),EPS))),
                        'fopt_nll':float(-math.log(max(float(fopt_p[y]),EPS))),
                        'm0_brier':float(np.square(m0-np.eye(6)[y]).sum()),'b1_brier':float(np.square(b1-np.eye(6)[y]).sum()),
                        'h0_brier':float(np.square(h0-np.eye(6)[y]).sum()),'f50_brier':float(np.square(f50-np.eye(6)[y]).sum()),
                        'fopt_brier':float(np.square(fopt_p-np.eye(6)[y]).sum()),
                        'm0_confidence':m0_conf,'m0_correct':int(np.argmax(m0)==y),
                        'b1_confidence':b1_conf,'b1_correct':int(np.argmax(b1)==y),
                        'h0_confidence':float(h0.max()),'h0_correct':int(np.argmax(h0)==y),
                        'f50_confidence':float(f50.max()),'f50_correct':int(np.argmax(f50)==y),
                        'fopt_confidence':float(fopt_p.max()),'fopt_correct':int(np.argmax(fopt_p)==y)})
    means={k:v/n for k,v in sums.items()}
    checks={'events_nonzero':n>0,'clusters_nonzero':len(clusters)>0}
    rec={'status':'PASS' if all(checks.values()) else 'BLOCKED_X5_REPLAY','events':n,'unique_clusters':len(clusters),'means':means,'checks':checks,
         'historical_numeric_comparison':'DEFERRED_UNTIL_V10_FRESH_RESULTS_LOCK',
         'population_reference_comparison':'DEFERRED_UNTIL_V10_FRESH_RESULTS_LOCK',
         'fopt_tune':fopt,
         'sources':{'engine':{'source_key':'X5_ORIGINAL_H2_ENGINE','sha256':sha256(engine_p)},'cache':{'source_key':'X5_ORIGINAL_H2_EVENT_CACHE','sha256':sha256(cache_p)},'lambda_map':{'source_key':'X5_ORIGINAL_H2_LAMBDA_MAP','sha256':sha256(lambda_p)}},'output':{'artifact':out.name,'sha256':sha256(out)}}
    receipt.write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(rec,ensure_ascii=False,indent=2))
    if rec['status']!='PASS': raise SystemExit(2)
if __name__=='__main__': main()


