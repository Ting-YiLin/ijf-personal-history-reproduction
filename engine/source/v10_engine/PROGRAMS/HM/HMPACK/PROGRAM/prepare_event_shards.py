from __future__ import annotations
from pathlib import Path
from collections import defaultdict
from datetime import date
import csv, json, os, hashlib, shutil
from common import ROOT, CFG, INP, LOCAL, STATE, OUT, sha256_file, atomic_json, utc_now, fail

TX=INP/'transactions_train.csv'; GROUPS=LOCAL/'groups.csv'
EVROOT=LOCAL/'EVENT_SHARDS'; CK=STATE/'EVENT_BUILD_CHECKPOINT.json'; DONE=STATE/'EVENT_BUILD_DONE.json'
HEADER=['event_id','household_id','event_time','week_index','product_group_id','target_sku']
start=date.fromisoformat(CFG['study_clock']['start']); end=date.fromisoformat(CFG['study_clock']['end'])
EXPECTED_MAN=CFG['expected_event_manifest_sha256']

# Fast path: already prepared and identity matches.
if DONE.exists() and (LOCAL/'EVENT_SHARDS_MANIFEST.json').exists():
    st=json.loads(DONE.read_text(encoding='utf-8'))
    if (st.get('events_manifest_sha256')==EXPECTED_MAN and
        sha256_file(LOCAL/'EVENT_SHARDS_MANIFEST.json')==EXPECTED_MAN and
        st.get('groups_csv_sha256')==sha256_file(GROUPS)):
        print('EVENT_SHARDS_ALREADY_VERIFIED',EXPECTED_MAN); raise SystemExit(0)

# Reuse an exact sibling canonical build if available. Exact manifest hash is mandatory.
for d in ROOT.parent.iterdir():
    if not d.is_dir() or d==ROOT: continue
    mp=d/'LOCAL'/'EVENT_SHARDS_MANIFEST.json'; ed=d/'LOCAL'/'EVENT_SHARDS'; done=d/'STATE'/'EVENT_BUILD_DONE.json'
    if mp.exists() and ed.is_dir() and done.exists():
        try:
            if sha256_file(mp)!=EXPECTED_MAN: continue
            st=json.loads(done.read_text(encoding='utf-8'))
            if st.get('events_manifest_sha256')!=EXPECTED_MAN: continue
            if st.get('groups_csv_sha256')!=sha256_file(GROUPS): continue
            EVROOT.mkdir(parents=True,exist_ok=True)
            for p in ed.glob('*.csv'):
                dst=EVROOT/p.name
                if not dst.exists():
                    try: os.link(p,dst)
                    except Exception: shutil.copy2(p,dst)
            shutil.copy2(mp,LOCAL/'EVENT_SHARDS_MANIFEST.json')
            shutil.copy2(done,DONE)
            print('REUSED_VERIFIED_EVENT_SHARDS',d)
            raise SystemExit(0)
        except SystemExit: raise
        except Exception as e:
            print('REUSE_EVENT_SHARDS_SKIP',d,repr(e))

# Build from raw H&M data. This is development diagnostics, but the canonical adapter must remain identical.
sku_to={}; gids=[]
with GROUPS.open('r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f)
    if (rd.fieldnames or [])!=['product_group_id','department','sku_0','sku_1','sku_2','sku_3','sku_4','sku_5']: fail('GROUPS_HEADER_DRIFT')
    for r in rd:
        gid=r['product_group_id']; gids.append(gid)
        for i in range(6):
            aid=r[f'sku_{i}']
            if aid in sku_to: fail('SKU_ASSIGNED_TO_MULTIPLE_GROUPS:'+aid)
            sku_to[aid]=gid
if len(gids)!=CFG['expected_eligible_groups']: fail('GROUP_COUNT_DRIFT')

EVROOT.mkdir(parents=True,exist_ok=True)
if CK.exists():
    ck=json.loads(CK.read_text(encoding='utf-8'))
    if ck.get('groups_sha256')!=sha256_file(GROUPS): fail('EVENT_RESUME_GROUP_DRIFT')
    if ck.get('tx_sha256')!=CFG['expected_inputs']['transactions_sha256']: fail('EVENT_RESUME_TX_DRIFT')
    sizes=ck.get('file_sizes',{})
    for gid in gids:
        p=EVROOT/(gid+'.csv'); want=sizes.get(gid)
        if want is None or not p.exists(): fail('EVENT_RESUME_SHARD_STATE_MISSING:'+gid)
        with p.open('r+b') as fh: fh.truncate(int(want))
    raw_offset=int(ck['raw_offset']); total_rows=int(ck['raw_rows_seen']); completed_days=int(ck['completed_days'])
    single_counts={k:int(v) for k,v in ck['single_counts'].items()}; amb_counts={k:int(v) for k,v in ck['ambiguous_counts'].items()}
    print('EVENT_BUILD_RESUME',ck.get('last_completed_date'),raw_offset)
else:
    for gid in gids:
        with (EVROOT/(gid+'.csv')).open('w',encoding='utf-8',newline='') as f: csv.writer(f).writerow(HEADER)
    raw_offset=None; total_rows=0; completed_days=0; single_counts={gid:0 for gid in gids}; amb_counts={gid:0 for gid in gids}

handles={}
def writer_for(gid):
    if gid not in handles:
        fh=(EVROOT/(gid+'.csv')).open('a',encoding='utf-8',newline=''); handles[gid]=(fh,csv.writer(fh))
    return handles[gid][1]
def flush_handles():
    for fh,_ in handles.values(): fh.flush(); os.fsync(fh.fileno())
def close_handles():
    for fh,_ in handles.values(): fh.close()
def event_id(d,gid,cust): return 'E'+hashlib.sha256((str(d)+'|'+gid+'|'+cust).encode()).hexdigest()[:24]
def flush_day(d,daymap):
    if d is None:return
    week=((d-start).days//7)+1
    for (gid,cust),skus in sorted(daymap.items(),key=lambda x:(x[0][0],x[0][1])):
        if len(skus)==1:
            sku=next(iter(skus)); writer_for(gid).writerow([event_id(d,gid,cust),cust,str(d)+'T00:00:00',week,gid,sku]); single_counts[gid]+=1
        else: amb_counts[gid]+=1

try:
    with TX.open('rb',buffering=1024*1024) as f:
        if raw_offset is None:
            hdr=f.readline().rstrip(b'\r\n').decode('utf-8')
            if hdr!='t_dat,customer_id,article_id,price,sales_channel_id': fail('TRANSACTION_HEADER_MISMATCH')
        else: f.seek(raw_offset)
        current=None; daymap=defaultdict(set); last_completed=None
        while True:
            line_start=f.tell(); line=f.readline()
            if not line:
                if current is not None:
                    flush_day(current,daymap); completed_days+=1; last_completed=str(current); flush_handles()
                raw_offset=f.tell(); break
            total_rows+=1; parts=line.rstrip(b'\r\n').split(b',',3)
            if len(parts)<3: fail('BAD_TRANSACTION_LINE')
            d=date.fromisoformat(parts[0].decode('ascii'))
            if d<start: continue
            if d>end:
                if current is not None:
                    flush_day(current,daymap); completed_days+=1; last_completed=str(current); flush_handles()
                raw_offset=line_start; break
            if current is None: current=d
            elif d!=current:
                flush_day(current,daymap); completed_days+=1; last_completed=str(current)
                if completed_days%7==0:
                    flush_handles(); sizes={gid:(EVROOT/(gid+'.csv')).stat().st_size for gid in gids}
                    atomic_json(CK,{'tx_sha256':CFG['expected_inputs']['transactions_sha256'],'groups_sha256':sha256_file(GROUPS),'raw_offset':line_start,
                                    'raw_rows_seen':total_rows-1,'completed_days':completed_days,'last_completed_date':last_completed,
                                    'single_counts':single_counts,'ambiguous_counts':amb_counts,'file_sizes':sizes})
                    print('[canonical]',last_completed,'days',completed_days,'single',sum(single_counts.values()),'ambiguous',sum(amb_counts.values()))
                current=d; daymap=defaultdict(set)
            cust=parts[1].decode('ascii'); aid=parts[2].decode('ascii'); gid=sku_to.get(aid)
            if gid is not None: daymap[(gid,cust)].add(aid)
        sizes={gid:(EVROOT/(gid+'.csv')).stat().st_size for gid in gids}
        atomic_json(CK,{'tx_sha256':CFG['expected_inputs']['transactions_sha256'],'groups_sha256':sha256_file(GROUPS),'raw_offset':raw_offset,
                        'raw_rows_seen':total_rows,'completed_days':completed_days,'last_completed_date':last_completed,
                        'single_counts':single_counts,'ambiguous_counts':amb_counts,'file_sizes':sizes,'complete':True})
finally: close_handles()

manifest=[]
for gid in sorted(gids):
    p=EVROOT/(gid+'.csv'); manifest.append({'group_id':gid,'sha256':sha256_file(p),'bytes':p.stat().st_size,'single_events':single_counts[gid],'ambiguous_excluded':amb_counts[gid]})
mp=LOCAL/'EVENT_SHARDS_MANIFEST.json'; mp.write_bytes((json.dumps(manifest,sort_keys=True,separators=(',',':'))+'\r\n').encode('utf-8'))
manifest_hash=sha256_file(mp)
if manifest_hash!=EXPECTED_MAN: fail(f'CANONICAL_EVENT_MANIFEST_DRIFT:got={manifest_hash}:expected={EXPECTED_MAN}')
summary={'built_at_utc':utc_now(),'group_count':len(gids),'study_start':str(start),'study_end':str(end),'single_events_total':sum(single_counts.values()),
         'ambiguous_excluded_total':sum(amb_counts.values()),'aggregate_ambiguity_rate':sum(amb_counts.values())/(sum(single_counts.values())+sum(amb_counts.values())),
         'events_manifest_sha256':manifest_hash,'groups_csv_sha256':sha256_file(GROUPS),'same_date_state_rule':'BATCH_AFTER_SCORE'}
atomic_json(DONE,summary); atomic_json(OUT/'CANONICAL_BUILD_SUMMARY.json',summary)
print('CANONICAL_EVENT_SHARDS_PASS',manifest_hash)
