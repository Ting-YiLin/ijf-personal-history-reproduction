from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
from datetime import date
import csv, hashlib, json, os
from common import ROOT, CFG, INP, LOCAL, STATE, OUT, sha256_file, atomic_json, utc_now, fail

TX=INP/'transactions_train.csv'; ART=INP/'articles.csv'
EXPECTED=CFG['expected_primary_groups_local_sha256']; PREP=STATE/'PREPARED.json'
LOCAL_MAN=LOCAL/'PRIMARY_GROUPS_LOCAL_ONLY.csv'; GROUPS=LOCAL/'groups.csv'; MAP=LOCAL/'sku_to_group.json'

if PREP.exists() and LOCAL_MAN.exists() and GROUPS.exists() and MAP.exists():
    st=json.loads(PREP.read_text(encoding='utf-8'))
    if st.get('primary_groups_local_sha256')==EXPECTED and sha256_file(LOCAL_MAN)==EXPECTED and st.get('group_count')==CFG['expected_eligible_groups']:
        print('PREPARED_ALREADY_VERIFIED'); raise SystemExit(0)

# A stale/partial local manifest may be discarded only before outcome access. After the lock, any drift is fatal.
if LOCAL_MAN.exists() and sha256_file(LOCAL_MAN)!=EXPECTED:
    if (STATE/'OUTCOME_ACCESS_LOCK.json').exists(): fail('FROZEN_GROUP_MANIFEST_DRIFT_AFTER_OUTCOME_LOCK')
    LOCAL_MAN.unlink()

# Reuse the exact private precheck manifest if it exists in a sibling workspace and matches the frozen hash.
for d in ROOT.parent.iterdir():
    p=d/'CACHE'/'PRIMARY_GROUPS_LOCAL_ONLY.csv' if d.is_dir() else None
    if p and p.exists():
        try:
            if sha256_file(p)==EXPECTED:
                LOCAL_MAN.write_bytes(p.read_bytes()); print('REUSED_FROZEN_GROUP_MANIFEST',p); break
        except Exception: pass

# If not reusable, reproduce it from weeks 1-22 only using the frozen precheck algorithm.
if not LOCAL_MAN.exists():
    fields=CFG['taxonomy_fields']; start=date.fromisoformat(CFG['study_clock']['start']); cutoff=date.fromisoformat(CFG['study_clock']['pre22_end'])
    articles={}
    with ART.open('r',encoding='utf-8',newline='') as f:
        rd=csv.DictReader(f)
        needed=['article_id']+fields
        miss=[x for x in needed if x not in (rd.fieldnames or [])]
        if miss: fail('ARTICLE_COLUMNS_MISSING:'+','.join(miss))
        for r in rd:
            aid=str(r['article_id']).strip(); vals=[str(r.get(x,'')).strip() for x in fields]
            if aid and all(vals): articles[aid]=' | '.join(vals)
    support=Counter(); n=0
    with TX.open('rb',buffering=1024*1024) as f:
        hdr=f.readline().rstrip(b'\r\n').decode('utf-8')
        if hdr!='t_dat,customer_id,article_id,price,sales_channel_id': fail('TRANSACTION_HEADER_MISMATCH')
        for line in f:
            parts=line.rstrip(b'\r\n').split(b',',3); d=date.fromisoformat(parts[0].decode('ascii'))
            if d<start: continue
            if d>cutoff: break
            support[parts[2].decode('ascii')]+=1; n+=1
            if n%1000000==0: print('[support]',f'{n:,}')
    cats=defaultdict(list)
    for aid,cat in articles.items(): cats[cat].append(aid)
    top={}
    for cat,aids in cats.items():
        if len(aids)>=6: top[cat]=sorted(aids,key=lambda a:(-support.get(a,0),a))[:6]
    aid_to_cat={a:cat for cat,aids in top.items() for a in aids}
    stats={}
    current=None; dayrows=[]; days=0
    def flush(rows):
        if not rows:return
        ev=defaultdict(set)
        for cust,aid in rows:
            cat=aid_to_cat.get(aid)
            if cat is not None: ev[(cat,cust)].add(aid)
        for (cat,cust),skus in ev.items():
            z=stats.setdefault(cat,{'single':0,'amb':0,'customers':set()})
            if len(skus)==1: z['single']+=1; z['customers'].add(cust)
            else: z['amb']+=1
    with TX.open('rb',buffering=1024*1024) as f:
        f.readline()
        for line in f:
            parts=line.rstrip(b'\r\n').split(b',',3); d=date.fromisoformat(parts[0].decode('ascii'))
            if d<start: continue
            if d>cutoff: flush(dayrows); break
            if current is None: current=d
            if d!=current:
                flush(dayrows); days+=1
                if days%14==0: print('[pre22-events] days',days)
                current=d; dayrows=[]
            dayrows.append((parts[1].decode('ascii'),parts[2].decode('ascii')))
        else: flush(dayrows)
    rows=[]
    for cat,aids in sorted(top.items()):
        z=stats.get(cat,{'single':0,'amb':0,'customers':set()}); se=z['single']; nc=len(z['customers']); ae=z['amb']
        if se>=CFG['min_pre_events'] and nc>=CFG['min_pre_customers']:
            h=hashlib.sha256('|'.join(aids).encode()).hexdigest(); rows.append((cat,aids,h,se,nc,ae))
    with LOCAL_MAN.open('w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['category_key','sku_0','sku_1','sku_2','sku_3','sku_4','sku_5','ordered_sku_sha256','single_events_pre22','customers_pre22','ambiguous_events_pre22'])
        for cat,aids,h,se,nc,ae in rows: wr.writerow([cat,*aids,h,se,nc,ae])

local_hash=sha256_file(LOCAL_MAN)
if local_hash!=EXPECTED: fail(f'FROZEN_GROUP_MANIFEST_HASH_MISMATCH:got={local_hash}:expected={EXPECTED}')
rows=[]
with LOCAL_MAN.open('r',encoding='utf-8',newline='') as f:
    rd=csv.DictReader(f)
    for r in rd: rows.append(r)
if len(rows)!=CFG['expected_eligible_groups']: fail(f'FROZEN_GROUP_COUNT_MISMATCH:{len(rows)}')

sku_map={}
with GROUPS.open('w',encoding='utf-8',newline='') as f:
    wr=csv.writer(f); wr.writerow(['product_group_id','department','sku_0','sku_1','sku_2','sku_3','sku_4','sku_5'])
    for r in rows:
        cat=r['category_key']; gid='G'+hashlib.sha256(cat.encode('utf-8')).hexdigest()[:16]
        dept=cat.split(' | ',1)[0] if ' | ' in cat else cat
        skus=[r[f'sku_{i}'] for i in range(6)]
        wr.writerow([gid,dept,*skus])
        for i,a in enumerate(skus):
            if a in sku_map: fail('SKU_ASSIGNED_TO_MULTIPLE_FROZEN_GROUPS:'+a)
            sku_map[a]={'gid':gid,'sku':a,'choice_idx':i}
MAP.write_text(json.dumps(sku_map,sort_keys=True,separators=(',',':'))+'\n',encoding='utf-8')
prep={
 'prepared_at_utc':utc_now(), 'primary_groups_local_sha256':local_hash,
 'groups_csv_sha256':sha256_file(GROUPS),'sku_map_sha256':sha256_file(MAP),'group_count':len(rows),
 'study_clock':CFG['study_clock'],'taxonomy_fields':CFG['taxonomy_fields'],
 'pre22_only_reconstruction':True,'may_access_w23_w53_semantics':False
}
atomic_json(PREP,prep); atomic_json(OUT/'FREEZE_VERIFICATION.json',prep)
print('FROZEN_GROUPS_VERIFIED',len(rows),local_hash)
