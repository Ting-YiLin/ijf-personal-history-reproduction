from __future__ import annotations
import csv, hashlib, json, os, re, shutil, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'CONTROL'/'FROZEN_RUN_CONFIG.json').read_text(encoding='utf-8'))
PLAN = json.loads((ROOT/'CONTROL'/'ANALYSIS_PLAN.json').read_text(encoding='utf-8'))
RULES = json.loads((ROOT/'CONTROL'/'INTERPRETATION_RULES.json').read_text(encoding='utf-8'))


def expand(s: str) -> Path:
    def repl(m):
        key=m.group(1)
        if key in os.environ: return os.environ[key]
        if key.upper() in os.environ: return os.environ[key.upper()]
        if key.upper()=='USERPROFILE': return os.environ.get('HOME','.')
        if key.upper()=='LOCALAPPDATA': return os.environ.get('LOCALAPPDATA', str(Path.home()/'.local'/'share'))
        return m.group(0)
    s=re.sub(r'%([^%]+)%', repl, s)
    s=os.path.expandvars(s)
    if os.name!='nt': s=s.replace('\\', os.sep)
    return Path(s).expanduser()

STATE=expand(CFG['state_dir'])
RUN=expand(CFG['run_dir'])
RETURN_DIR=expand(CFG['return_dir'])
for p in (STATE,RUN,RETURN_DIR):
    p.mkdir(parents=True,exist_ok=True)
LOG=RUN/'RUN_LOG.txt'
_PEAK_RSS_GIB=0.0


def utcstamp(): return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())

def rss_gib():
    try:
        import psutil
        return psutil.Process().memory_info().rss/1024**3
    except Exception:
        return None

def system_mem_gib():
    try:
        import psutil
        v=psutil.virtual_memory()
        return {'used_gib':v.used/1024**3,'available_gib':v.available/1024**3,'total_gib':v.total/1024**3,'percent':v.percent}
    except Exception:
        return None

def log(msg: str):
    global _PEAK_RSS_GIB
    r=rss_gib();
    if r is not None: _PEAK_RSS_GIB=max(_PEAK_RSS_GIB,r)
    suffix=f' RSS={r:.2f}GiB' if r is not None else ''
    line=f'[{time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}] {msg}{suffix}'
    RUN.mkdir(parents=True,exist_ok=True)
    with LOG.open('a',encoding='utf-8') as f: f.write(line+'\n')
    print(line,flush=True)

def peak_rss_gib(): return _PEAK_RSS_GIB

def sha256_file(p: Path, progress=False) -> str:
    h=hashlib.sha256(); total=p.stat().st_size; done=0; last=0; t0=time.time()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024), b''):
            h.update(b); done+=len(b)
            if progress and done-last>=512*1024*1024:
                dt=max(time.time()-t0,1e-9); rate=done/dt; eta=(total-done)/rate if rate>0 else None
                log(f'HASH {p.name} {done/1024**3:.2f}/{total/1024**3:.2f}GiB elapsed={dt:.0f}s ETA={(f"{eta:.0f}s" if eta is not None else "unknown")}')
                last=done
    return h.hexdigest()

def sha256_bytes(b: bytes) -> str: return hashlib.sha256(b).hexdigest()

def write_json(path: Path, obj):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True),encoding='utf-8')
    os.replace(tmp,path)

def write_csv(path: Path, rows, fields=None):
    rows=list(rows); path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields=[]; seen=set()
        for r in rows:
            for k in r:
                if k not in seen: seen.add(k); fields.append(k)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)

def read_json(path: Path): return json.loads(path.read_text(encoding='utf-8-sig'))

def file_identity(path: Path, expected=None, hash_large=True):
    rec={'path':str(path),'exists':path.is_file(),'size_bytes':path.stat().st_size if path.is_file() else None,'expected_sha256':expected,'observed_sha256':None,'status':'MISSING'}
    if path.is_file():
        got=sha256_file(path,progress=hash_large)
        rec['observed_sha256']=got
        rec['status']='PASS' if expected is None or got.lower()==expected.lower() else 'HASH_MISMATCH'
    return rec

def exact_or_search(role: str, filename: str, exact: Path, roots: list[Path], expected=None):
    rows=[]; seen=set(); candidates=[]
    def add(p):
        try:key=str(p.resolve()).lower()
        except Exception:key=str(p).lower()
        if key not in seen:seen.add(key);candidates.append(p)
    if exact.is_file():
        add(exact)
        rec=file_identity(exact,expected,hash_large=True);rec['role']=role;rows.append(rec)
        if rec['status']=='PASS':return exact,rows
        # Exact expected identity failed: search only the known project roots for another same-name copy.
    elif expected is None:
        pass
    for root in roots:
        if not root.exists():continue
        try:
            for p in root.rglob(filename):
                if p.is_file():add(p)
        except PermissionError:continue
    chosen=None
    already={r['path'] for r in rows}
    for p in candidates:
        if str(p) in already:continue
        rec=file_identity(p,expected,hash_large=True);rec['role']=role;rows.append(rec)
        if rec['status']=='PASS' and chosen is None:chosen=p
    if chosen is None and rows:
        for r in rows:
            if r['status']=='PASS':
                chosen=Path(r['path']);break
    if not rows:
        rows=[{'role':role,'path':str(exact),'exists':False,'size_bytes':None,'expected_sha256':expected,'observed_sha256':None,'status':'MISSING'}]
    return chosen,rows

def atomic_savez(path: Path, **arrs):
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrs)
    os.replace(tmp,path)

def source_manifest(paths: list[Path]):
    rows=[]
    for p in paths:
        rows.append({'relative_path':str(p.relative_to(ROOT)).replace('\\','/'),'sha256':sha256_file(p),'size_bytes':p.stat().st_size})
    return rows

def zip_small(src_root: Path, out_zip: Path, exclude_ext=('.npz','.npy','.zip')):
    out_zip.parent.mkdir(parents=True,exist_ok=True); tmp=out_zip.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(src_root.rglob('*')):
            if not p.is_file(): continue
            if p.resolve()==out_zip.resolve(): continue
            if p.suffix.lower() in exclude_ext and p.stat().st_size>5*1024*1024: continue
            z.write(p,p.relative_to(src_root))
    os.replace(tmp,out_zip)
    return sha256_file(out_zip)
