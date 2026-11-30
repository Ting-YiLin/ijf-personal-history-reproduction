from __future__ import annotations
from pathlib import Path
import hashlib, json, os, datetime

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'CFG/frozen_hm.json').read_text(encoding='utf-8'))
INP = ROOT/'INPUT'; LOCAL=ROOT/'LOCAL'; STATE=ROOT/'STATE'; OUT=ROOT/'OUTPUT'; LOGS=ROOT/'LOGS'
for d in [INP,LOCAL,STATE,OUT,LOGS]: d.mkdir(parents=True,exist_ok=True)

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def canonical_json_hash(obj) -> str:
    b=(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode('utf-8')
    return hashlib.sha256(b).hexdigest()

def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace('+00:00','Z')

def fail(msg: str, code: int=1):
    print('FAIL_CLOSED',msg,flush=True)
    raise SystemExit(code)
