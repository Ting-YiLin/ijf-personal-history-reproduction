from pathlib import Path
import hashlib,json,os,sys,csv,importlib.util
ROOT=Path(__file__).resolve().parent
ENGINE=ROOT/'V10_ENGINE'
MARKETS=('GROCERY','HM','X5','REES46')
SEED=2026111002
FOLDS={'W3':((28,32),(33,37)),'W4':((33,37),(38,42)),'W5':((38,42),(43,47)),'W6':((43,47),(48,53))}
EXPECTED={r['market']:r for r in json.loads((ROOT/'BASELINE_RECEIPT.json').read_text())['markets']}
LOCKS=json.loads((ENGINE/'CODE/legacy/configs/SOURCE_SHA256_LOCKS.json').read_text())
# Bind the provider-role hashes from the candidate's portable register. The
# stripped package intentionally contains no user-specific local provider map.
_role_rows=list(csv.DictReader((ROOT.parent/'source_contract'/'ROLE_SHA_REGISTER.csv').open(encoding='utf-8-sig',newline='')))
_registered={(r['market'],r['source_role']):r['sha256'].lower() for r in _role_rows}
SOURCE_LOCKS={
 'GROCERY':{role:_registered[('GROCERY',role)] for role in ('transactions_provider_raw','products_provider_raw','promotions_provider_raw')},
 'HM':{'transactions_provider_raw':_registered[('HM','transactions_csv')],
       'articles_provider_raw':_registered[('HM','articles_csv')]},
 'X5':{'retailhero_original_zip':_registered[('X5','retailhero_original_zip')]},
 'REES46':{name:_registered[('REES46',name)] for name in
           ('2019-Oct.csv.gz','2019-Nov.csv.gz','2019-Dec.csv.gz','2020-Jan.csv.gz','2020-Feb.csv.gz','2020-Mar.csv.gz','2020-Apr.csv.gz')},
}
GROCERY_RETAINED_DESIGN_SHA256='0dbad50666ad898e72ff6875b56091bda2b1d7d63fc0755aba7f0936391855d4'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(p,digest):
 p=Path(p)
 if not p.is_file() or sha(p)!=digest:raise RuntimeError('SOURCE_SHA_MISMATCH_OR_MISSING:'+p.name)
 return p
def check_rees_design(p):
 p=Path(p)
 if not p.is_file() or sha(p) not in (LOCKS['REES46_FROZEN_CONFIG'], 'fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248'):raise RuntimeError('REES_DESIGN_HASH_MISMATCH')
 return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def npz(dest,**a):
 import numpy as np
 p=Path(dest);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('wb') as f:np.savez(f,**a)
 os.replace(t,p)
def loadnp(p):
 import numpy as np
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def module(p,name):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def path(s):return Path(os.path.expandvars(os.path.expanduser(s))).resolve()
def sources(cfg,m):
 rows=cfg['markets'][m]; expected=SOURCE_LOCKS[m]
 if len(rows)!=len(expected) or set(r['role'] for r in rows)!=set(expected):raise RuntimeError('SOURCE_ROLE_MISMATCH')
 out={}
 for r in rows:
  if r.get('type')!='PROVIDER_RAW':raise RuntimeError('SOURCE_TYPE_MISMATCH')
  out[r['role']]=check(path(r['path']),expected[r['role']])
 return out
def verify_package():
 with (ROOT/'SHA256_MANIFEST.csv').open(encoding='utf-8') as f:
  for r in csv.DictReader(f):check(ROOT/r['file'],r['sha256'])
def token(s):return int.from_bytes(hashlib.blake2b(str(s).encode(),digest_size=8).digest(),'little')
